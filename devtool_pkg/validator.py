"""Industrial architectural validator powered by Ruff JSON engine and strict AST invariants."""

import ast
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

from devtool_pkg.constants import (
    DEFAULT_TARGET_PYTHON,
    TEST_PATH_RELAXED_RULES,
    HEAVY_SEP_WIDTH,
    MAX_ALLOWED_BROAD_EXCEPTIONS,
    MIN_DICT_GET_DEFAULT_ARGS,
    MIN_GETATTR_DEFAULT_ARGS,
    RUFF_MAX_BRANCHES,
    RUFF_MAX_COMPLEXITY,
    RUFF_MAX_STATEMENTS,
    RUFF_SELECT_RULES,
    SUBPROCESS_TIMEOUT_SEC,
)
from devtool_pkg.errors import ConfigurationError
from devtool_pkg.models import OperationStatus, RuleViolation

CYRILLIC_PATTERN: Final[re.Pattern[str]] = re.compile(r"[а-яА-ЯёЁ]")
LAZY_ELLIPSIS_COMMENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:#|//|/\*)\s*(\.\.\.|remaining\s+code|existing\s+code|rest\s+of|остальной\s+код|без\s+изменений)",
    re.IGNORECASE,
)

BARE_COLLECTION_TYPES: Final[frozenset[str]] = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "Dict",
        "List",
        "Tuple",
        "Set",
        "FrozenSet",
    }
)
BANNED_TYPE_IDENTIFIERS: Final[frozenset[str]] = frozenset({"Any", "object"})
BANNED_FS_HEURISTIC_MODULES: Final[frozenset[str]] = frozenset({"glob", "fnmatch"})
BANNED_FS_HEURISTIC_METHODS: Final[frozenset[str]] = frozenset(
    {"glob", "rglob", "getmtime", "getctime"}
)
BROAD_BUILTIN_EXCEPTIONS: Final[frozenset[str]] = frozenset(
    {
        "Exception",
        "BaseException",
        "ValueError",
        "TypeError",
        "KeyError",
        "RuntimeError",
        "OSError",
        "LookupError",
        "AttributeError",
        "IndexError",
        "ArithmeticError",
        "EOFError",
    }
)
SUBPROCESS_EXEC_ATTRS: Final[frozenset[str]] = frozenset(
    {"run", "Popen", "call", "check_output", "check_call"}
)


class _RuffLocation(TypedDict):
    row: int
    column: int


class _RuffDiag(TypedDict, total=False):
    code: str | None
    message: str
    filename: str
    location: _RuffLocation


def _extract_line(lines: list[str], lineno: int) -> str:
    """Safely extract a 1-indexed source line for violation reporting."""
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return "<unknown line>"


def is_python_source(rel_path: str, content: str) -> bool:
    """Return True if the file path or shebang represents Python code."""
    suffix = Path(rel_path).suffix.lower()
    if suffix in (".py", ".pyi"):
        return True
    first_line = content.splitlines()[0].strip() if content.splitlines() else ""
    return first_line.startswith("#!") and "python" in first_line


def validate_commit_message(commit_msg: str) -> list[RuleViolation]:
    """Validate commit message language and single-sentence formatting rules."""
    violations: list[RuleViolation] = []
    cleaned = commit_msg.strip()
    if not cleaned:
        violations.append(
            RuleViolation(
                file_path="<PATCH:COMMIT>",
                line_number=1,
                rule_id="PATCH-COMMIT-EMPTY",
                law_reference="Section III.2 (Commit Message Format)",
                code_snippet="<empty>",
                message="Commit message must not be empty.",
            )
        )
        return violations

    if CYRILLIC_PATTERN.search(cleaned):
        violations.append(
            RuleViolation(
                file_path="<PATCH:COMMIT>",
                line_number=1,
                rule_id="PATCH-COMMIT-LANG",
                law_reference="Section III.3 (English Commit Requirement)",
                code_snippet=cleaned,
                message="Commit message must be written strictly in English (no Cyrillic characters).",
            )
        )

    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(non_empty_lines) > 1:
        violations.append(
            RuleViolation(
                file_path="<PATCH:COMMIT>",
                line_number=1,
                rule_id="PATCH-COMMIT-SINGLE-SENTENCE",
                law_reference="Section III.3 (Single Sentence Commit)",
                code_snippet=cleaned.splitlines()[0],
                message="Commit message must be a single concise sentence on one line.",
            )
        )
    return violations


def validate_text_block_for_omissions(
    file_path: str,
    block_label: str,
    text: str,
) -> list[RuleViolation]:
    """Scan lines in blocks for lazy code-omission comments (# ... remaining code ...)."""
    violations: list[RuleViolation] = []
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        if LAZY_ELLIPSIS_COMMENT_PATTERN.search(raw_line):
            violations.append(
                RuleViolation(
                    file_path=f"{file_path} ({block_label})",
                    line_number=idx,
                    rule_id="PATCH-LAZY-OMISSION",
                    law_reference="Section III.3 & Law I.8 (Zero Placeholders & No Omissions)",
                    code_snippet=raw_line.strip(),
                    message="Lazy code omission or ellipsis comment detected. Every block must be complete.",
                )
            )
    return violations


@dataclass(frozen=True)
class ValidationProfile:
    """Per-project validation settings loaded from .ai/config.json."""

    target_python: str
    disabled_rules: frozenset[str]
    test_paths: tuple[str, ...]


def default_validation_profile() -> ValidationProfile:
    """Return the default strict validation profile."""
    return ValidationProfile(
        target_python=DEFAULT_TARGET_PYTHON,
        disabled_rules=frozenset(),
        test_paths=("tests/",),
    )


def load_validation_profile(config_file: Path) -> ValidationProfile:
    """Load optional validation overrides from .ai/config.json."""
    if not config_file.exists():
        return default_validation_profile()
    raw = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "validation" not in raw:
        return default_validation_profile()
    val_cfg = raw["validation"]
    if not isinstance(val_cfg, dict):
        return default_validation_profile()
    target_py = val_cfg.get("target_python", DEFAULT_TARGET_PYTHON)
    disabled = val_cfg.get("disabled_rules", [])
    test_paths = val_cfg.get("test_paths", ["tests/"])
    return ValidationProfile(
        target_python=str(target_py),
        disabled_rules=frozenset(str(x) for x in disabled),
        test_paths=tuple(str(x) for x in test_paths),
    )


def _is_test_path(rel_path: str, profile: ValidationProfile) -> bool:
    """Return True if rel_path belongs to a configured test directory or test module."""
    norm = rel_path.replace("\\", "/")
    if any(norm.startswith(prefix) for prefix in profile.test_paths):
        return True
    base = Path(norm).name
    return base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py"


def strip_pep695_for_legacy_ast(source: str) -> str:
    """Convert PEP 695 `type Alias = ...` statements to assignments for Python < 3.12 AST."""
    return re.sub(
        r"^([ \t]*)type[ \t]+([A-Za-z_]\w*(?:\[[^\]]+\])?)[ \t]*=",
        lambda m: f"{m.group(1)}{m.group(2).split('[', 1)[0]} =",
        source,
        flags=re.MULTILINE,
    )


def parse_python_ast_compat(content: str, *, rel_path: str) -> ast.Module:
    """Parse Python source into an AST module, supporting PEP 695 on Python < 3.12."""
    try:
        return ast.parse(content, filename=rel_path)
    except SyntaxError:
        if sys.version_info >= (3, 12):
            raise
        rewritten = strip_pep695_for_legacy_ast(content)
        if rewritten == content:
            raise
        return ast.parse(rewritten, filename=rel_path)


def filter_violations_by_profile(
    violations: list[RuleViolation],
    profile: ValidationProfile,
) -> list[RuleViolation]:
    """Filter violations according to disabled_rules and test_paths relaxations."""
    return [
        v
        for v in violations
        if v.rule_id not in profile.disabled_rules
        and not (_is_test_path(v.file_path, profile) and v.rule_id in TEST_PATH_RELAXED_RULES)
    ]


def parse_ruff_json_diagnostics(
    raw_json: str,
    path_prefix: str,
    contents_by_path: dict[str, str],
) -> list[RuleViolation]:
    """Convert Ruff JSON diagnostic records into RuleViolation instances."""
    try:
        diagnostics: list[_RuffDiag] = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Failed to parse Ruff JSON output: {exc.msg}"
        ) from exc

    lines_cache: dict[str, list[str]] = {}
    violations: list[RuleViolation] = []
    for item in diagnostics:
        raw_code = item["code"] if "code" in item else None
        if raw_code is None or raw_code in ("invalid-syntax", "E999", "SYNTAX"):
            code_val = "SYNTAX"
        else:
            code_val = raw_code

        raw_file = item["filename"] if "filename" in item else ""
        rel_p = (
            raw_file[len(path_prefix) :]
            if path_prefix and raw_file.startswith(path_prefix)
            else raw_file
        ).replace("\\", "/")

        if rel_p not in lines_cache:
            text = contents_by_path[rel_p] if rel_p in contents_by_path else ""
            lines_cache[rel_p] = text.splitlines()

        lineno = 1
        if "location" in item:
            lineno = item["location"]["row"]

        msg_val = item["message"] if "message" in item else "Linter violation"
        violations.append(
            RuleViolation(
                file_path=rel_p,
                line_number=lineno,
                rule_id=f"RUFF-{code_val}",
                law_reference="Industrial Static Analysis (Ruff Engine)",
                code_snippet=_extract_line(lines_cache[rel_p], lineno),
                message=msg_val,
            )
        )
    return violations


def run_ruff_batch(
    cwd: Path,
    rel_paths: list[str],
    contents_by_path: dict[str, str],
    *,
    target_python: str = DEFAULT_TARGET_PYTHON,
) -> list[RuleViolation]:
    """Run one batch Ruff check across all target files in cwd."""
    if not rel_paths:
        return []
    cmd = [
        "ruff",
        "check",
        "--isolated",
        f"--target-version={target_python}",
        "--output-format=json",
        f"--select={RUFF_SELECT_RULES}",
        "--config",
        f"lint.mccabe.max-complexity={RUFF_MAX_COMPLEXITY}",
        "--config",
        f"lint.pylint.max-branches={RUFF_MAX_BRANCHES}",
        "--config",
        f"lint.pylint.max-statements={RUFF_MAX_STATEMENTS}",
        *rel_paths,
    ]
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ConfigurationError(
            "Required industrial linter 'ruff' is not installed. Install it via: pip install ruff"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ConfigurationError("Batch Ruff validation timed out.") from exc

    raw_out = completed.stdout.strip()
    if not raw_out or raw_out == "[]":
        return []
    prefix = str(cwd.resolve()) + "/"
    return parse_ruff_json_diagnostics(raw_out, prefix, contents_by_path)


def _run_ruff_stdin_single(
    rel_path: str,
    content: str,
    *,
    target_python: str = DEFAULT_TARGET_PYTHON,
) -> list[RuleViolation]:
    """Run isolated Ruff linter via stdin for a single standalone file check."""
    cmd = [
        "ruff",
        "check",
        "--isolated",
        f"--target-version={target_python}",
        "--output-format=json",
        f"--select={RUFF_SELECT_RULES}",
        "--config",
        f"lint.mccabe.max-complexity={RUFF_MAX_COMPLEXITY}",
        "--config",
        f"lint.pylint.max-branches={RUFF_MAX_BRANCHES}",
        "--config",
        f"lint.pylint.max-statements={RUFF_MAX_STATEMENTS}",
        "--stdin-filename",
        rel_path,
        "-",
    ]
    try:
        completed = subprocess.run(
            cmd,
            input=content,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ConfigurationError(
            "Required industrial linter 'ruff' is not installed. Install it via: pip install ruff"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ConfigurationError(
            f"Ruff validation timed out on '{rel_path}'."
        ) from exc

    raw_out = completed.stdout.strip()
    if not raw_out or raw_out == "[]":
        return []
    return parse_ruff_json_diagnostics(raw_out, "", {rel_path: content})


class _StrictArchitecturalASTInvariants(ast.NodeVisitor):
    """AST visitor enforcing strictly those architectural invariants not covered by Ruff."""

    def __init__(self, file_path: str, source: str) -> None:
        self._file_path: str = file_path
        self._lines: list[str] = source.splitlines()
        self.violations: list[RuleViolation] = []
        self._current_func_name: str | None = None

    def _add(
        self,
        lineno: int,
        rule_id: str,
        law_ref: str,
        message: str,
    ) -> None:
        self.violations.append(
            RuleViolation(
                file_path=self._file_path,
                line_number=lineno,
                rule_id=rule_id,
                law_reference=law_ref,
                code_snippet=_extract_line(self._lines, lineno),
                message=message,
            )
        )

    def visit_Module(self, node: ast.Module) -> None:
        """Enforce explicit type annotations and immutability on module-level variables."""
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                if _extract_line(self._lines, stmt.lineno).startswith("type "):
                    continue
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id != "__all__":
                        self._add(
                            lineno=stmt.lineno,
                            rule_id="MODULE-VAR-UNTYPED",
                            law_ref="Law I.9 (Total Static Typing)",
                            message=(
                                f"Module-level variable '{target.id}' must have an explicit "
                                "type annotation (e.g., Final[...])."
                            ),
                        )
            elif isinstance(stmt, ast.AnnAssign):
                if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    if isinstance(stmt.value, (ast.List, ast.Dict, ast.Set)):
                        self._add(
                            lineno=stmt.lineno,
                            rule_id="NO-GLOBAL-MUTABLE-STATE",
                            law_ref="Law I.5 (Stateless Purity & Immutability)",
                            message=(
                                f"Mutable global collection '{stmt.target.id}' is prohibited at module level. "
                                "Use immutable tuple/frozenset or encapsulate state in a class/database."
                            ),
                        )
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        """Ban filesystem heuristic globbing modules."""
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if root_mod in BANNED_FS_HEURISTIC_MODULES:
                self._add(
                    lineno=node.lineno,
                    rule_id="NO-FS-GLOB-HEURISTICS",
                    law_ref="Law I.4 (No Heuristic File Globbing)",
                    message=f"Importing heuristic file-matching module '{alias.name}' is prohibited.",
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Ban filesystem heuristic globbing modules and Any imports."""
        if node.module is not None:
            root_mod = node.module.split(".")[0]
            if root_mod in BANNED_FS_HEURISTIC_MODULES:
                self._add(
                    lineno=node.lineno,
                    rule_id="NO-FS-GLOB-HEURISTICS",
                    law_ref="Law I.4 (No Heuristic File Globbing)",
                    message=f"Importing from '{node.module}' is prohibited.",
                )
        for alias in node.names:
            if alias.name in BANNED_TYPE_IDENTIFIERS:
                self._add(
                    lineno=node.lineno,
                    rule_id="NO-ANY-OR-OBJECT-TYPE",
                    law_ref="Law I.9 (Total Static Typing)",
                    message=f"Importing vague type '{alias.name}' is strictly prohibited.",
                )
        self.generic_visit(node)

    def _check_function_invariants(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        bad_pos_defaults = [
            d for d in node.args.defaults
            if not (isinstance(d, ast.Constant) and d.value is None)
        ]
        if bad_pos_defaults:
            self._add(
                lineno=node.lineno,
                rule_id="NO-DEFAULT-ARGS",
                law_ref="Law I.3 (Explicit Signatures & Keyword-Only Defaults)",
                message=(
                    f"Function '{node.name}' defines non-None positional default parameter values. "
                    "Use keyword-only defaults (`*, param=...`) or `= None` instead."
                ),
            )
        if node.returns is not None:
            self._validate_type_annotation(node.returns)

        all_args: list[ast.arg] = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        for arg in all_args:
            if arg.annotation is not None:
                self._validate_type_annotation(arg.annotation)

        prev_func = self._current_func_name
        self._current_func_name = node.name
        self.generic_visit(node)
        self._current_func_name = prev_func

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Validate synchronous function invariants."""
        self._check_function_invariants(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Validate asynchronous function invariants."""
        self._check_function_invariants(node)

    def _validate_type_annotation(self, annotation: ast.AST) -> None:
        """Verify that a type annotation contains no Any, object, or unparameterized generics."""
        if isinstance(annotation, ast.Name):
            if annotation.id in BANNED_TYPE_IDENTIFIERS:
                self._add(
                    lineno=annotation.lineno,
                    rule_id="NO-ANY-OR-OBJECT-TYPE",
                    law_ref="Law I.9 (Total Static Typing)",
                    message=f"Use of vague type '{annotation.id}' in annotations is prohibited.",
                )
            elif annotation.id in BARE_COLLECTION_TYPES:
                self._add(
                    lineno=annotation.lineno,
                    rule_id="NO-UNTYPED-COLLECTIONS",
                    law_ref="Law I.9 (Total Static Typing)",
                    message=(
                        f"Unparameterized collection '{annotation.id}' is prohibited. "
                        f"Specify element types (e.g., {annotation.id.lower()}[...])."
                    ),
                )
            return

        if isinstance(annotation, ast.Subscript):
            if isinstance(annotation.value, ast.Name):
                if annotation.value.id in BANNED_TYPE_IDENTIFIERS:
                    self._add(
                        lineno=annotation.lineno,
                        rule_id="NO-ANY-OR-OBJECT-TYPE",
                        law_ref="Law I.9 (Total Static Typing)",
                        message=f"Use of '{annotation.value.id}' is prohibited.",
                    )
            self._validate_type_annotation(annotation.slice)
            return

        if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
            self._validate_type_annotation(annotation.left)
            self._validate_type_annotation(annotation.right)
            return

        if isinstance(annotation, ast.Tuple):
            for elt in annotation.elts:
                self._validate_type_annotation(elt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Enforce frozen=True on all @dataclass definitions."""
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name) and dec.id == "dataclass":
                self._add(
                    lineno=node.lineno,
                    rule_id="IMMUTABLE-DATACLASS",
                    law_ref="Law I.9 (Immutable Data Models)",
                    message=f"Class '{node.name}' uses @dataclass without frozen=True. Use @dataclass(frozen=True).",
                )
            elif (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "dataclass"
            ):
                has_frozen = any(
                    kw.arg == "frozen"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in dec.keywords
                )
                if not has_frozen:
                    self._add(
                        lineno=node.lineno,
                        rule_id="IMMUTABLE-DATACLASS",
                        law_ref="Law I.9 (Immutable Data Models)",
                        message=f"Class '{node.name}' @dataclass decorator must explicitly set frozen=True.",
                    )
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        """Ban global statement."""
        self._add(
            lineno=node.lineno,
            rule_id="NO-GLOBAL-MUTABLE-STATE",
            law_ref="Law I.5 (Stateless Purity & No Global State)",
            message="The 'global' statement is strictly prohibited.",
        )

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        """Ban nonlocal statement."""
        self._add(
            lineno=node.lineno,
            rule_id="NO-GLOBAL-MUTABLE-STATE",
            law_ref="Law I.5 (Stateless Purity & No Global State)",
            message="The 'nonlocal' statement is strictly prohibited.",
        )

    def visit_Pass(self, node: ast.Pass) -> None:
        """Ban pass statement everywhere."""
        self._add(
            lineno=node.lineno,
            rule_id="ZERO-STUBS-PASS",
            law_ref="Law I.8 (Zero Stubs & Zero Placeholders)",
            message="The 'pass' statement is strictly prohibited. Write complete logic or a docstring for empty classes.",
        )

    def visit_Expr(self, node: ast.Expr) -> None:
        """Ban ellipsis (...) used as a statement stub."""
        if isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
            self._add(
                lineno=node.lineno,
                rule_id="ZERO-STUBS-ELLIPSIS",
                law_ref="Law I.8 (Zero Stubs & Zero Placeholders)",
                message="Ellipsis '...' placeholder statement is strictly prohibited.",
            )
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        """Ban raising NotImplementedError."""
        if node.exc is not None:
            exc_name = ""
            if isinstance(node.exc, ast.Name):
                exc_name = node.exc.id
            elif isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                exc_name = node.exc.func.id
            if exc_name in ("NotImplementedError", "NotImplemented"):
                self._add(
                    lineno=node.lineno,
                    rule_id="ZERO-STUBS-NOT-IMPLEMENTED",
                    law_ref="Law I.8 (Zero Stubs & Zero Placeholders)",
                    message=f"Raising '{exc_name}' is prohibited. Deliver complete production-ready implementations.",
                )
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        """Require every except handler to re-raise and ban broad multi-exception tuples."""
        if isinstance(node.type, ast.Tuple):
            broad_count = sum(
                1
                for elt in node.type.elts
                if isinstance(elt, ast.Name) and elt.id in BROAD_BUILTIN_EXCEPTIONS
            )
            if broad_count > MAX_ALLOWED_BROAD_EXCEPTIONS:
                self._add(
                    lineno=node.lineno,
                    rule_id="FAIL-FAST-BROAD-EXCEPT-TUPLE",
                    law_ref="Law I.2 (No Disguised Catch-All Exception Tuples)",
                    message=(
                        f"Catching a tuple of {broad_count} broad built-in exceptions is a disguised 'except Exception:'. "
                        "Catch only specific failure modes."
                    ),
                )

        has_raise = any(isinstance(child, ast.Raise) for child in ast.walk(node))
        if not has_raise:
            self._add(
                lineno=node.lineno,
                rule_id="FAIL-FAST-SILENT-EXCEPT",
                law_ref="Law I.2 (Fail-Fast & Preserve Stack Trace)",
                message=(
                    "Exception handler does not re-raise ('raise'). "
                    "Swallowing exceptions, returning fallbacks, or calling sys.exit() without 'raise' "
                    "destroys the diagnostic stack trace and is strictly prohibited."
                ),
            )
        self.generic_visit(node)

    def _check_get_method_call(
        self,
        node: ast.Call,
        func_node: ast.Attribute,
    ) -> None:
        has_default_arg = (
            True
            if len(node.args) >= MIN_DICT_GET_DEFAULT_ARGS
            else any(kw.arg == "default" for kw in node.keywords)
        )
        is_os_environ = (
            isinstance(func_node.value, ast.Attribute)
            and func_node.value.attr == "environ"
        )
        if has_default_arg or is_os_environ:
            self._add(
                lineno=node.lineno,
                rule_id="NO-FALLBACK-CALLS",
                law_ref="Law I.3 (No Hidden Defaults or Fallbacks)",
                message=(
                    "Calling '.get(key, default)' or 'os.environ.get()' is prohibited. "
                    "Validate required keys explicitly without fallback values."
                ),
            )

    def _check_subprocess_call(
        self,
        node: ast.Call,
        attr_name: str,
    ) -> None:
        kw_map = {kw.arg for kw in node.keywords if kw.arg is not None}
        needs_timeout = attr_name != "Popen"
        if "env" not in kw_map or (needs_timeout and "timeout" not in kw_map):
            req = "'env=...' and 'timeout=...'" if needs_timeout else "'env=...'"
            self._add(
                lineno=node.lineno,
                rule_id="SUBPROCESS-ISOLATION",
                law_ref="Law I.7 (Runtime & Process Isolation)",
                message=f"subprocess.{attr_name}() must explicitly specify {req}",
            )

    def _is_cli_entrypoint(self) -> bool:
        norm = self._file_path.replace("\\", "/")
        base = Path(norm).name
        return (
            norm.startswith("cli/")
            or "/cli/" in norm
            or base in ("cli.py", "main.py", "__main__.py", "devtool")
        )

    def _check_attribute_call(
        self,
        node: ast.Call,
        func_node: ast.Attribute,
    ) -> None:
        attr_name = func_node.attr
        is_sys_exit = (
            isinstance(func_node.value, ast.Name)
            and func_node.value.id == "sys"
            and attr_name == "exit"
        )
        if is_sys_exit and not self._is_cli_entrypoint() and self._current_func_name not in (None, "main"):
            self._add(
                lineno=node.lineno,
                rule_id="NO-SYS-EXIT-IN-LOGIC",
                law_ref="Law I.2 (Fail-Fast Exceptions Over Process Termination)",
                message=(
                    f"Calling sys.exit() inside '{self._current_func_name}()' is prohibited. "
                    "Raise an explicit exception so callers and tests can handle/inspect failures."
                ),
            )
            return

        if attr_name == "getenv":
            self._add(
                lineno=node.lineno,
                rule_id="NO-ENV-FALLBACK",
                law_ref="Law I.3 (No Implicit Environment Fallbacks)",
                message="Method '.getenv()' introduces implicit environment fallback behavior.",
            )
        elif attr_name == "get":
            is_os_environ = (
                isinstance(func_node.value, ast.Attribute)
                and func_node.value.attr == "environ"
            )
            if is_os_environ:
                self._add(
                    lineno=node.lineno,
                    rule_id="NO-ENV-FALLBACK",
                    law_ref="Law I.3 (No Implicit Environment Fallbacks)",
                    message="Calling 'os.environ.get()' is prohibited; validate required environment variables explicitly.",
                )
        elif attr_name in BANNED_FS_HEURISTIC_METHODS:
            self._add(
                lineno=node.lineno,
                rule_id="NO-FS-GLOB-HEURISTICS",
                law_ref="Law I.4 & I.6 (No Filesystem Globbing or mtime Heuristics)",
                message=f"Heuristic filesystem call '.{attr_name}()' is strictly prohibited.",
            )

        if (
            isinstance(func_node.value, ast.Name)
            and func_node.value.id == "subprocess"
            and attr_name in SUBPROCESS_EXEC_ATTRS
        ):
            self._check_subprocess_call(node, attr_name)

    def _check_name_call(
        self,
        node: ast.Call,
        func_node: ast.Name,
    ) -> None:
        if func_node.id in ("exit", "quit") and not self._is_cli_entrypoint() and self._current_func_name not in (
            None,
            "main",
        ):
            self._add(
                lineno=node.lineno,
                rule_id="NO-SYS-EXIT-IN-LOGIC",
                law_ref="Law I.2 (Fail-Fast Exceptions Over Process Termination)",
                message=f"Calling {func_node.id}() inside '{self._current_func_name}()' is prohibited. Raise an exception instead.",
            )
        elif (
            func_node.id == "getattr"
            and len(node.args) > MIN_GETATTR_DEFAULT_ARGS
        ):
            self._add(
                lineno=node.lineno,
                rule_id="NO-FALLBACK-CALLS",
                law_ref="Law I.3 (No Hidden Defaults or Fallbacks)",
                message="Calling getattr() with a 3rd default argument is prohibited.",
            )
        elif func_node.id == "float" and node.args:
            first_arg = node.args[0]
            if (
                isinstance(first_arg, ast.Constant)
                and isinstance(first_arg.value, str)
                and first_arg.value.strip().lower() in ("nan", "+nan", "-nan")
            ):
                self._add(
                    lineno=node.lineno,
                    rule_id="FAIL-FAST-NO-NAN",
                    law_ref="Law I.2 (No NaN Substitution)",
                    message="Constructing float('nan') is strictly prohibited.",
                )

    def visit_Call(self, node: ast.Call) -> None:
        """Check for fallback calls, NaN construction, sys.exit in logic, and subprocess isolation."""
        if isinstance(node.func, ast.Name):
            self._check_name_call(node, node.func)
        elif isinstance(node.func, ast.Attribute):
            self._check_attribute_call(node, node.func)
        self.generic_visit(node)

    def _check_or_fallback_expr(self, expr: ast.AST) -> None:
        """Flag value-fallback usage of 'or' when the fallback operand is a non-boolean literal or container."""
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
            rightmost = expr.values[-1]
            is_fallback = False
            if isinstance(rightmost, (ast.List, ast.Dict, ast.Set, ast.Tuple)):
                is_fallback = True
            elif isinstance(rightmost, ast.Constant):
                if not isinstance(rightmost.value, bool) and rightmost.value is not None:
                    is_fallback = True
            if is_fallback:
                self._add(
                    lineno=expr.lineno,
                    rule_id="NO-FALLBACK-OR",
                    law_ref="Law I.3 (No Implicit 'or' Fallbacks)",
                    message=(
                        "Using 'x or <default_literal>' as a value fallback is prohibited. "
                        "Use explicit conditional validation."
                    ),
                )

    def visit_Assign(self, node: ast.Assign) -> None:
        """Check assignments for value-fallback 'or' expressions."""
        self._check_or_fallback_expr(node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Check annotated assignments for types and value-fallback 'or' expressions."""
        self._validate_type_annotation(node.annotation)
        if node.value is not None:
            self._check_or_fallback_expr(node.value)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        """Check return statements for value-fallback 'or' expressions."""
        if node.value is not None:
            self._check_or_fallback_expr(node.value)
        self.generic_visit(node)


def validate_file_ast_invariants(
    rel_path: str,
    content: str,
    has_syntax_err: bool,
) -> list[RuleViolation]:
    """Run text omission checks and in-process AST architectural invariants on one file."""
    violations: list[RuleViolation] = []
    violations.extend(validate_text_block_for_omissions(rel_path, "FILE", content))

    if is_python_source(rel_path, content) and not has_syntax_err:
        tree: ast.Module = parse_python_ast_compat(content, rel_path=rel_path)
        ast_checker = _StrictArchitecturalASTInvariants(
            file_path=rel_path,
            source=content,
        )
        ast_checker.visit(tree)
        violations.extend(ast_checker.violations)
    return violations


def validate_file_content(
    rel_path: str,
    content: str,
    *,
    profile: ValidationProfile | None = None,
) -> list[RuleViolation]:
    """Run Ruff static analysis and strict AST architectural invariants on a single file."""
    active_profile = profile if profile is not None else default_validation_profile()
    if not is_python_source(rel_path, content):
        return filter_violations_by_profile(
            validate_text_block_for_omissions(rel_path, "FILE", content),
            active_profile,
        )

    ruff_violations = _run_ruff_stdin_single(
        rel_path,
        content,
        target_python=active_profile.target_python,
    )
    has_syntax_err = any(v.rule_id == "RUFF-SYNTAX" for v in ruff_violations)
    ast_violations = validate_file_ast_invariants(rel_path, content, has_syntax_err)
    return filter_violations_by_profile(ruff_violations + ast_violations, active_profile)


def format_violation_report(
    violations: list[RuleViolation],
    op_statuses: list[OperationStatus],
) -> str:
    """Format a comprehensive, copy-paste-ready rejection report with ordered block summary."""
    grouped: dict[str, list[RuleViolation]] = {}
    for v in violations:
        if v.file_path not in grouped:
            grouped[v.file_path] = []
        grouped[v.file_path].append(v)

    sep_heavy = "=" * HEAVY_SEP_WIDTH
    sep_light = "-" * HEAVY_SEP_WIDTH
    out: list[str] = [
        sep_heavy,
        f"🚨 PATCH REJECTED: ARCHITECTURAL & STRUCTURAL VIOLATIONS DETECTED (Total: {len(violations)})",
        "All-or-Nothing Rollback: Zero files on disk were modified.",
        sep_heavy,
    ]

    if op_statuses:
        out.append("")
        out.append("📋 Patch Operations Summary (in patch order):")
        out.append(sep_light)
        for st in op_statuses:
            icon = "✅" if st.passed else "❌"
            out.append(f"  {icon} {st.op_type:<11} {st.rel_path} ({st.detail})")
        out.append(sep_light)

    out.append("")

    for file_path in sorted(grouped.keys()):
        file_violations = sorted(
            grouped[file_path], key=lambda item: item.line_number
        )
        out.append(f"File: {file_path} (Violations: {len(file_violations)})")
        out.append(sep_light)
        for v in file_violations:
            out.append(
                f"  ❌ Line {v.line_number:<4} | [{v.rule_id}] {v.law_reference}"
            )
            out.append(f"     Code:    {v.code_snippet}")
            if "\n" in v.message:
                msg_lines = v.message.splitlines()
                out.append(f"     Reason:  {msg_lines[0]}")
                for diff_ln in msg_lines[1:]:
                    out.append(diff_ln)
            else:
                out.append(f"     Reason:  {v.message}")
            out.append("")

    out.append(sep_heavy)
    out.append(
        "ACTION REQUIRED: Eradicate ALL root causes listed above and provide a complete, compliant devtool patch."
    )
    out.append(sep_heavy)
    return "\n".join(out)
