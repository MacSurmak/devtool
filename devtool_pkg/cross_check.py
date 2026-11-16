"""Whole-repository cross-file contract verification and Pyright overlay type checker."""

import ast
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Final, TypedDict

from devtool_pkg.constants import PYRIGHT_TIMEOUT_SEC, SUBPROCESS_TIMEOUT_SEC
from devtool_pkg.errors import ConfigurationError
from devtool_pkg.models import (
    ClassContract,
    FunctionSignatureContract,
    ModuleContract,
    RuleViolation,
)

IGNORED_REPO_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".ai",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)

PYRIGHT_IGNORED_EXTERNAL_RULES: Final[frozenset[str]] = frozenset(
    {"reportMissingImports", "reportMissingModuleSource"}
)


class _PyrightPos(TypedDict):
    line: int
    character: int


class _PyrightRange(TypedDict):
    start: _PyrightPos
    end: _PyrightPos


class _PyrightDiag(TypedDict, total=False):
    file: str
    severity: str
    message: str
    rule: str
    range: _PyrightRange


class _PyrightJson(TypedDict, total=False):
    generalDiagnostics: list[_PyrightDiag]


def _extract_line(lines: list[str], lineno: int) -> str:
    """Safely extract a 1-indexed source line for violation reporting."""
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return "<unknown line>"


def _rel_path_to_module(rel_path: str) -> str:
    """Convert a relative Python file path into its dotted module import path."""
    p = Path(rel_path)
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _has_ruff_syntax_error(rel_path: str, content: str) -> bool:
    """Check quickly via Ruff whether a Python file has syntax errors."""
    cmd = [
        "ruff",
        "check",
        "--isolated",
        "--output-format=json",
        "--select=E9",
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
            "Required industrial linter 'ruff' is not installed."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ConfigurationError(
            f"Ruff syntax check timed out on '{rel_path}'."
        ) from exc

    raw_out = completed.stdout.strip()
    return bool(raw_out and raw_out != "[]")


def _build_func_contract(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    rel_path: str,
) -> FunctionSignatureContract:
    """Extract positional and keyword parameter contract from an AST function node."""
    pos_args = [
        a.arg
        for a in (list(node.args.posonlyargs) + list(node.args.args))
        if a.arg not in ("self", "cls")
    ]
    kwonly_args = [a.arg for a in node.args.kwonlyargs]
    all_names = frozenset(pos_args + kwonly_args)

    num_pos_defaults = len(node.args.defaults)
    req_pos = (
        pos_args[: len(pos_args) - num_pos_defaults]
        if num_pos_defaults > 0
        else pos_args
    )
    req_kw = [
        a.arg
        for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
        if d is None
    ]
    max_pos = None if node.args.vararg is not None else len(pos_args)

    return FunctionSignatureContract(
        func_name=node.name,
        def_file=rel_path,
        def_line=node.lineno,
        pos_names=tuple(pos_args),
        all_arg_names=all_names,
        required_arg_names=frozenset(req_pos + req_kw),
        max_pos_args=max_pos,
        has_kwargs=(node.args.kwarg is not None),
    )


def _build_class_contract(node: ast.ClassDef, rel_path: str) -> ClassContract:
    """Extract __init__ and method parameter contracts from a top-level class."""
    init_contract: FunctionSignatureContract | None = None
    methods: dict[str, FunctionSignatureContract] = {}

    for sub in node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fc = _build_func_contract(sub, rel_path)
            if sub.name == "__init__":
                init_contract = fc
            else:
                methods[sub.name] = fc

    return ClassContract(
        class_name=node.name,
        def_file=rel_path,
        def_line=node.lineno,
        init_contract=init_contract,
        methods=methods,
    )


def _extract_module_contract(rel_path: str, content: str) -> ModuleContract:
    """Parse a syntactically valid Python file and extract its exported contracts."""
    compiled = compile(
        content, filename=rel_path, mode="exec", flags=ast.PyCF_ONLY_AST
    )
    tree: ast.Module = compiled
    exports: set[str] = set()
    funcs: dict[str, FunctionSignatureContract] = {}
    classes: dict[str, ClassContract] = {}

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            exports.add(stmt.name)
            funcs[stmt.name] = _build_func_contract(stmt, rel_path)
        elif isinstance(stmt, ast.ClassDef):
            exports.add(stmt.name)
            classes[stmt.name] = _build_class_contract(stmt, rel_path)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    exports.add(t.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            exports.add(stmt.target.id)
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            exports.add(ast.unparse(stmt.name))
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                exports.add(alias.asname if alias.asname is not None else alias.name)

    return ModuleContract(
        module_name=_rel_path_to_module(rel_path),
        rel_path=rel_path,
        exported_symbols=frozenset(exports),
        functions=funcs,
        classes=classes,
    )


def _verify_call_site(
    call_node: ast.Call,
    contract: FunctionSignatureContract,
    caller_path: str,
    caller_lines: list[str],
    display_name: str,
) -> list[RuleViolation]:
    """Verify that a call node matches the target FunctionSignatureContract."""
    has_star = any(isinstance(a, ast.Starred) for a in call_node.args)
    has_dstar = any(kw.arg is None for kw in call_node.keywords)
    if has_star or has_dstar:
        return []

    violations: list[RuleViolation] = []
    snippet = _extract_line(caller_lines, call_node.lineno)

    if (
        contract.max_pos_args is not None
        and len(call_node.args) > contract.max_pos_args
    ):
        violations.append(
            RuleViolation(
                file_path=caller_path,
                line_number=call_node.lineno,
                rule_id="CROSS-FILE-SIGNATURE-MISMATCH",
                law_reference="Law I.6 (Cross-Module Boundary Contract)",
                code_snippet=snippet,
                message=(
                    f"[BROKEN CALL SITE] Call to '{display_name}()' (defined in {contract.def_file}:{contract.def_line}) "
                    f"passes {len(call_node.args)} positional args, but signature accepts at most {contract.max_pos_args}."
                ),
            )
        )

    bound_args: set[str] = set(contract.pos_names[: len(call_node.args)])
    for kw in call_node.keywords:
        if kw.arg is None:
            continue
        if not contract.has_kwargs and kw.arg not in contract.all_arg_names:
            accepted = ", ".join(sorted(contract.all_arg_names))
            violations.append(
                RuleViolation(
                    file_path=caller_path,
                    line_number=call_node.lineno,
                    rule_id="CROSS-FILE-SIGNATURE-MISMATCH",
                    law_reference="Law I.6 (Cross-Module Boundary Contract)",
                    code_snippet=snippet,
                    message=(
                        f"[BROKEN CALL SITE] Call to '{display_name}()' (defined in {contract.def_file}:{contract.def_line}) "
                        f"passes unknown keyword argument '{kw.arg}' (accepted: {accepted})."
                    ),
                )
            )
        bound_args.add(kw.arg)

    missing_reqs = sorted(contract.required_arg_names - bound_args)
    if missing_reqs:
        violations.append(
            RuleViolation(
                file_path=caller_path,
                line_number=call_node.lineno,
                rule_id="CROSS-FILE-SIGNATURE-MISMATCH",
                law_reference="Law I.6 (Cross-Module Boundary Contract)",
                code_snippet=snippet,
                message=(
                    f"[BROKEN CALL SITE] Call to '{display_name}()' (defined in {contract.def_file}:{contract.def_line}) "
                    f"is missing required argument(s): {', '.join(missing_reqs)}."
                ),
            )
        )
    return violations


def _process_import_node(
    node: ast.Import,
    caller_path: str,
    lines: list[str],
    deleted_modules: frozenset[str],
    staged_contracts: dict[str, ModuleContract],
    tracked_mod_aliases: dict[str, str],
) -> list[RuleViolation]:
    """Check standard import statements for deleted modules and record module aliases."""
    violations: list[RuleViolation] = []
    for alias in node.names:
        if alias.name in deleted_modules:
            violations.append(
                RuleViolation(
                    file_path=caller_path,
                    line_number=node.lineno,
                    rule_id="CROSS-FILE-DELETED-IMPORT",
                    law_reference="Law I.6 (Cross-Module Boundary Contract)",
                    code_snippet=_extract_line(lines, node.lineno),
                    message=f"[BROKEN IMPORT] Module '{caller_path}' imports '{alias.name}', which was deleted by this patch!",
                )
            )
        elif alias.name in staged_contracts:
            local_alias = alias.asname if alias.asname is not None else alias.name
            tracked_mod_aliases[local_alias] = alias.name
    return violations


def _process_import_from_node(
    node: ast.ImportFrom,
    caller_path: str,
    lines: list[str],
    deleted_modules: frozenset[str],
    staged_contracts: dict[str, ModuleContract],
    all_known_modules: frozenset[str],
    tracked_funcs: dict[str, FunctionSignatureContract],
    tracked_classes: dict[str, ClassContract],
) -> list[RuleViolation]:
    """Check from-import statements for deleted modules, missing symbols, and callable bindings."""
    if node.module is None:
        return []
    mod_name = node.module
    if mod_name in deleted_modules:
        return [
            RuleViolation(
                file_path=caller_path,
                line_number=node.lineno,
                rule_id="CROSS-FILE-DELETED-IMPORT",
                law_reference="Law I.6 (Cross-Module Boundary Contract)",
                code_snippet=_extract_line(lines, node.lineno),
                message=f"[BROKEN IMPORT] Module '{caller_path}' imports from '{mod_name}', which was deleted by this patch!",
            )
        ]

    violations: list[RuleViolation] = []
    for alias in node.names:
        full_submod = f"{mod_name}.{alias.name}"
        local_name = alias.asname if alias.asname is not None else alias.name
        if full_submod in deleted_modules:
            violations.append(
                RuleViolation(
                    file_path=caller_path,
                    line_number=node.lineno,
                    rule_id="CROSS-FILE-DELETED-IMPORT",
                    law_reference="Law I.6 (Cross-Module Boundary Contract)",
                    code_snippet=_extract_line(lines, node.lineno),
                    message=f"[BROKEN IMPORT] Module '{caller_path}' imports deleted submodule '{full_submod}'!",
                )
            )
        elif mod_name in staged_contracts:
            contract = staged_contracts[mod_name]
            if (
                alias.name != "*"
                and alias.name not in contract.exported_symbols
                and full_submod not in all_known_modules
            ):
                violations.append(
                    RuleViolation(
                        file_path=caller_path,
                        line_number=node.lineno,
                        rule_id="CROSS-FILE-MISSING-SYMBOL",
                        law_reference="Law I.6 (Cross-Module Boundary Contract)",
                        code_snippet=_extract_line(lines, node.lineno),
                        message=(
                            f"[BROKEN IMPORT] '{caller_path}' imports '{alias.name}' from '{mod_name}', "
                            f"but '{alias.name}' does not exist in '{contract.rel_path}'."
                        ),
                    )
                )
            elif alias.name in contract.functions:
                tracked_funcs[local_name] = contract.functions[alias.name]
            elif alias.name in contract.classes:
                tracked_classes[local_name] = contract.classes[alias.name]
    return violations


def _check_attr_call_on_module(
    call_node: ast.Call,
    func_attr: ast.Attribute,
    caller_path: str,
    lines: list[str],
    tracked_mod_aliases: dict[str, str],
    staged_contracts: dict[str, ModuleContract],
) -> list[RuleViolation]:
    """Validate calls of the form module_alias.func(...) or module_alias.Class(...)."""
    if not isinstance(func_attr.value, ast.Name):
        return []
    alias_name = func_attr.value.id
    if alias_name not in tracked_mod_aliases:
        return []
    mod_name = tracked_mod_aliases[alias_name]
    if mod_name not in staged_contracts:
        return []

    contract = staged_contracts[mod_name]
    target_sym = func_attr.attr
    if target_sym not in contract.exported_symbols:
        return [
            RuleViolation(
                file_path=caller_path,
                line_number=call_node.lineno,
                rule_id="CROSS-FILE-MISSING-SYMBOL",
                law_reference="Law I.6 (Cross-Module Boundary Contract)",
                code_snippet=_extract_line(lines, call_node.lineno),
                message=(
                    f"[BROKEN REFERENCE] '{caller_path}' accesses '{alias_name}.{target_sym}', "
                    f"which does not exist in '{contract.rel_path}'."
                ),
            )
        ]

    if target_sym in contract.functions:
        return _verify_call_site(
            call_node,
            contract.functions[target_sym],
            caller_path,
            lines,
            f"{alias_name}.{target_sym}",
        )
    if target_sym in contract.classes:
        init_c = contract.classes[target_sym].init_contract
        if init_c is not None:
            return _verify_call_site(
                call_node,
                init_c,
                caller_path,
                lines,
                f"{alias_name}.{target_sym}",
            )
    return []


def _check_caller_ast(
    caller_path: str,
    caller_content: str,
    deleted_modules: frozenset[str],
    staged_contracts: dict[str, ModuleContract],
    all_known_modules: frozenset[str],
) -> list[RuleViolation]:
    """Scan a single repository file for broken imports or mismatched calls to patched modules."""
    compiled = compile(
        caller_content,
        filename=caller_path,
        mode="exec",
        flags=ast.PyCF_ONLY_AST,
    )
    tree: ast.Module = compiled
    lines = caller_content.splitlines()
    violations: list[RuleViolation] = []

    tracked_funcs: dict[str, FunctionSignatureContract] = {}
    tracked_classes: dict[str, ClassContract] = {}
    tracked_mod_aliases: dict[str, str] = {}

    caller_mod = _rel_path_to_module(caller_path)
    if caller_mod in staged_contracts:
        for fn_k, fn_v in staged_contracts[caller_mod].functions.items():
            tracked_funcs[fn_k] = fn_v
        for cl_k, cl_v in staged_contracts[caller_mod].classes.items():
            tracked_classes[cl_k] = cl_v

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            violations.extend(
                _process_import_node(
                    node,
                    caller_path,
                    lines,
                    deleted_modules,
                    staged_contracts,
                    tracked_mod_aliases,
                )
            )
        elif isinstance(node, ast.ImportFrom):
            violations.extend(
                _process_import_from_node(
                    node,
                    caller_path,
                    lines,
                    deleted_modules,
                    staged_contracts,
                    all_known_modules,
                    tracked_funcs,
                    tracked_classes,
                )
            )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            fn_id = node.func.id
            if fn_id in tracked_funcs:
                violations.extend(
                    _verify_call_site(
                        node, tracked_funcs[fn_id], caller_path, lines, fn_id
                    )
                )
            elif fn_id in tracked_classes:
                init_c = tracked_classes[fn_id].init_contract
                if init_c is not None:
                    violations.extend(
                        _verify_call_site(
                            node, init_c, caller_path, lines, fn_id
                        )
                    )
        elif isinstance(node.func, ast.Attribute):
            violations.extend(
                _check_attr_call_on_module(
                    node,
                    node.func,
                    caller_path,
                    lines,
                    tracked_mod_aliases,
                    staged_contracts,
                )
            )

    return violations


def _collect_repo_python_files(
    root: Path,
    staged_files: dict[str, str],
    deleted_paths: set[str],
) -> dict[str, str]:
    """Read all non-ignored repository Python files merged with in-memory staged changes."""
    repo_py_files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in IGNORED_REPO_DIRS and not d.startswith(".")
        ]
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            full_p = Path(dirpath) / fname
            rel_p = str(full_p.relative_to(root)).replace("\\", "/")
            if rel_p in deleted_paths or rel_p in staged_files:
                continue
            repo_py_files[rel_p] = full_p.read_text(encoding="utf-8", errors="replace")

    for rel_p, content in staged_files.items():
        if rel_p.endswith(".py"):
            repo_py_files[rel_p] = content
    return repo_py_files


def validate_repo_cross_references(
    root: Path,
    staged_files: dict[str, str],
    deleted_paths: set[str],
) -> list[RuleViolation]:
    """Verify cross-file imports, function calls, and class constructors across the repository."""
    repo_py_files = _collect_repo_python_files(root, staged_files, deleted_paths)
    deleted_modules = frozenset(
        _rel_path_to_module(dp) for dp in deleted_paths if dp.endswith(".py")
    )
    all_known_modules = frozenset(_rel_path_to_module(rp) for rp in repo_py_files)

    staged_syntax_errors: set[str] = set()
    staged_contracts: dict[str, ModuleContract] = {}
    for rel_p, content in staged_files.items():
        if not rel_p.endswith(".py"):
            continue
        if _has_ruff_syntax_error(rel_p, content):
            staged_syntax_errors.add(rel_p)
        else:
            mc = _extract_module_contract(rel_p, content)
            staged_contracts[mc.module_name] = mc

    violations: list[RuleViolation] = []
    for caller_path, caller_content in sorted(repo_py_files.items()):
        if caller_path in staged_syntax_errors or _has_ruff_syntax_error(
            caller_path, caller_content
        ):
            continue
        violations.extend(
            _check_caller_ast(
                caller_path=caller_path,
                caller_content=caller_content,
                deleted_modules=deleted_modules,
                staged_contracts=staged_contracts,
                all_known_modules=all_known_modules,
            )
        )
    return violations


def _populate_pyright_overlay(
    root: Path,
    overlay_root: Path,
    staged_files: dict[str, str],
    deleted_paths: set[str],
) -> None:
    """Create a zero-mutation symlinked overlay of the repository with staged files applied."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in IGNORED_REPO_DIRS and not d.startswith(".")
        ]
        for fname in filenames:
            src_file = Path(dirpath) / fname
            rel_p = str(src_file.relative_to(root)).replace("\\", "/")
            if rel_p in deleted_paths or rel_p in staged_files:
                continue
            dst_file = overlay_root / rel_p
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_file, dst_file)

    for rel_p, content in staged_files.items():
        dst_file = overlay_root / rel_p
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_text(content, encoding="utf-8")


def _parse_pyright_violations(
    raw_json: str,
    overlay_root: Path,
    target_filter: frozenset[str] | None,
) -> list[RuleViolation]:
    """Convert Pyright JSON diagnostics into RuleViolations, filtering external container imports."""
    try:
        parsed: _PyrightJson = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Failed to parse Pyright JSON output: {exc.msg}"
        ) from exc

    diagnostics = (
        parsed["generalDiagnostics"] if "generalDiagnostics" in parsed else []
    )
    overlay_prefix = str(overlay_root.resolve()) + "/"
    violations: list[RuleViolation] = []

    for diag in diagnostics:
        severity = diag["severity"] if "severity" in diag else "error"
        rule = diag["rule"] if "rule" in diag else "typeCheck"
        if severity != "error" or rule in PYRIGHT_IGNORED_EXTERNAL_RULES:
            continue

        raw_file = diag["file"] if "file" in diag else ""
        rel_p = (
            raw_file[len(overlay_prefix) :]
            if raw_file.startswith(overlay_prefix)
            else raw_file
        ).replace("\\", "/")
        if target_filter is not None and rel_p not in target_filter:
            continue

        lineno = 1
        if "range" in diag and "start" in diag["range"]:
            lineno = int(diag["range"]["start"]["line"]) + 1

        file_on_overlay = overlay_root / rel_p
        snippet = "<unknown>"
        if file_on_overlay.exists():
            snippet = _extract_line(
                file_on_overlay.read_text(encoding="utf-8", errors="replace").splitlines(),
                lineno,
            )

        msg = diag["message"] if "message" in diag else "Type checking error"
        violations.append(
            RuleViolation(
                file_path=rel_p,
                line_number=lineno,
                rule_id="PYRIGHT-TYPE-ERROR",
                law_reference=f"Law I.9 (Pyright Type Safety: {rule})",
                code_snippet=snippet,
                message=msg,
            )
        )
    return violations


def run_pyright_overlay(
    root: Path,
    staged_files: dict[str, str],
    deleted_paths: set[str],
    target_filter: frozenset[str] | None,
) -> list[RuleViolation]:
    """Execute Pyright across the entire repository overlay with staged changes applied."""
    pyright_bin = shutil.which("pyright")
    if pyright_bin is None:
        raise ConfigurationError(
            "Required type checker 'pyright' is not installed. Install it via: pip install pyright"
        )

    with tempfile.TemporaryDirectory(prefix="devtool_pyright_") as tmp_dir_str:
        overlay_root = Path(tmp_dir_str)
        _populate_pyright_overlay(root, overlay_root, staged_files, deleted_paths)
        try:
            completed = subprocess.run(
                [pyright_bin, "--outputjson"],
                cwd=str(overlay_root),
                env=dict(os.environ),
                capture_output=True,
                text=True,
                timeout=PYRIGHT_TIMEOUT_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ConfigurationError(
                f"Pyright type check timed out after {PYRIGHT_TIMEOUT_SEC}s."
            ) from exc

        raw_out = completed.stdout.strip()
        if not raw_out:
            raise ConfigurationError(
                f"Pyright produced empty output (exit {completed.returncode}): {completed.stderr}"
            )
        return _parse_pyright_violations(raw_out, overlay_root, target_filter)
