"""Language-aware signature and semantic call-graph extractors for project skeleton views."""

import ast
import json
import re
from pathlib import Path
from typing import Final

from devtool_pkg.constants import (
    MAX_ARG_STR_LEN,
    MAX_BASH_SIGNATURES_LIMIT,
    MAX_CALLS_SUMMARY_LIMIT,
    MAX_CLASS_FIELDS_LIMIT,
    MAX_CONFIG_KEYS_LIMIT,
    MAX_DECORATOR_LEN,
    MAX_EXEC_TAGS,
    MAX_KW_VAL_LEN,
    MAX_MARKDOWN_HEADERS_LIMIT,
    MAX_SIGNATURES_LIMIT,
    MAX_SUBPROC_ARGS_INSPECT,
    MIN_PAIR_COUNT,
    SIGNATURE_REST_MAX_LEN,
)
from devtool_pkg.errors import ConfigurationError

JS_TS_SIG_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*(export\s+)?(async\s+)?(function|class|interface|type)\s+([A-Za-z0-9_$]+)(.*?)(?:\{|=|$)",
    re.MULTILINE,
)

GO_RUST_SIG_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*(pub\s+)?(func|fn|type|struct|impl)\s+([A-Za-z0-9_]+)(.*?)(?:\{|$)",
    re.MULTILINE,
)

BASH_SIG_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*(function\s+)?([A-Za-z0-9_-]+)\s*\(\)\s*\{",
    re.MULTILINE,
)

SHORT_IDENTIFIER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9_.:/-]{1,28}$"
)

NF_SCRIPT_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:\$\{projectDir\}/|\$\{baseDir\}/)?([A-Za-z0-9_./-]+\.(?:py|sh|pl|R|nf))"
)

BOOL_FLAG_LABELS: Final[tuple[tuple[str, bool, str], ...]] = (
    ("primary_key", True, "PK"),
    ("unique", True, "UNIQUE"),
    ("index", True, "INDEX"),
    ("nullable", False, "NOT NULL"),
)

PASSTHROUGH_KWARGS: Final[frozenset[str]] = frozenset(
    {"back_populates", "default", "secondary"}
)

NF_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "for",
        "in",
        "do",
        "done",
        "while",
        "case",
        "esac",
        "echo",
        "cat",
        "cp",
        "mv",
        "rm",
        "mkdir",
        "cd",
        "pwd",
        "ls",
        "true",
        "false",
        "set",
        "export",
        "local",
        "def",
        "return",
        "error",
        "tuple",
        "val",
        "path",
        "file",
        "env",
        "stdout",
        "python",
        "python3",
        "bash",
        "sh",
        "run",
    }
)

IGNORED_CALL_NAMES: Final[frozenset[str]] = frozenset(
    {
        "Path",
        "PurePath",
        "Console",
        "Table",
        "Tree",
        "Progress",
        "TextColumn",
        "BarColumn",
        "ArgumentParser",
        "Column",
        "Field",
        "relationship",
        "ForeignKey",
        "UniqueConstraint",
        "Integer",
        "String",
        "Float",
        "Boolean",
        "DateTime",
        "Text",
        "Session",
        "select",
        "case",
        "func",
        "cast",
        "dataclass",
        "field",
        "frozenset",
        "defaultdict",
        "Counter",
    }
)


def _format_kwarg_constraint(kw: ast.keyword) -> str | None:
    """Format a single ORM/field keyword argument concisely."""
    if kw.arg is None:
        return None
    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
        for flag_name, flag_val, label in BOOL_FLAG_LABELS:
            if kw.arg == flag_name and kw.value.value is flag_val:
                return label
    if kw.arg in PASSTHROUGH_KWARGS:
        val_str = ast.unparse(kw.value)
        if len(val_str) <= MAX_KW_VAL_LEN:
            return f"{kw.arg}={val_str}"
    return None


def _format_class_call_assign(call_node: ast.Call) -> str:
    """Format ORM Column, relationship, Field, or generic descriptor call concisely."""
    func_label = ast.unparse(call_node.func)
    parts: list[str] = [
        ast.unparse(arg)
        for arg in call_node.args
        if len(ast.unparse(arg)) <= MAX_ARG_STR_LEN
    ]
    for kw in call_node.keywords:
        formatted = _format_kwarg_constraint(kw)
        if formatted is not None:
            parts.append(formatted)

    if not parts:
        return f"{func_label}()"
    return f"{func_label}({', '.join(parts)})"


def _extract_subproc_cmd_token(call_node: ast.Call) -> str | None:
    """Extract target binary or script name from a subprocess.run / Popen call."""
    if not call_node.args:
        return None
    first_arg = call_node.args[0]
    if not isinstance(first_arg, (ast.List, ast.Tuple)) or not first_arg.elts:
        return None

    for elt in first_arg.elts[:MAX_SUBPROC_ARGS_INSPECT]:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            token = elt.value.strip()
            if (
                token
                and not token.startswith("-")
                and token not in ("python", "python3", "bash", "sh", "run")
            ):
                return Path(token).name
        elif isinstance(elt, ast.JoinedStr):
            match_py = NF_SCRIPT_PATH_PATTERN.search(ast.unparse(elt))
            if match_py is not None:
                return match_py.group(1)
    return None


def _inspect_call_for_semantics(
    child: ast.Call,
    owner_name: str,
    trackable_symbols: frozenset[str],
    called_items: list[str],
    subproc_bins: list[str],
) -> None:
    """Record trackable function calls and subprocess executable names from one Call node."""
    if isinstance(child.func, ast.Name):
        fn_name = child.func.id
        if fn_name in trackable_symbols and fn_name != owner_name:
            call_repr = fn_name
            if child.args and isinstance(child.args[0], ast.Constant):
                first_val = child.args[0].value
                if isinstance(first_val, str) and SHORT_IDENTIFIER_PATTERN.match(
                    first_val
                ):
                    call_repr = f"{fn_name}('{first_val}')"
            if call_repr not in called_items:
                called_items.append(call_repr)
        return

    if not isinstance(child.func, ast.Attribute) or not isinstance(
        child.func.value, ast.Name
    ):
        return

    mod_name = child.func.value.id
    attr = child.func.attr
    if mod_name == "subprocess" and attr in (
        "run",
        "Popen",
        "call",
        "check_call",
        "check_output",
    ):
        tok = _extract_subproc_cmd_token(child)
        if tok is not None and tok not in subproc_bins:
            subproc_bins.append(tok)
    elif (
        mod_name == "shutil"
        and attr == "which"
        and child.args
        and isinstance(child.args[0], ast.Constant)
        and isinstance(child.args[0].value, str)
    ):
        bin_name = child.args[0].value.strip()
        if bin_name and bin_name not in subproc_bins:
            subproc_bins.append(bin_name)


def _extract_function_semantics(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    trackable_symbols: frozenset[str],
) -> str:
    """Scan function AST for calls to project/imported symbols and subprocess executions."""
    called_items: list[str] = []
    subproc_bins: list[str] = []

    for child in ast.walk(func_node):
        if isinstance(child, ast.Call):
            _inspect_call_for_semantics(
                child=child,
                owner_name=func_node.name,
                trackable_symbols=trackable_symbols,
                called_items=called_items,
                subproc_bins=subproc_bins,
            )

    tags: list[str] = []
    if called_items:
        shown_calls = ", ".join(called_items[:MAX_CALLS_SUMMARY_LIMIT])
        if len(called_items) > MAX_CALLS_SUMMARY_LIMIT:
            shown_calls += f", +{len(called_items) - MAX_CALLS_SUMMARY_LIMIT}"
        tags.append(f"calls: {shown_calls}")
    if subproc_bins:
        tags.append(f"exec: {', '.join(subproc_bins[:MAX_EXEC_TAGS])}")

    if not tags:
        return ""
    return f"  [{'; '.join(tags)}]"


def _format_decorators(decorators: list[ast.expr]) -> str:
    """Format function or class decorators compactly."""
    if not decorators:
        return ""
    dec_strs: list[str] = []
    for dec in decorators:
        raw_dec = ast.unparse(dec)
        if len(raw_dec) <= MAX_DECORATOR_LEN:
            dec_strs.append(f"@{raw_dec}")
        elif isinstance(dec, ast.Call):
            dec_strs.append(f"@{ast.unparse(dec.func)}(...)")
    if not dec_strs:
        return ""
    return " ".join(dec_strs) + " "


def _collect_python_trackables(
    body: list[ast.stmt],
) -> tuple[list[str], frozenset[str]]:
    """Collect module imports and trackable callable names from top-level statements."""
    imported_modules: list[str] = []
    trackable_symbols: set[str] = set()

    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                imported_modules.append(node.module)
            for alias in node.names:
                sym = alias.asname if alias.asname is not None else alias.name
                if sym not in IGNORED_CALL_NAMES and not sym.isupper():
                    trackable_symbols.add(sym)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            trackable_symbols.add(node.name)

    return list(dict.fromkeys(imported_modules)), frozenset(trackable_symbols)


def _format_func_sig(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    indent: str,
    trackable: frozenset[str],
) -> str:
    """Format a synchronous or asynchronous function signature with semantic call tags."""
    dec_prefix = _format_decorators(node.decorator_list)
    async_prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    args_str = ast.unparse(node.args)
    ret_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    sem_tags = _extract_function_semantics(node, trackable)
    return f"{indent}{dec_prefix}{async_prefix}def {node.name}({args_str}){ret_str}{sem_tags}"


def _format_class_sigs(
    node: ast.ClassDef,
    trackable: frozenset[str],
) -> list[str]:
    """Format a class header, its typed fields/ORM columns, and method signatures."""
    dec_prefix = _format_decorators(node.decorator_list)
    bases_str = (
        f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
    )
    out: list[str] = [f"{dec_prefix}class {node.name}{bases_str}:"]
    field_count = 0

    for sub in node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_format_func_sig(sub, "  ", trackable))
            continue
        if field_count >= MAX_CLASS_FIELDS_LIMIT:
            continue
        if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
            out.append(f"  {sub.target.id}: {ast.unparse(sub.annotation)}")
            field_count += 1
        elif isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            target_node = sub.targets[0]
            if isinstance(target_node, ast.Name):
                if isinstance(sub.value, ast.Call):
                    out.append(
                        f"  {target_node.id} = {_format_class_call_assign(sub.value)}"
                    )
                    field_count += 1
                elif isinstance(sub.value, ast.Constant):
                    out.append(f"  {target_node.id} = {ast.unparse(sub.value)}")
                    field_count += 1
    return out


def extract_python_signatures(content: str) -> list[str]:
    """Extract imports, type aliases, constants, ORM/dataclass fields, methods, and call graphs."""
    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        raise ConfigurationError(
            f"Failed to parse Python AST for signature extraction at line {exc.lineno}: {exc.msg}"
        ) from exc

    unique_mods, frozen_trackable = _collect_python_trackables(tree.body)
    sigs: list[str] = []
    if unique_mods:
        sigs.append(f"[imports: {', '.join(unique_mods)}]")

    for node in tree.body:
        if type(node).__name__ == "TypeAlias":
            sigs.append(
                f"type {ast.unparse(getattr(node, 'name'))} = {ast.unparse(getattr(node, 'value'))}"
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            sigs.append(f"const {node.target.id}: {ast.unparse(node.annotation)}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    sigs.append(f"const {target.id}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sigs.append(_format_func_sig(node, "", frozen_trackable))
        elif isinstance(node, ast.ClassDef):
            sigs.extend(_format_class_sigs(node, frozen_trackable))

    return sigs[:MAX_SIGNATURES_LIMIT]


def _extract_nf_process_execs(block_lines: list[str]) -> list[str]:
    """Extract executed scripts and leading command binaries from a Nextflow process body."""
    execs: list[str] = []
    in_script_block = False

    for raw_ln in block_lines:
        ln = raw_ln.strip()
        if ln.startswith('"""') or ln.startswith("'''"):
            in_script_block = not in_script_block
            ln_content = ln.strip("\"'").strip()
            if not ln_content:
                continue
        else:
            ln_content = ln

        for script_match in NF_SCRIPT_PATH_PATTERN.finditer(ln_content):
            rel_script = script_match.group(1)
            if rel_script not in execs:
                execs.append(rel_script)

        if in_script_block and ln_content and not ln_content.startswith("#"):
            first_tok = ln_content.split()[0].strip("\"'\\$")
            if (
                first_tok
                and first_tok not in NF_STOPWORDS
                and SHORT_IDENTIFIER_PATTERN.match(first_tok)
                and not first_tok.startswith("-")
                and "=" not in first_tok
                and first_tok not in execs
            ):
                execs.append(first_tok)

    return execs[:MAX_EXEC_TAGS]


def _collect_nf_includes_and_procs(
    lines: list[str],
) -> tuple[list[str], list[str]]:
    """Collect Nextflow include declarations and callable process names."""
    include_sigs: list[str] = []
    known_callables: list[str] = []

    for line in lines:
        line_s = line.strip()
        if line_s.startswith("include ") and "{" in line_s:
            parts = line_s.split("from")
            if len(parts) == MIN_PAIR_COUNT:
                inc_raw = (
                    parts[0]
                    .replace("include", "")
                    .replace("{", "")
                    .replace("}", "")
                    .strip()
                )
                from_path = parts[1].strip().strip("'\"")
                include_sigs.append(f"include: {inc_raw} from '{from_path}'")
                for item in inc_raw.split(";"):
                    item_clean = item.strip()
                    if not item_clean:
                        continue
                    alias_name = (
                        item_clean.split(" as ")[-1].strip()
                        if " as " in item_clean
                        else item_clean
                    )
                    if alias_name:
                        known_callables.append(alias_name)
        elif line_s.startswith("process ") and "{" in line_s:
            p_parts = line_s.split()
            if len(p_parts) >= MIN_PAIR_COUNT:
                p_name = p_parts[1].replace("{", "").strip()
                if p_name:
                    known_callables.append(p_name)

    return include_sigs, known_callables


def _extract_nf_block(
    lines: list[str],
    start_idx: int,
) -> tuple[list[str], int]:
    """Read a brace-delimited Nextflow process or workflow block starting at start_idx."""
    header = lines[start_idx].strip()
    brace_depth = header.count("{") - header.count("}")
    body_lines: list[str] = []
    idx = start_idx + 1
    total_lines = len(lines)

    while idx < total_lines and brace_depth > 0:
        cur_line = lines[idx]
        brace_depth += cur_line.count("{") - cur_line.count("}")
        body_lines.append(cur_line)
        idx += 1
    return body_lines, idx


def _format_nf_block_sig(
    header_line: str,
    body_lines: list[str],
    known_callables: list[str],
) -> str:
    """Format a Nextflow process or workflow signature with its execution or call chain."""
    is_proc = header_line.startswith("process ")
    tokens = header_line.split()
    name = (
        tokens[1].replace("{", "").strip()
        if len(tokens) >= MIN_PAIR_COUNT and tokens[1] != "{"
        else "<entry>"
    )
    if is_proc:
        exec_list = _extract_nf_process_execs(body_lines)
        suffix = f"  [exec: {', '.join(exec_list)}]" if exec_list else ""
        return f"process {name}{suffix}"

    body_text = "\n".join(body_lines)
    called_procs: list[str] = []
    for cand in known_callables:
        if re.search(rf"\b{re.escape(cand)}\s*\(", body_text) and cand not in called_procs:
            called_procs.append(cand)
    suffix = f"  [calls: {' -> '.join(called_procs)}]" if called_procs else ""
    return f"workflow {name}{suffix}"


def extract_nextflow_signatures(content: str) -> list[str]:
    """Extract includes, processes with executed scripts/binaries, and workflows with call chains."""
    lines = content.splitlines()
    sigs, known_callables = _collect_nf_includes_and_procs(lines)

    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        line_s = lines[idx].strip()
        if (line_s.startswith("process ") or line_s.startswith("workflow")) and "{" in line_s:
            body_lines, next_idx = _extract_nf_block(lines, idx)
            sigs.append(_format_nf_block_sig(line_s, body_lines, known_callables))
            idx = next_idx
            continue
        idx += 1

    return sigs[:MAX_SIGNATURES_LIMIT]


def extract_js_ts_signatures(content: str) -> list[str]:
    """Extract function, class, interface, and type declarations from JS/TS files."""
    sigs: list[str] = []
    for match in JS_TS_SIG_PATTERN.finditer(content):
        _, async_kw, kind, name, rest = match.groups()
        async_str = "async " if async_kw else ""
        rest_clean = rest.strip()[:SIGNATURE_REST_MAX_LEN]
        sigs.append(f"{async_str}{kind} {name}{rest_clean}")
    return sigs[:MAX_SIGNATURES_LIMIT]


def extract_go_rust_signatures(content: str) -> list[str]:
    """Extract function, struct, and impl declarations from Go/Rust files."""
    sigs: list[str] = []
    for match in GO_RUST_SIG_PATTERN.finditer(content):
        pub, kind, name, rest = match.groups()
        pub_str = "pub " if pub else ""
        sigs.append(
            f"{pub_str}{kind} {name}{rest.strip()[:SIGNATURE_REST_MAX_LEN]}"
        )
    return sigs[:MAX_SIGNATURES_LIMIT]


def extract_config_signatures(path: Path, content: str) -> list[str]:
    """Extract top-level keys or section headers from YAML, JSON, and TOML files."""
    ext = path.suffix.lower()
    if ext in (".yaml", ".yml"):
        keys: list[str] = []
        for line in content.splitlines():
            if (
                line
                and not line.startswith(" ")
                and not line.startswith("#")
                and ":" in line
            ):
                key_name = line.split(":")[0].strip()
                if key_name:
                    keys.append(key_name)
        if keys:
            return [f"keys: [{', '.join(keys[:MAX_CONFIG_KEYS_LIMIT])}]"]
    elif ext == ".json":
        try:
            parsed: dict[str, str | int | float | bool | None] | list[str] = (
                json.loads(content)
            )
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Invalid JSON in '{path}': {exc.msg} at line {exc.lineno}"
            ) from exc
        if isinstance(parsed, dict):
            str_keys = [
                str(k) for k in list(parsed.keys())[:MAX_CONFIG_KEYS_LIMIT]
            ]
            return [f"keys: [{', '.join(str_keys)}]"]
    elif ext == ".toml":
        sections = [
            ln.strip()
            for ln in content.splitlines()
            if ln.strip().startswith("[") and ln.strip().endswith("]")
        ]
        if sections:
            return sections[:MAX_CONFIG_KEYS_LIMIT]
    return []


def extract_markdown_signatures(content: str) -> list[str]:
    """Extract heading lines from Markdown/reStructuredText files."""
    headers: list[str] = []
    for line in content.splitlines():
        if line.startswith("#"):
            headers.append(line.strip())
    return headers[:MAX_MARKDOWN_HEADERS_LIMIT]


def extract_bash_signatures(content: str) -> list[str]:
    """Extract shell function definitions from Bash/Zsh scripts."""
    sigs: list[str] = []
    for match in BASH_SIG_PATTERN.finditer(content):
        sigs.append(f"function {match.group(2)}()")
    return sigs[:MAX_BASH_SIGNATURES_LIMIT]


def extract_file_signatures(path: Path) -> list[str]:
    """Dispatch signature extraction based on file extension or shebang."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigurationError(
            f"Failed to read file '{path}' for signature extraction: {exc}"
        ) from exc

    ext = path.suffix.lower()
    lines = content.splitlines()
    first_line = lines[0].strip() if lines else ""

    if ext in (".py", ".pyi") or (
        first_line.startswith("#!") and "python" in first_line
    ):
        return extract_python_signatures(content)
    if ext in (".sh", ".bash", ".zsh") or (
        first_line.startswith("#!")
        and any(sh in first_line for sh in ("bash", "sh", "zsh"))
    ):
        return extract_bash_signatures(content)
    if ext == ".nf":
        return extract_nextflow_signatures(content)
    if ext in (".js", ".jsx", ".ts", ".tsx") or (
        first_line.startswith("#!") and "node" in first_line
    ):
        return extract_js_ts_signatures(content)
    if ext in (".go", ".rs"):
        return extract_go_rust_signatures(content)
    if ext in (".yaml", ".yml", ".json", ".toml"):
        return extract_config_signatures(path, content)
    if ext in (".md", ".rst"):
        return extract_markdown_signatures(content)

    return []
