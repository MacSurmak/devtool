"""Transactional all-or-nothing patch parser, in-memory staging, and git manager."""

import difflib
import os
from pathlib import Path

from devtool_pkg.constants import (
    AI_DIR_NAME,
    CLOSE_MARK,
    COMMIT_PATTERN,
    CREATE_PATTERN,
    DEFAULT_DUMPIGNORE_TEMPLATE,
    DEFAULT_GITIGNORE_TEMPLATE,
    DELETE_PATTERN,
    FILE_WIDE_FATAL_RULES,
    HEADER_CREATE_PATTERN,
    HEADER_DELETE_PATTERN,
    HEADER_SEARCH_PATTERN,
    HEAVY_SEP_WIDTH,
    LONG_SCAN_STEP,
    MAX_DIRECT_SCAN_LINES,
    MAX_LEGACY_WARNINGS_DISPLAY,
    MAX_PREVIEW_LINES,
    MIN_ANCHOR_SUBSTR_LEN,
    MIN_SIMILARITY_RATIO,
    MIN_WINDOW_MARGIN,
    OPEN_MARK,
    PATCH_PLACEHOLDER_TEXT,
    REPLACE_PATTERN,
    SEP_MARK,
    SHORT_SCAN_STEP,
    SUBPROCESS_TIMEOUT_SEC,
    WINDOW_MARGIN_DIVISOR,
)
from devtool_pkg.cross_check import (
    IGNORED_REPO_DIRS,
    run_fast_overlay_checks,
)
from devtool_pkg.errors import ConfigurationError, PatchRejectedError
from devtool_pkg.ignore import load_dumpignore_rules
from devtool_pkg.models import (
    CreateOp,
    DeleteOp,
    DevtoolConfig,
    OperationStatus,
    OrderedPatchOp,
    ParsedPatch,
    ReplaceOp,
    RuleViolation,
    WorkspacePaths,
)
from devtool_pkg.runner import (
    get_current_branch,
    get_project_root,
    get_workspace_paths,
    is_git_repo,
    load_config,
    resolve_path,
    run_git,
    run_process,
    save_config,
)
from devtool_pkg.validator import (
    format_violation_report,
    is_python_source,
    validate_commit_message,
    filter_violations_by_profile,
    load_validation_profile,
    validate_file_ast_invariants,
    validate_text_block_for_omissions,
)


def _find_slice_from_starts(
    content_stripped: list[str],
    search_joined: str,
    starts: list[int],
    min_win: int,
    max_win: int,
) -> tuple[float, tuple[int, int]]:
    """Score candidate line slices anchored at matching starting lines."""
    best_ratio = 0.0
    best_slice = (0, min(len(content_stripped), min_win))
    for start_idx in starts:
        for win in range(min_win, max_win + 1):
            end_idx = min(len(content_stripped), start_idx + win)
            chunk = "\n".join(ln for ln in content_stripped[start_idx:end_idx] if ln)
            ratio = difflib.SequenceMatcher(None, search_joined, chunk).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_slice = (start_idx, end_idx)
    return best_ratio, best_slice


def _find_slice_full_scan(
    content_stripped: list[str],
    search_joined: str,
    target_len: int,
    min_win: int,
) -> tuple[float, tuple[int, int]]:
    """Scan across the whole file to locate the closest slice when no anchor line matched."""
    best_ratio = 0.0
    best_slice = (0, min(len(content_stripped), target_len))
    step = (
        SHORT_SCAN_STEP
        if len(content_stripped) <= MAX_DIRECT_SCAN_LINES
        else LONG_SCAN_STEP
    )
    limit = max(1, len(content_stripped) - min_win + 1)
    for start_idx in range(0, limit, step):
        end_idx = min(len(content_stripped), start_idx + target_len)
        chunk = "\n".join(ln for ln in content_stripped[start_idx:end_idx] if ln)
        ratio = difflib.SequenceMatcher(None, search_joined, chunk).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_slice = (start_idx, end_idx)
    return best_ratio, best_slice


def _build_search_mismatch_diff(
    file_path: str,
    content: str,
    search_block: str,
) -> tuple[int, str]:
    """Find the closest matching slice in content and build a unified diff diagnostic."""
    search_lines = search_block.splitlines()
    search_stripped = [ln.strip() for ln in search_lines if ln.strip()]
    if not search_stripped:
        return 1, "SEARCH block is empty."

    content_lines = content.splitlines()
    if not content_lines:
        return 1, f"File '{file_path}' is empty."

    content_stripped = [ln.strip() for ln in content_lines]
    target_len = len(search_lines)
    margin = max(MIN_WINDOW_MARGIN, target_len // WINDOW_MARGIN_DIVISOR)
    min_win = max(1, target_len - margin)
    max_win = min(len(content_lines), target_len + margin + 1)

    anchor_line = search_stripped[0]
    candidate_starts = [
        idx
        for idx, c_ln in enumerate(content_stripped)
        if c_ln == anchor_line
        or (len(anchor_line) >= MIN_ANCHOR_SUBSTR_LEN and anchor_line in c_ln)
    ]

    search_joined = "\n".join(search_stripped)
    if candidate_starts:
        best_ratio, best_slice = _find_slice_from_starts(
            content_stripped, search_joined, candidate_starts, min_win, max_win
        )
    else:
        best_ratio, best_slice = _find_slice_full_scan(
            content_stripped, search_joined, target_len, min_win
        )

    start_1b = best_slice[0] + 1
    end_1b = best_slice[1]
    if best_ratio < MIN_SIMILARITY_RATIO:
        return (
            1,
            f"Exact SEARCH block was not found in '{file_path}' (no similar block above {int(MIN_SIMILARITY_RATIO * 100)}%).",
        )

    diff_iter = difflib.unified_diff(
        search_lines,
        content_lines[best_slice[0] : best_slice[1]],
        fromfile="EXPECTED BY PATCH (SEARCH)",
        tofile=f"ACTUAL IN FILE ({file_path}:{start_1b}..{end_1b})",
        lineterm="",
    )
    diff_text = "\n".join(f"     {dl}" for dl in diff_iter)
    pct = round(best_ratio * 100, 1)
    return (
        start_1b,
        f"Exact SEARCH block was not found in '{file_path}'. "
        f"Closest match at lines {start_1b}..{end_1b} (similarity: {pct}%):\n{diff_text}",
    )


def _parse_commit_header(patch_text: str, first_idx: int) -> tuple[str, list[RuleViolation]]:
    """Extract and validate the mandatory leading COMMIT block."""
    first_chunk = patch_text[first_idx:]
    commit_match = COMMIT_PATTERN.match(first_chunk)
    if commit_match is None:
        snippet = first_chunk.splitlines()[0] if first_chunk else ""
        return "", [
            RuleViolation(
                file_path="<PATCH:COMMIT>",
                line_number=1,
                rule_id="PATCH-COMMIT-MISSING",
                law_reference="Section III.2 (Mandatory First COMMIT Block)",
                code_snippet=snippet,
                message=f"The very first block in a patch must be {OPEN_MARK} COMMIT ... {CLOSE_MARK} COMMIT.",
            )
        ]
    commit_msg = commit_match.group(1).strip()
    return commit_msg, validate_commit_message(commit_msg)


def _parse_deletes_and_creates(
    patch_text: str,
) -> tuple[list[DeleteOp], list[CreateOp], list[OrderedPatchOp], list[RuleViolation]]:
    """Parse all DELETE and CREATE operations in patch text."""
    deletes: list[DeleteOp] = []
    creates: list[CreateOp] = []
    ordered: list[OrderedPatchOp] = []
    violations: list[RuleViolation] = []

    for match in DELETE_PATTERN.finditer(patch_text):
        del_op = DeleteOp(rel_path=match.group(1).strip())
        deletes.append(del_op)
        ordered.append(
            OrderedPatchOp(
                position=match.start(),
                op_type="DELETE",
                rel_path=del_op.rel_path,
                create_op=None,
                delete_op=del_op,
                replace_op=None,
            )
        )

    for match in CREATE_PATTERN.finditer(patch_text):
        f_name = match.group(1).strip()
        end_tag = match.group(3).strip()
        create_op = CreateOp(
            rel_path=f_name, content=match.group(2), closing_tag=end_tag
        )
        creates.append(create_op)
        ordered.append(
            OrderedPatchOp(
                position=match.start(),
                op_type="CREATE",
                rel_path=f_name,
                create_op=create_op,
                delete_op=None,
                replace_op=None,
            )
        )
        if end_tag != "CREATE":
            violations.append(
                RuleViolation(
                    file_path=f_name,
                    line_number=1,
                    rule_id="PATCH-BROKEN-TAGS",
                    law_reference="Section III.2 (CREATE Block Closing Tag)",
                    code_snippet=f"{CLOSE_MARK} {end_tag}",
                    message=f"CREATE block for '{f_name}' closed with '{CLOSE_MARK} {end_tag}' instead of '{CLOSE_MARK} CREATE'.",
                )
            )
    return deletes, creates, ordered, violations


def _parse_replaces(
    patch_text: str,
) -> tuple[list[ReplaceOp], list[OrderedPatchOp], list[RuleViolation]]:
    """Parse all SEARCH/REPLACE operations and validate omissions."""
    replaces: list[ReplaceOp] = []
    ordered: list[OrderedPatchOp] = []
    violations: list[RuleViolation] = []

    for match in REPLACE_PATTERN.finditer(patch_text):
        f_name = match.group(1).strip()
        search_b = match.group(2)
        replace_b = match.group(3)
        rep_op = ReplaceOp(
            rel_path=f_name, search_block=search_b, replace_block=replace_b
        )
        replaces.append(rep_op)
        ordered.append(
            OrderedPatchOp(
                position=match.start(),
                op_type="REPLACE",
                rel_path=f_name,
                create_op=None,
                delete_op=None,
                replace_op=rep_op,
            )
        )
        violations.extend(
            validate_text_block_for_omissions(f_name, "REPLACE", replace_b)
        )
        if not search_b.strip():
            violations.append(
                RuleViolation(
                    file_path=f_name,
                    line_number=1,
                    rule_id="PATCH-SEARCH-EMPTY",
                    law_reference="Section III.3 (Non-Empty SEARCH Block)",
                    code_snippet="<empty SEARCH>",
                    message=f"SEARCH block in '{f_name}' must not be empty.",
                )
            )
    return replaces, ordered, violations


def _validate_malformed_headers(
    patch_text: str,
    creates: list[CreateOp],
    deletes: list[DeleteOp],
    replaces: list[ReplaceOp],
) -> list[RuleViolation]:
    """Detect unclosed or broken devtool block markers by comparing header counts."""
    violations: list[RuleViolation] = []
    checks: tuple[tuple[list[str], list[str], str, str], ...] = (
        (
            [h.strip() for h in HEADER_SEARCH_PATTERN.findall(patch_text)],
            [op.rel_path for op in replaces],
            "SEARCH",
            f"Check '{SEP_MARK}' and '{CLOSE_MARK} REPLACE' markers.",
        ),
        (
            [h.strip() for h in HEADER_CREATE_PATTERN.findall(patch_text)],
            [op.rel_path for op in creates],
            "CREATE",
            f"Check closing '{CLOSE_MARK} CREATE' marker.",
        ),
        (
            [h.strip() for h in HEADER_DELETE_PATTERN.findall(patch_text)],
            [op.rel_path for op in deletes],
            "DELETE",
            f"Check closing '{CLOSE_MARK} DELETE' marker.",
        ),
    )
    for headers, parsed_paths, kind, hint in checks:
        for h_path in set(headers):
            if headers.count(h_path) > parsed_paths.count(h_path):
                violations.append(
                    RuleViolation(
                        file_path=h_path,
                        line_number=1,
                        rule_id="PATCH-BROKEN-TAGS",
                        law_reference=f"Section III.2 (Malformed {kind} Block)",
                        code_snippet=f"{OPEN_MARK} {kind}: {h_path}",
                        message=f"Malformed {kind} block for '{h_path}'. {hint}",
                    )
                )
    return violations


def parse_patch_text(patch_text: str) -> ParsedPatch:
    """Parse raw devtool patch text and collect all structural violations."""
    first_idx = patch_text.find(OPEN_MARK)
    if first_idx == -1:
        no_block = RuleViolation(
            file_path="<PATCH>",
            line_number=1,
            rule_id="PATCH-NO-BLOCKS",
            law_reference="Section III.2 (Monolithic Block Structure)",
            code_snippet="<missing devtool markers>",
            message=f"No devtool instruction blocks ({OPEN_MARK}) found in patch file.",
        )
        return ParsedPatch(
            commit_message="",
            creates=(),
            deletes=(),
            replaces=(),
            ordered_ops=(),
            structural_violations=(no_block,),
        )

    commit_msg, commit_errs = _parse_commit_header(patch_text, first_idx)
    deletes, creates, dc_ordered, dc_errs = _parse_deletes_and_creates(patch_text)
    replaces, rep_ordered, rep_errs = _parse_replaces(patch_text)

    violations = commit_errs + dc_errs + rep_errs
    violations.extend(_validate_malformed_headers(patch_text, creates, deletes, replaces))
    if not creates and not deletes and not replaces:
        violations.append(
            RuleViolation(
                file_path="<PATCH>",
                line_number=1,
                rule_id="PATCH-NO-OPERATIONS",
                law_reference="Section III.2 (Patch Operations)",
                code_snippet="<empty operations>",
                message="Patch contains no valid CREATE, DELETE, or SEARCH/REPLACE operations.",
            )
        )

    sorted_ops = tuple(sorted(dc_ordered + rep_ordered, key=lambda item: item.position))
    return ParsedPatch(
        commit_message=commit_msg,
        creates=tuple(creates),
        deletes=tuple(deletes),
        replaces=tuple(replaces),
        ordered_ops=sorted_ops,
        structural_violations=tuple(violations),
    )


def _ensure_clean_git_tree(root: Path) -> None:
    """Prompt user to commit dirty local files before applying an AI patch."""
    status_res = run_git(
        args=["status", "--porcelain"], cwd=root, require_success=True
    )
    if not status_res.stdout.strip():
        return

    print("\n⚠️  Uncommitted changes detected in repository:\n")
    print(run_git(args=["status", "-s"], cwd=root, require_success=True).stdout)
    user_msg = input(
        "📝 Enter commit message for your local changes (or press Enter to abort): "
    ).strip()
    if not user_msg:
        raise ConfigurationError(
            "Apply aborted. Commit or stash your local changes before running devtool apply."
        )
    run_git(args=["add", "-A"], cwd=root, require_success=True)
    run_git(args=["commit", "-m", user_msg], cwd=root, require_success=True)
    print(f'📦 Local changes committed: "{user_msg}"\n')


def _stage_single_replace(
    rep_op: ReplaceOp,
    root: Path,
    staged_files: dict[str, str],
    deleted_paths: set[str],
) -> tuple[bool, str, list[RuleViolation]]:
    """Stage one SEARCH/REPLACE operation in memory with idempotency and diff checks."""
    rel_p = rep_op.rel_path
    if rel_p not in staged_files:
        target = resolve_path(rel_p, root)
        if not target.exists() or rel_p in deleted_paths:
            return (
                False,
                "file does not exist",
                [
                    RuleViolation(
                        file_path=rel_p,
                        line_number=1,
                        rule_id="PATCH-TARGET-MISSING",
                        law_reference="Section III.3 (No Blind Patches)",
                        code_snippet=f"SEARCH: {rel_p}",
                        message=f"Target file '{rel_p}' does not exist for SEARCH/REPLACE.",
                    )
                ],
            )
        staged_files[rel_p] = target.read_text(encoding="utf-8").replace("\r\n", "\n")

    current_text = staged_files[rel_p]
    s_strip = rep_op.search_block.strip()
    r_strip = rep_op.replace_block.strip()
    first_line = s_strip.splitlines()[0] if s_strip else "<empty search>"

    if s_strip and s_strip in r_strip and rep_op.replace_block in current_text:
        return (
            False,
            "REPLACE block already present in file",
            [
                RuleViolation(
                    file_path=rel_p,
                    line_number=1,
                    rule_id="PATCH-ALREADY-APPLIED",
                    law_reference="Section III.3 (Patch Idempotency)",
                    code_snippet=first_line,
                    message=f"REPLACE block for '{rel_p}' is already present in the file.",
                )
            ],
        )

    occurrences = current_text.count(rep_op.search_block)
    if occurrences == 0:
        approx_line, diff_msg = _build_search_mismatch_diff(
            rel_p, current_text, rep_op.search_block
        )
        return (
            False,
            f"exact SEARCH block not found (closest near line {approx_line})",
            [
                RuleViolation(
                    file_path=rel_p,
                    line_number=approx_line,
                    rule_id="PATCH-SEARCH-NOT-FOUND",
                    law_reference="Section III.3 (Exact SEARCH Match Requirement)",
                    code_snippet=first_line,
                    message=diff_msg,
                )
            ],
        )

    if occurrences > 1:
        return (
            False,
            f"ambiguous SEARCH block ({occurrences} matches)",
            [
                RuleViolation(
                    file_path=rel_p,
                    line_number=1,
                    rule_id="PATCH-SEARCH-AMBIGUOUS",
                    law_reference="Section III.3 (Absolute Uniqueness of SEARCH)",
                    code_snippet=first_line,
                    message=f"SEARCH block matches {occurrences} locations in '{rel_p}'.",
                )
            ],
        )

    is_eof = current_text.rstrip().endswith(rep_op.search_block.rstrip())
    is_bof = current_text.lstrip().startswith(rep_op.search_block.lstrip())
    if s_strip in r_strip and not is_eof and not is_bof:
        return (
            False,
            "non-idempotent SEARCH in REPLACE (middle of file)",
            [
                RuleViolation(
                    file_path=rel_p,
                    line_number=1,
                    rule_id="PATCH-NON-IDEMPOTENT-SEARCH",
                    law_reference="Section III.3 (Patch Idempotency)",
                    code_snippet=first_line,
                    message=(
                        f"SEARCH block in '{rel_p}' is a verbatim substring of REPLACE in the middle of the file. "
                        "Capture context on BOTH sides of the insertion or mutate the anchor line."
                    ),
                )
            ],
        )

    updated = current_text.replace(rep_op.search_block, rep_op.replace_block, 1)
    if updated and not updated.endswith("\n"):
        updated += "\n"
    staged_files[rel_p] = updated
    note = "100% exact match (EOF append)" if is_eof else ("100% exact match (BOF prepend)" if is_bof else "100% exact match")
    return True, note, []


def _stage_all_operations(
    parsed: ParsedPatch,
    root: Path,
) -> tuple[
    dict[str, str],
    set[str],
    list[tuple[str, str, bool, str]],
    list[RuleViolation],
]:
    """Execute all parsed operations in memory without modifying disk."""
    staged_files: dict[str, str] = {}
    deleted_paths: set[str] = set()
    preliminary_statuses: list[tuple[str, str, bool, str]] = []
    stage_violations: list[RuleViolation] = list(parsed.structural_violations)

    for item in parsed.ordered_ops:
        rel_p = item.rel_path
        if item.op_type == "DELETE" and item.delete_op is not None:
            if not resolve_path(rel_p, root).exists():
                stage_violations.append(
                    RuleViolation(
                        file_path=rel_p,
                        line_number=1,
                        rule_id="PATCH-TARGET-MISSING",
                        law_reference="Section III.3 (No Blind Patches)",
                        code_snippet=f"DELETE: {rel_p}",
                        message=f"Cannot delete '{rel_p}': file does not exist on disk.",
                    )
                )
                preliminary_statuses.append(("DELETE", rel_p, False, "file does not exist"))
            else:
                deleted_paths.add(rel_p)
                staged_files.pop(rel_p, None)
                preliminary_statuses.append(("DELETE", rel_p, True, "target found"))
        elif item.op_type == "CREATE" and item.create_op is not None:
            content = item.create_op.content
            if content and not content.endswith("\n"):
                content += "\n"
            staged_files[rel_p] = content
            deleted_paths.discard(rel_p)
            if item.create_op.closing_tag != "CREATE":
                preliminary_statuses.append(
                    ("CREATE", rel_p, False, f"invalid closing tag '{CLOSE_MARK} {item.create_op.closing_tag}'")
                )
            else:
                preliminary_statuses.append(("CREATE", rel_p, True, "staged in memory"))
        elif item.op_type == "REPLACE" and item.replace_op is not None:
            ok, detail, errs = _stage_single_replace(
                item.replace_op, root, staged_files, deleted_paths
            )
            preliminary_statuses.append(("REPLACE", rel_p, ok, detail))
            stage_violations.extend(errs)

    return staged_files, deleted_paths, preliminary_statuses, stage_violations


def _number_operations(
    preliminary_statuses: list[tuple[str, str, bool, str]],
    ordered_ops: tuple[OrderedPatchOp, ...],
) -> list[tuple[str, str, bool, str, OrderedPatchOp]]:
    """Assign sequential block numbers (#1, #2...) when a file has multiple operations."""
    totals: dict[tuple[str, str], int] = {}
    for op_type, rel_p, _, _ in preliminary_statuses:
        key = (op_type, rel_p)
        totals[key] = totals[key] + 1 if key in totals else 1

    seen: dict[tuple[str, str], int] = {}
    numbered: list[tuple[str, str, bool, str, OrderedPatchOp]] = []
    for idx_op, (op_type, rel_p, ok, detail) in enumerate(preliminary_statuses):
        key = (op_type, rel_p)
        cur_idx = seen[key] + 1 if key in seen else 1
        seen[key] = cur_idx
        label = f"{op_type} #{cur_idx}" if totals[key] > 1 else op_type
        numbered.append((label, rel_p, ok, detail, ordered_ops[idx_op]))
    return numbered


def _compute_block_line_ranges(
    numbered_ops: list[tuple[str, str, bool, str, OrderedPatchOp]],
    staged_files: dict[str, str],
) -> dict[tuple[str, str], tuple[int, int]]:
    """Compute final line intervals occupied by each staged CREATE/REPLACE block."""
    ranges: dict[tuple[str, str], tuple[int, int]] = {}
    for label, rel_p, ok, _, ord_op in numbered_ops:
        if not ok or rel_p not in staged_files:
            continue
        final_text = staged_files[rel_p]
        total_lines = len(final_text.splitlines())
        if ord_op.op_type == "CREATE":
            ranges[(label, rel_p)] = (1, max(1, total_lines))
        elif ord_op.op_type == "REPLACE" and ord_op.replace_op is not None:
            rep_b = ord_op.replace_op.replace_block
            pos = final_text.find(rep_b)
            if pos != -1:
                start_ln = final_text[:pos].count("\n") + 1
                ranges[(label, rel_p)] = (start_ln, start_ln + rep_b.count("\n"))
    return ranges


def _classify_single_violation(
    fv: RuleViolation,
    block_line_ranges: dict[tuple[str, str], tuple[int, int]],
    in_block_counts: dict[tuple[str, str], int],
) -> tuple[RuleViolation | None, RuleViolation | None]:
    """Classify a violation as blocking (inside block / fatal cross-file) or legacy warning."""
    for (lbl, r_path), (s_ln, e_ln) in block_line_ranges.items():
        if r_path == fv.file_path and s_ln <= fv.line_number <= e_ln:
            in_block_counts[(lbl, r_path)] = (
                in_block_counts[(lbl, r_path)] + 1
                if (lbl, r_path) in in_block_counts
                else 1
            )
            return (
                RuleViolation(
                    file_path=fv.file_path,
                    line_number=fv.line_number,
                    rule_id=fv.rule_id,
                    law_reference=fv.law_reference,
                    code_snippet=fv.code_snippet,
                    message=f"[INSIDE {lbl}] {fv.message}",
                ),
                None,
            )

    is_fatal_pyright_ref = fv.rule_id == "PYRIGHT-TYPE-ERROR" and (
        "reportUndefinedVariable" in fv.law_reference
        or "reportCallIssue" in fv.law_reference
        or "reportArgumentType" in fv.law_reference
    )
    if (fv.rule_id in FILE_WIDE_FATAL_RULES and fv.rule_id != "PYRIGHT-TYPE-ERROR") or is_fatal_pyright_ref:
        return (
            RuleViolation(
                file_path=fv.file_path,
                line_number=fv.line_number,
                rule_id=fv.rule_id,
                law_reference=fv.law_reference,
                code_snippet=fv.code_snippet,
                message=f"[BROKEN REFERENCE IN FILE OUTSIDE PATCH BLOCKS] {fv.message}",
            ),
            None,
        )
    return None, fv


def _evaluate_staged_overlay(
    ws: WorkspacePaths,
    staged_files: dict[str, str],
    deleted_paths: set[str],
    block_line_ranges: dict[tuple[str, str], tuple[int, int]],
) -> tuple[list[RuleViolation], list[RuleViolation], dict[tuple[str, str], int]]:
    """Run batch Ruff, Pyright, AST invariants, and cross-file contract checks on one overlay."""
    blocking: list[RuleViolation] = []
    warnings: list[RuleViolation] = []
    in_block_counts: dict[tuple[str, str], int] = {}

    py_target_paths = sorted(
        p for p, text in staged_files.items() if is_python_source(p, text)
    )
    ignore_rules = (
        load_dumpignore_rules(ws.dumpignore_file)
        if ws.dumpignore_file.exists()
        else ()
    )

    profile = load_validation_profile(ws.config_file)
    overlay_violations, cross_violations, syntax_errors = run_fast_overlay_checks(
        root=ws.root,
        staged_files=staged_files,
        deleted_paths=deleted_paths,
        target_paths=py_target_paths,
        contents_by_path=staged_files,
        contract_targets=frozenset(py_target_paths),
        ignore_rules=ignore_rules,
        profile=profile,
    )

    raw_violations: list[RuleViolation] = list(overlay_violations)
    for rel_p, final_content in staged_files.items():
        raw_violations.extend(
            filter_violations_by_profile(
                validate_file_ast_invariants(
                    rel_p, final_content, rel_p in syntax_errors
                ),
                profile,
            )
        )

    for fv in raw_violations:
        blk, warn = _classify_single_violation(fv, block_line_ranges, in_block_counts)
        if blk is not None:
            blocking.append(blk)
        if warn is not None:
            warnings.append(warn)

    blocking.extend(cross_violations)
    return blocking, warnings, in_block_counts


def _build_final_statuses(
    numbered_ops: list[tuple[str, str, bool, str, OrderedPatchOp]],
    block_line_ranges: dict[tuple[str, str], tuple[int, int]],
    in_block_counts: dict[tuple[str, str], int],
    all_violations: list[RuleViolation],
) -> list[OperationStatus]:
    """Build ordered operation statuses plus file-wide broken symbol rows."""
    statuses: list[OperationStatus] = []
    for label, rel_p, ok, detail, _ in numbered_ops:
        rng = (
            block_line_ranges[(label, rel_p)]
            if (label, rel_p) in block_line_ranges
            else None
        )
        range_str = f"lines {rng[0]}..{rng[1]}, " if rng is not None else ""
        b_count = (
            in_block_counts[(label, rel_p)]
            if (label, rel_p) in in_block_counts
            else 0
        )
        if not ok:
            statuses.append(OperationStatus(label, rel_p, False, detail))
        elif b_count > 0:
            statuses.append(
                OperationStatus(
                    label,
                    rel_p,
                    False,
                    f"{range_str}{detail}, {b_count} blocking violation(s) in block",
                )
            )
        else:
            statuses.append(
                OperationStatus(
                    label, rel_p, True, f"{range_str}{detail}, 0 violations in block"
                )
            )

    fatal_outside: dict[str, list[int]] = {}
    for av in all_violations:
        if av.message.startswith("[BROKEN REFERENCE") or av.message.startswith("[BROKEN IMPORT") or av.message.startswith("[BROKEN CALL SITE"):
            if av.file_path not in fatal_outside:
                fatal_outside[av.file_path] = []
            fatal_outside[av.file_path].append(av.line_number)

    for rel_p, broken_lines in sorted(fatal_outside.items()):
        uniq_b = sorted(set(broken_lines))
        preview = ", ".join(str(x) for x in uniq_b[:MAX_PREVIEW_LINES])
        statuses.append(
            OperationStatus(
                "FILE-WIDE",
                rel_p,
                False,
                f"{len(broken_lines)} broken cross-file/syntax error(s) on lines [{preview}]",
            )
        )
    return statuses


def _print_apply_summary(
    final_statuses: list[OperationStatus],
    legacy_warnings: list[RuleViolation],
) -> None:
    """Print ordered patch staging summary and non-blocking legacy warnings."""
    print("\n🔍 Patch validation & staging summary (in patch order):")
    print("─" * HEAVY_SEP_WIDTH)
    for st in final_statuses:
        icon = "✅" if st.passed else "❌"
        print(f"  {icon} {st.op_type:<11} {st.rel_path} ({st.detail})")
    print("─" * HEAVY_SEP_WIDTH)

    if legacy_warnings:
        print(
            f"\n⚠️  Non-blocking legacy warnings outside patch blocks ({len(legacy_warnings)} total):"
        )
        for lw in legacy_warnings[:MAX_LEGACY_WARNINGS_DISPLAY]:
            print(
                f"   • {lw.file_path}:{lw.line_number} [{lw.rule_id}] {lw.message} -> `{lw.code_snippet}`"
            )
        if len(legacy_warnings) > MAX_LEGACY_WARNINGS_DISPLAY:
            rem = len(legacy_warnings) - MAX_LEGACY_WARNINGS_DISPLAY
            print(f"   ... and {rem} more legacy warning(s) (run `devtool check` for full list).")
        print()


def _write_and_commit_patch(
    ws: WorkspacePaths,
    patch_path: str | None,
    staged_files: dict[str, str],
    deleted_paths: set[str],
    commit_msg: str,
    has_git: bool,
    force_push: bool,
) -> None:
    """Atomically flush validated in-memory changes to disk and commit to Git."""
    for rel_p in sorted(deleted_paths):
        target = resolve_path(rel_p, ws.root)
        if target.exists():
            target.unlink()
            print(f"🗑️  Deleted: {rel_p}")

    for rel_p in sorted(staged_files.keys()):
        dest = resolve_path(rel_p, ws.root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(staged_files[rel_p], encoding="utf-8")
        print(f"✅ Applied: {rel_p}")

    if patch_path is None and ws.default_patch.exists():
        ws.default_patch.write_text(PATCH_PLACEHOLDER_TEXT, encoding="utf-8")
    if ws.validation_report.exists():
        ws.validation_report.unlink()

    if not has_git:
        print("✅ All files validated and written to disk (Git not enabled).")
        return

    run_git(args=["add", "-A"], cwd=ws.root, require_success=True)
    staged_diff = run_git(
        args=["diff", "--cached", "--name-only"], cwd=ws.root, require_success=True
    ).stdout.strip()
    if not staged_diff:
        print("\nℹ️  No effective file changes to commit.")
        return

    run_git(args=["commit", "-m", commit_msg], cwd=ws.root, require_success=True)
    print(f'📦 Committed: "{commit_msg}"')

    if force_push:
        branch = get_current_branch(ws.root)
        print(f"🚀 Pushing changes to remote (branch {branch})...")
        run_git(args=["push", "-u", "origin", branch], cwd=ws.root, require_success=True)
        print("✅ Changes pushed to remote.")


def apply_patch(patch_path: str | None, force_push: bool) -> None:
    """Validate and atomically apply a devtool patch in all-or-nothing mode."""
    ws = get_workspace_paths()
    has_git = is_git_repo(ws.root)
    if has_git:
        _ensure_clean_git_tree(ws.root)

    target_file = Path(patch_path) if patch_path is not None else ws.default_patch
    if not target_file.exists():
        raise ConfigurationError(f"Patch file not found: {target_file}")

    parsed = parse_patch_text(
        target_file.read_text(encoding="utf-8").replace("\r\n", "\n")
    )
    staged_files, deleted_paths, prelim, all_violations = _stage_all_operations(
        parsed, ws.root
    )
    numbered_ops = _number_operations(prelim, parsed.ordered_ops)
    block_ranges = _compute_block_line_ranges(numbered_ops, staged_files)

    blocking_errs, legacy_warnings, in_block_counts = _evaluate_staged_overlay(
        ws, staged_files, deleted_paths, block_ranges
    )
    all_violations.extend(blocking_errs)
    final_statuses = _build_final_statuses(
        numbered_ops, block_ranges, in_block_counts, all_violations
    )

    if all_violations:
        report_text = format_violation_report(all_violations, final_statuses)
        ws.ai_dir.mkdir(parents=True, exist_ok=True)
        ws.validation_report.write_text(report_text + "\n", encoding="utf-8")
        raise PatchRejectedError(
            f"{report_text}\n\n📄 Full rejection report saved to: {ws.validation_report}"
        )

    _print_apply_summary(final_statuses, legacy_warnings)
    _write_and_commit_patch(
        ws, patch_path, staged_files, deleted_paths, parsed.commit_message, has_git, force_push
    )


def _collect_target_py_files(targets: list[str], root: Path) -> list[Path]:
    """Collect Python files from explicit file/directory targets."""
    search_targets = targets if targets else ["."]
    collected: list[Path] = []
    for t_str in search_targets:
        resolved = resolve_path(t_str, root)
        if not resolved.exists():
            raise ConfigurationError(f"Path does not exist: {t_str}")
        if resolved.is_file():
            collected.append(resolved)
        elif resolved.is_dir():
            for dirpath, dirnames, filenames in os.walk(resolved):
                dirnames[:] = [
                    d
                    for d in dirnames
                    if d not in IGNORED_REPO_DIRS and not d.startswith(".")
                ]
                for fname in filenames:
                    if fname.endswith((".py", ".pyi")):
                        collected.append(Path(dirpath) / fname)
    return sorted(set(collected))


def validate_existing_files(targets: list[str]) -> None:
    """Run batch Ruff, AST invariants, cross-file contract check, and Pyright on existing files."""
    ws = get_workspace_paths()
    files_to_check = _collect_target_py_files(targets, ws.root)

    checked_map: dict[str, str] = {}
    for fp in files_to_check:
        rel_str = str(fp.relative_to(ws.root)).replace("\\", "/")
        checked_map[rel_str] = fp.read_text(encoding="utf-8", errors="replace")

    ignore_rules = (
        load_dumpignore_rules(ws.dumpignore_file)
        if ws.dumpignore_file.exists()
        else ()
    )
    target_paths = sorted(checked_map.keys())
    profile = load_validation_profile(ws.config_file)
    all_violations, cross_violations, syntax_errors = run_fast_overlay_checks(
        root=ws.root,
        staged_files={},
        deleted_paths=set(),
        target_paths=target_paths,
        contents_by_path=checked_map,
        contract_targets=frozenset(target_paths),
        ignore_rules=ignore_rules,
        profile=profile,
    )
    all_violations.extend(cross_violations)

    for rel_str, content in checked_map.items():
        all_violations.extend(
            filter_violations_by_profile(
                validate_file_ast_invariants(
                    rel_str, content, rel_str in syntax_errors
                ),
                profile,
            )
        )

    if all_violations:
        report_text = format_violation_report(all_violations, [])
        ws.ai_dir.mkdir(parents=True, exist_ok=True)
        ws.validation_report.write_text(report_text + "\n", encoding="utf-8")
        raise PatchRejectedError(
            f"{report_text}\n\n📄 Full report saved to: {ws.validation_report}"
        )

    print(
        f"✅ Architectural validation passed: {len(files_to_check)} file(s) verified with 0 violations (Ruff + AST + Cross-File + Pyright)."
    )


def git_rollback() -> None:
    """Roll back the most recent Git commit interactively."""
    root = get_project_root()
    if not is_git_repo(root):
        raise ConfigurationError("Current project is not a Git repository.")

    branch = get_current_branch(root)
    last_commit = run_git(
        args=["log", "-1", "--pretty=%B"], cwd=root, require_success=True
    ).stdout.strip()
    confirm = input(f'⚠️  Roll back last commit "{last_commit}"? (y/N): ').strip().lower()
    if confirm != "y":
        print("Rollback cancelled.")
        return

    remotes = run_git(args=["remote"], cwd=root, require_success=False).stdout.split()
    is_pushed = False
    if "origin" in remotes:
        chk = run_git(
            args=["merge-base", "--is-ancestor", "HEAD", f"origin/{branch}"],
            cwd=root,
            require_success=False,
        )
        is_pushed = chk.returncode == 0

    run_git(args=["reset", "--hard", "HEAD~1"], cwd=root, require_success=True)
    run_git(args=["clean", "-fd"], cwd=root, require_success=True)
    print(f'✨ Commit "{last_commit}" removed.')

    if is_pushed:
        rem_confirm = (
            input(f"Roll back branch '{branch}' on remote via force-push? (y/N): ")
            .strip()
            .lower()
        )
        if rem_confirm == "y":
            run_git(
                args=["push", "--force-with-lease", "origin", branch],
                cwd=root,
                require_success=True,
            )
            print(f"🚀 Remote branch '{branch}' rolled back.")


def manage_branches(branch_name: str | None) -> None:
    """List branches, switch to an existing branch, or create a new branch."""
    root = get_project_root()
    if not is_git_repo(root):
        raise ConfigurationError("Current project is not a Git repository.")

    if branch_name is None:
        current = get_current_branch(root)
        branches = run_git(args=["branch", "--list"], cwd=root, require_success=True).stdout
        print(f"🌿 Current branch: {current}\n{branches}")
        return

    res = run_git(
        args=["branch", "--list"], cwd=root, require_success=True
    ).stdout.splitlines()
    existing_branches = [b.strip().lstrip("* ") for b in res]

    if branch_name in existing_branches:
        run_git(args=["switch", branch_name], cwd=root, require_success=True)
        print(f"🔀 Switched to branch: {branch_name}")
    else:
        run_git(args=["switch", "-c", branch_name], cwd=root, require_success=True)
        print(f"🌱 Created and switched to new branch: {branch_name}")


def run_black(target: str) -> None:
    """Format target path with Black and commit if inside a clean Git repository."""
    root = get_project_root()
    has_git = is_git_repo(root)

    if has_git:
        status_res = run_git(
            args=["status", "--porcelain"], cwd=root, require_success=True
        )
        if status_res.stdout.strip():
            raise ConfigurationError(
                "Uncommitted changes detected. Commit them before running Black formatter."
            )

    print(f"🎨 Running Black formatter on: {target}")
    run_process(
        cmd=["black", target],
        cwd=root,
        require_success=True,
        timeout_sec=SUBPROCESS_TIMEOUT_SEC,
    )

    if has_git:
        if not run_git(args=["status", "--porcelain"], cwd=root, require_success=True).stdout.strip():
            print("ℹ️  No changes (code is already formatted).")
            return
        msg = "Format code with Black"
        run_git(args=["add", "-A"], cwd=root, require_success=True)
        run_git(args=["commit", "-m", msg], cwd=root, require_success=True)
        print(f'📦 Committed: "{msg}"')


def _ensure_gitignore_ai(root: Path) -> None:
    """Create or update .gitignore to exclude .ai workspace directory."""
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(DEFAULT_GITIGNORE_TEMPLATE, encoding="utf-8")
        return
    content = gitignore.read_text(encoding="utf-8")
    if f"{AI_DIR_NAME}/" not in content and AI_DIR_NAME not in content:
        with open(gitignore, "a", encoding="utf-8") as handle:
            handle.write(f"\n# AI DevTool workdir\n{AI_DIR_NAME}/\n")


def init_project(init_git: bool, remote_url: str | None) -> None:
    """Initialize .ai workspace directory, dumpignore, and optional Git setup."""
    ws = get_workspace_paths()
    ws.ai_dir.mkdir(exist_ok=True)
    print(f"🚀 Initializing AI DevTool in: {ws.root}")

    has_git = is_git_repo(ws.root)
    if (init_git or (remote_url is not None)) and not has_git:
        init_res = run_git(args=["init", "-b", "main"], cwd=ws.root, require_success=False)
        if init_res.returncode != 0:
            run_git(args=["init"], cwd=ws.root, require_success=True)
            run_git(args=["branch", "-M", "main"], cwd=ws.root, require_success=True)
        has_git = True

    if has_git:
        _ensure_gitignore_ai(ws.root)

    if remote_url is not None and has_git:
        remotes = run_git(args=["remote"], cwd=ws.root, require_success=False).stdout.split()
        cmd = ["remote", "set-url", "origin", remote_url] if "origin" in remotes else ["remote", "add", "origin", remote_url]
        run_git(args=cmd, cwd=ws.root, require_success=True)

    existing_cfg = load_config(ws.config_file)
    final_remote = remote_url if remote_url is not None else existing_cfg.remote_url
    save_config(ws.config_file, DevtoolConfig(use_git=has_git, remote_url=final_remote))

    if not ws.default_patch.exists():
        ws.default_patch.write_text(PATCH_PLACEHOLDER_TEXT, encoding="utf-8")
    if not ws.dumpignore_file.exists():
        ws.dumpignore_file.write_text(DEFAULT_DUMPIGNORE_TEMPLATE, encoding="utf-8")
    print("✨ Workspace initialized.")
