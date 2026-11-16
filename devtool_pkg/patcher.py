"""Transactional all-or-nothing patch parser, in-memory staging, and git manager."""

import difflib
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
    OPEN_MARK,
    PATCH_PLACEHOLDER_TEXT,
    REPLACE_PATTERN,
    SEP_MARK,
    SUBPROCESS_TIMEOUT_SEC,
)
from devtool_pkg.errors import ConfigurationError, PatchRejectedError
from devtool_pkg.models import (
    CreateOp,
    DeleteOp,
    DevtoolConfig,
    OperationStatus,
    OrderedPatchOp,
    ParsedPatch,
    ReplaceOp,
    RuleViolation,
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
    validate_commit_message,
    validate_file_content,
    validate_repo_cross_references,
)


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

    best_ratio = 0.0
    best_slice = (0, min(len(content_lines), target_len))

    anchor_line = search_stripped[0]
    candidate_starts: list[int] = [
        idx
        for idx, c_ln in enumerate(content_stripped)
        if c_ln == anchor_line or (len(anchor_line) >= 6 and anchor_line in c_ln)
    ]

    margin = max(3, target_len // 4)
    min_win = max(1, target_len - margin)
    max_win = min(len(content_lines), target_len + margin + 1)

    search_joined = "\n".join(search_stripped)

    if candidate_starts:
        for start_idx in candidate_starts:
            for win in range(min_win, max_win + 1):
                end_idx = min(len(content_lines), start_idx + win)
                chunk_joined = "\n".join(
                    ln for ln in content_stripped[start_idx:end_idx] if ln
                )
                ratio = difflib.SequenceMatcher(
                    None, search_joined, chunk_joined
                ).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_slice = (start_idx, end_idx)
    else:
        step = 1 if len(content_lines) <= 400 else 2
        for start_idx in range(0, max(1, len(content_lines) - min_win + 1), step):
            end_idx = min(len(content_lines), start_idx + target_len)
            chunk_joined = "\n".join(
                ln for ln in content_stripped[start_idx:end_idx] if ln
            )
            ratio = difflib.SequenceMatcher(
                None, search_joined, chunk_joined
            ).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_slice = (start_idx, end_idx)

    start_line_1based = best_slice[0] + 1
    end_line_1based = best_slice[1]
    if best_ratio < 0.25:
        return (
            1,
            f"Exact SEARCH block was not found in '{file_path}' (no similar block above 25% similarity).",
        )

    actual_slice_lines = content_lines[best_slice[0] : best_slice[1]]
    diff_iter = difflib.unified_diff(
        search_lines,
        actual_slice_lines,
        fromfile="EXPECTED BY PATCH (SEARCH)",
        tofile=f"ACTUAL IN FILE ({file_path}:{start_line_1based}..{end_line_1based})",
        lineterm="",
    )
    diff_text = "\n".join(f"     {dl}" for dl in diff_iter)
    pct = round(best_ratio * 100, 1)
    msg = (
        f"Exact SEARCH block was not found in '{file_path}'. "
        f"Closest match at lines {start_line_1based}..{end_line_1based} (similarity: {pct}%):\n"
        f"{diff_text}"
    )
    return start_line_1based, msg


def parse_patch_text(patch_text: str) -> ParsedPatch:
    """Parse raw devtool patch text and collect all structural violations."""
    violations: list[RuleViolation] = []
    first_block_idx = patch_text.find(OPEN_MARK)
    if first_block_idx == -1:
        violations.append(
            RuleViolation(
                file_path="<PATCH>",
                line_number=1,
                rule_id="PATCH-NO-BLOCKS",
                law_reference="Section III.2 (Monolithic Block Structure)",
                code_snippet="<missing devtool markers>",
                message=f"No devtool instruction blocks ({OPEN_MARK}) found in patch file.",
            )
        )
        return ParsedPatch(
            commit_message="",
            creates=(),
            deletes=(),
            replaces=(),
            ordered_ops=(),
            structural_violations=tuple(violations),
        )

    first_chunk = patch_text[first_block_idx:]
    commit_match = COMMIT_PATTERN.match(first_chunk)
    commit_msg = ""
    if commit_match is None:
        violations.append(
            RuleViolation(
                file_path="<PATCH:COMMIT>",
                line_number=1,
                rule_id="PATCH-COMMIT-MISSING",
                law_reference="Section III.2 (Mandatory First COMMIT Block)",
                code_snippet=first_chunk.splitlines()[0] if first_chunk else "",
                message=f"The very first block in a patch must be {OPEN_MARK} COMMIT ... {CLOSE_MARK} COMMIT.",
            )
        )
    else:
        commit_msg = commit_match.group(1).strip()
        violations.extend(validate_commit_message(commit_msg))

    raw_ordered: list[OrderedPatchOp] = []

    deletes: list[DeleteOp] = []
    for match in DELETE_PATTERN.finditer(patch_text):
        del_op = DeleteOp(rel_path=match.group(1).strip())
        deletes.append(del_op)
        raw_ordered.append(
            OrderedPatchOp(
                position=match.start(),
                op_type="DELETE",
                rel_path=del_op.rel_path,
                create_op=None,
                delete_op=del_op,
                replace_op=None,
            )
        )

    creates: list[CreateOp] = []
    for match in CREATE_PATTERN.finditer(patch_text):
        f_name = match.group(1).strip()
        content = match.group(2)
        end_tag = match.group(3).strip()
        create_op = CreateOp(rel_path=f_name, content=content, closing_tag=end_tag)
        creates.append(create_op)
        raw_ordered.append(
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
                    message=f"CREATE block for '{f_name}' was closed with '{CLOSE_MARK} {end_tag}' instead of '{CLOSE_MARK} CREATE'.",
                )
            )

    replaces: list[ReplaceOp] = []
    for match in REPLACE_PATTERN.finditer(patch_text):
        f_name = match.group(1).strip()
        search_b = match.group(2)
        replace_b = match.group(3)
        rep_op = ReplaceOp(
            rel_path=f_name,
            search_block=search_b,
            replace_block=replace_b,
        )
        replaces.append(rep_op)
        raw_ordered.append(
            OrderedPatchOp(
                position=match.start(),
                op_type="REPLACE",
                rel_path=f_name,
                create_op=None,
                delete_op=None,
                replace_op=rep_op,
            )
        )
        stripped_search = search_b.strip()
        if not stripped_search:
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

    all_search_headers = [
        h.strip() for h in HEADER_SEARCH_PATTERN.findall(patch_text)
    ]
    all_create_headers = [
        h.strip() for h in HEADER_CREATE_PATTERN.findall(patch_text)
    ]
    all_delete_headers = [
        h.strip() for h in HEADER_DELETE_PATTERN.findall(patch_text)
    ]

    parsed_replace_files = [op.rel_path for op in replaces]
    for header_path in set(all_search_headers):
        if all_search_headers.count(header_path) > parsed_replace_files.count(
            header_path
        ):
            violations.append(
                RuleViolation(
                    file_path=header_path,
                    line_number=1,
                    rule_id="PATCH-BROKEN-TAGS",
                    law_reference="Section III.2 (Malformed SEARCH/REPLACE Block)",
                    code_snippet=f"{OPEN_MARK} SEARCH: {header_path}",
                    message=f"Malformed SEARCH/REPLACE block for '{header_path}'. Check '{SEP_MARK}' and '{CLOSE_MARK} REPLACE' markers.",
                )
            )

    parsed_create_files = [op.rel_path for op in creates]
    for header_path in set(all_create_headers):
        if all_create_headers.count(header_path) > parsed_create_files.count(
            header_path
        ):
            violations.append(
                RuleViolation(
                    file_path=header_path,
                    line_number=1,
                    rule_id="PATCH-BROKEN-TAGS",
                    law_reference="Section III.2 (Malformed CREATE Block)",
                    code_snippet=f"{OPEN_MARK} CREATE: {header_path}",
                    message=f"Malformed CREATE block for '{header_path}'. Check closing '{CLOSE_MARK} CREATE' marker.",
                )
            )

    parsed_delete_files = [op.rel_path for op in deletes]
    for header_path in set(all_delete_headers):
        if all_delete_headers.count(header_path) > parsed_delete_files.count(
            header_path
        ):
            violations.append(
                RuleViolation(
                    file_path=header_path,
                    line_number=1,
                    rule_id="PATCH-BROKEN-TAGS",
                    law_reference="Section III.2 (Malformed DELETE Block)",
                    code_snippet=f"{OPEN_MARK} DELETE: {header_path}",
                    message=f"Malformed DELETE block for '{header_path}'. Check closing '{CLOSE_MARK} DELETE' marker.",
                )
            )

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

    sorted_ops = tuple(sorted(raw_ordered, key=lambda item: item.position))
    return ParsedPatch(
        commit_message=commit_msg,
        creates=tuple(creates),
        deletes=tuple(deletes),
        replaces=tuple(replaces),
        ordered_ops=sorted_ops,
        structural_violations=tuple(violations),
    )


def apply_patch(
    patch_path: str | None,
    force_push: bool,
) -> None:
    """Validate and atomically apply a devtool patch in all-or-nothing mode."""
    ws = get_workspace_paths()
    has_git = is_git_repo(ws.root)

    if has_git:
        status_res = run_git(
            args=["status", "--porcelain"],
            cwd=ws.root,
            require_success=True,
        )
        if status_res.stdout.strip():
            print("\n⚠️  Uncommitted changes detected in repository:\n")
            short_status = run_git(
                args=["status", "-s"],
                cwd=ws.root,
                require_success=True,
            ).stdout
            print(short_status)
            user_msg = input(
                "📝 Enter commit message for your local changes (or press Enter to abort): "
            ).strip()
            if not user_msg:
                raise ConfigurationError(
                    "Apply aborted. Commit or stash your local changes before running devtool apply."
                )
            run_git(args=["add", "-A"], cwd=ws.root, require_success=True)
            run_git(
                args=["commit", "-m", user_msg],
                cwd=ws.root,
                require_success=True,
            )
            print(f'📦 Local changes committed: "{user_msg}"\n')

    target_file = Path(patch_path) if patch_path is not None else ws.default_patch
    if not target_file.exists():
        raise ConfigurationError(f"Patch file not found: {target_file}")

    patch_text = target_file.read_text(encoding="utf-8").replace("\r\n", "\n")
    parsed = parse_patch_text(patch_text)

    all_violations: list[RuleViolation] = list(parsed.structural_violations)
    staged_files: dict[str, str] = {}
    deleted_paths: set[str] = set()
    preliminary_statuses: list[tuple[str, str, bool, str]] = []

    for item in parsed.ordered_ops:
        rel_p = item.rel_path
        if item.op_type == "DELETE" and item.delete_op is not None:
            target = resolve_path(rel_p, ws.root)
            if not target.exists():
                all_violations.append(
                    RuleViolation(
                        file_path=rel_p,
                        line_number=1,
                        rule_id="PATCH-TARGET-MISSING",
                        law_reference="Section III.3 (No Blind Patches)",
                        code_snippet=f"DELETE: {rel_p}",
                        message=f"Cannot delete '{rel_p}': file does not exist on disk.",
                    )
                )
                preliminary_statuses.append(
                    ("DELETE", rel_p, False, "file does not exist")
                )
            else:
                deleted_paths.add(rel_p)
                if rel_p in staged_files:
                    del staged_files[rel_p]
                preliminary_statuses.append(("DELETE", rel_p, True, "target found"))

        elif item.op_type == "CREATE" and item.create_op is not None:
            content = item.create_op.content
            if content and not content.endswith("\n"):
                content += "\n"
            staged_files[rel_p] = content
            if rel_p in deleted_paths:
                deleted_paths.remove(rel_p)
            if item.create_op.closing_tag != "CREATE":
                preliminary_statuses.append(
                    (
                        "CREATE",
                        rel_p,
                        False,
                        f"invalid closing tag '{CLOSE_MARK} {item.create_op.closing_tag}'",
                    )
                )
            else:
                preliminary_statuses.append(("CREATE", rel_p, True, "staged in memory"))

        elif item.op_type == "REPLACE" and item.replace_op is not None:
            rep_op = item.replace_op
            if rel_p not in staged_files:
                target = resolve_path(rel_p, ws.root)
                if not target.exists() or rel_p in deleted_paths:
                    all_violations.append(
                        RuleViolation(
                            file_path=rel_p,
                            line_number=1,
                            rule_id="PATCH-TARGET-MISSING",
                            law_reference="Section III.3 (No Blind Patches)",
                            code_snippet=f"SEARCH: {rel_p}",
                            message=f"Target file '{rel_p}' does not exist for SEARCH/REPLACE.",
                        )
                    )
                    preliminary_statuses.append(
                        ("REPLACE", rel_p, False, "file does not exist")
                    )
                    continue
                staged_files[rel_p] = target.read_text(encoding="utf-8").replace(
                    "\r\n", "\n"
                )

            current_text = staged_files[rel_p]
            s_strip = rep_op.search_block.strip()
            r_strip = rep_op.replace_block.strip()
            first_search_line = (
                s_strip.splitlines()[0]
                if s_strip
                else "<empty search>"
            )

            if s_strip and s_strip in r_strip and rep_op.replace_block in current_text:
                all_violations.append(
                    RuleViolation(
                        file_path=rel_p,
                        line_number=1,
                        rule_id="PATCH-ALREADY-APPLIED",
                        law_reference="Section III.3 (Patch Idempotency & No Duplicate Application)",
                        code_snippet=first_search_line,
                        message=(
                            f"REPLACE block for '{rel_p}' is already present in the file. "
                            "Application aborted to prevent duplicate changes."
                        ),
                    )
                )
                preliminary_statuses.append(
                    ("REPLACE", rel_p, False, "REPLACE block already present in file")
                )
                continue

            occurrences = current_text.count(rep_op.search_block)
            if occurrences == 0:
                approx_line, diff_msg = _build_search_mismatch_diff(
                    rel_p, current_text, rep_op.search_block
                )
                all_violations.append(
                    RuleViolation(
                        file_path=rel_p,
                        line_number=approx_line,
                        rule_id="PATCH-SEARCH-NOT-FOUND",
                        law_reference="Section III.3 (Exact SEARCH Match Requirement)",
                        code_snippet=first_search_line,
                        message=diff_msg,
                    )
                )
                preliminary_statuses.append(
                    (
                        "REPLACE",
                        rel_p,
                        False,
                        f"exact SEARCH block not found (closest near line {approx_line})",
                    )
                )
            elif occurrences > 1:
                all_violations.append(
                    RuleViolation(
                        file_path=rel_p,
                        line_number=1,
                        rule_id="PATCH-SEARCH-AMBIGUOUS",
                        law_reference="Section III.3 (Absolute Uniqueness of SEARCH)",
                        code_snippet=first_search_line,
                        message=(
                            f"SEARCH block matches {occurrences} locations in '{rel_p}'. "
                            "Provide more surrounding context so it matches exactly once."
                        ),
                    )
                )
                preliminary_statuses.append(
                    (
                        "REPLACE",
                        rel_p,
                        False,
                        f"ambiguous SEARCH block ({occurrences} matches)",
                    )
                )
            else:
                is_eof = current_text.rstrip().endswith(rep_op.search_block.rstrip())
                is_bof = current_text.lstrip().startswith(rep_op.search_block.lstrip())
                if s_strip in r_strip and not is_eof and not is_bof:
                    all_violations.append(
                        RuleViolation(
                            file_path=rel_p,
                            line_number=1,
                            rule_id="PATCH-NON-IDEMPOTENT-SEARCH",
                            law_reference="Section III.3 (Patch Idempotency & No Duplicate Application)",
                            code_snippet=first_search_line,
                            message=(
                                f"SEARCH block in '{rel_p}' is a verbatim substring of REPLACE block in the middle of the file. "
                                "Capture context on BOTH sides of the insertion or mutate the anchor line itself."
                            ),
                        )
                    )
                    preliminary_statuses.append(
                        (
                            "REPLACE",
                            rel_p,
                            False,
                            "non-idempotent SEARCH in REPLACE (middle of file)",
                        )
                    )
                    continue

                updated_text = current_text.replace(
                    rep_op.search_block, rep_op.replace_block, 1
                )
                if updated_text and not updated_text.endswith("\n"):
                    updated_text += "\n"
                staged_files[rel_p] = updated_text
                match_note = (
                    "100% exact match (EOF append)"
                    if is_eof
                    else (
                        "100% exact match (BOF prepend)"
                        if is_bof
                        else "100% exact match"
                    )
                )
                preliminary_statuses.append(
                    ("REPLACE", rel_p, True, match_note)
                )

    op_totals_per_file: dict[tuple[str, str], int] = {}
    for op_type, rel_p, _, _ in preliminary_statuses:
        key = (op_type, rel_p)
        op_totals_per_file[key] = (
            op_totals_per_file[key] + 1 if key in op_totals_per_file else 1
        )

    op_seen_counts: dict[tuple[str, str], int] = {}
    numbered_ops: list[tuple[str, str, bool, str, OrderedPatchOp]] = []
    for idx_op, (op_type, rel_p, stage_ok, stage_detail) in enumerate(
        preliminary_statuses
    ):
        key = (op_type, rel_p)
        current_idx = op_seen_counts[key] + 1 if key in op_seen_counts else 1
        op_seen_counts[key] = current_idx
        label_type = (
            f"{op_type} #{current_idx}"
            if op_totals_per_file[key] > 1
            else op_type
        )
        numbered_ops.append(
            (label_type, rel_p, stage_ok, stage_detail, parsed.ordered_ops[idx_op])
        )

    block_line_ranges: dict[tuple[str, str], tuple[int, int]] = {}
    for label_type, rel_p, stage_ok, _, ord_op in numbered_ops:
        if not stage_ok or rel_p not in staged_files:
            continue
        final_text = staged_files[rel_p]
        total_lines = len(final_text.splitlines())
        if ord_op.op_type == "CREATE":
            block_line_ranges[(label_type, rel_p)] = (1, max(1, total_lines))
        elif ord_op.op_type == "REPLACE" and ord_op.replace_op is not None:
            rep_b = ord_op.replace_op.replace_block
            pos = final_text.find(rep_b)
            if pos != -1:
                start_ln = final_text[:pos].count("\n") + 1
                end_ln = start_ln + rep_b.count("\n")
                block_line_ranges[(label_type, rel_p)] = (start_ln, end_ln)

    in_block_counts: dict[tuple[str, str], int] = {}
    legacy_warnings: list[RuleViolation] = []

    for rel_p, final_content in staged_files.items():
        post_apply_violations = validate_file_content(rel_p, final_content)
        for fv in post_apply_violations:
            matched_block_label = ""
            for (lbl, r_path), (s_ln, e_ln) in block_line_ranges.items():
                if r_path == rel_p and s_ln <= fv.line_number <= e_ln:
                    matched_block_label = lbl
                    in_block_counts[(lbl, r_path)] = (
                        in_block_counts[(lbl, r_path)] + 1
                        if (lbl, r_path) in in_block_counts
                        else 1
                    )
                    break

            if matched_block_label:
                all_violations.append(
                    RuleViolation(
                        file_path=fv.file_path,
                        line_number=fv.line_number,
                        rule_id=fv.rule_id,
                        law_reference=fv.law_reference,
                        code_snippet=fv.code_snippet,
                        message=f"[INSIDE {matched_block_label}] {fv.message}",
                    )
                )
            elif fv.rule_id in FILE_WIDE_FATAL_RULES:
                all_violations.append(
                    RuleViolation(
                        file_path=fv.file_path,
                        line_number=fv.line_number,
                        rule_id=fv.rule_id,
                        law_reference=fv.law_reference,
                        code_snippet=fv.code_snippet,
                        message=f"[BROKEN REFERENCE IN FILE OUTSIDE PATCH BLOCKS] {fv.message}",
                    )
                )
            else:
                legacy_warnings.append(
                    RuleViolation(
                        file_path=fv.file_path,
                        line_number=fv.line_number,
                        rule_id=fv.rule_id,
                        law_reference=fv.law_reference,
                        code_snippet=fv.code_snippet,
                        message=fv.message,
                    )
                )

    cross_file_violations = validate_repo_cross_references(
        root=ws.root,
        staged_files=staged_files,
        deleted_paths=deleted_paths,
    )
    all_violations.extend(cross_file_violations)

    fatal_outside_by_file: dict[str, list[int]] = {}
    for av in all_violations:
        if (
            av.message.startswith("[BROKEN REFERENCE IN FILE OUTSIDE PATCH BLOCKS]")
            or av.rule_id in FILE_WIDE_FATAL_RULES
            and not av.message.startswith("[INSIDE ")
        ):
            if av.file_path not in fatal_outside_by_file:
                fatal_outside_by_file[av.file_path] = []
            fatal_outside_by_file[av.file_path].append(av.line_number)

    final_statuses: list[OperationStatus] = []
    for label_type, rel_p, stage_ok, stage_detail, ord_op in numbered_ops:
        rng = (
            block_line_ranges[(label_type, rel_p)]
            if (label_type, rel_p) in block_line_ranges
            else None
        )
        range_str = f"lines {rng[0]}..{rng[1]}, " if rng is not None else ""
        b_count = (
            in_block_counts[(label_type, rel_p)]
            if (label_type, rel_p) in in_block_counts
            else 0
        )

        if not stage_ok:
            final_statuses.append(
                OperationStatus(
                    op_type=label_type,
                    rel_path=rel_p,
                    passed=False,
                    detail=stage_detail,
                )
            )
        elif b_count > 0:
            final_statuses.append(
                OperationStatus(
                    op_type=label_type,
                    rel_path=rel_p,
                    passed=False,
                    detail=f"{range_str}{stage_detail}, {b_count} blocking violation(s) in block",
                )
            )
        else:
            final_statuses.append(
                OperationStatus(
                    op_type=label_type,
                    rel_path=rel_p,
                    passed=True,
                    detail=f"{range_str}{stage_detail}, 0 violations in block",
                )
            )

    for rel_p, broken_lines in sorted(fatal_outside_by_file.items()):
        uniq_b = sorted(set(broken_lines))
        b_preview = ", ".join(str(x) for x in uniq_b[:10])
        final_statuses.append(
            OperationStatus(
                op_type="FILE-WIDE",
                rel_path=rel_p,
                passed=False,
                detail=f"{len(broken_lines)} broken symbol/syntax error(s) on untouched lines [{b_preview}]",
            )
        )

    if all_violations:
        report_text = format_violation_report(all_violations, final_statuses)
        ws.ai_dir.mkdir(parents=True, exist_ok=True)
        ws.validation_report.write_text(report_text + "\n", encoding="utf-8")
        raise PatchRejectedError(
            f"{report_text}\n\n📄 Full rejection report saved to: {ws.validation_report}"
        )

    print("\n🔍 Patch validation & staging summary (in patch order):")
    print("─" * 76)
    for st in final_statuses:
        icon = "✅" if st.passed else "❌"
        print(f"  {icon} {st.op_type:<11} {st.rel_path} ({st.detail})")
    print("─" * 76)

    if legacy_warnings:
        print(
            f"\n⚠️  Non-blocking legacy warnings outside patch blocks ({len(legacy_warnings)} total):"
        )
        for lw in legacy_warnings[:15]:
            print(
                f"   • {lw.file_path}:{lw.line_number} [{lw.rule_id}] {lw.message} -> `{lw.code_snippet}`"
            )
        if len(legacy_warnings) > 15:
            print(
                f"   ... and {len(legacy_warnings) - 15} more legacy warning(s) (run `devtool check` for full list)."
            )
        print()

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

    if has_git:
        run_git(args=["add", "-A"], cwd=ws.root, require_success=True)
        staged = run_git(
            args=["diff", "--cached", "--name-only"],
            cwd=ws.root,
            require_success=True,
        ).stdout.strip()
        if not staged:
            print("\nℹ️  No effective file changes to commit.")
            return

        run_git(
            args=["commit", "-m", parsed.commit_message],
            cwd=ws.root,
            require_success=True,
        )
        print(f'📦 Committed: "{parsed.commit_message}"')

        if force_push:
            branch = get_current_branch(ws.root)
            print(f"🚀 Pushing changes to remote (branch {branch})...")
            run_git(
                args=["push", "-u", "origin", branch],
                cwd=ws.root,
                require_success=True,
            )
            print("✅ Changes pushed to remote.")
    else:
        print("✅ All files validated and written to disk (Git not enabled).")


def validate_existing_files(targets: list[str]) -> None:
    """Run the universal architectural validator against existing workspace files."""
    ws = get_workspace_paths()
    search_targets = targets if targets else ["."]
    files_to_check: list[Path] = []

    for t_str in search_targets:
        resolved = resolve_path(t_str, ws.root)
        if not resolved.exists():
            raise ConfigurationError(f"Path does not exist: {t_str}")
        if resolved.is_file():
            files_to_check.append(resolved)
        elif resolved.is_dir():
            for py_file in sorted(resolved.iterdir()):
                if py_file.is_file() and py_file.suffix in (".py", ".pyi"):
                    files_to_check.append(py_file)
                elif py_file.is_dir() and not py_file.name.startswith("."):
                    for sub_root, _, sub_files in py_file.walk():
                        for sf in sub_files:
                            cand = sub_root / sf
                            if cand.suffix in (".py", ".pyi"):
                                files_to_check.append(cand)

    all_violations: list[RuleViolation] = []
    for fp in sorted(set(files_to_check)):
        rel_str = str(fp.relative_to(ws.root))
        content = fp.read_text(encoding="utf-8", errors="replace")
        all_violations.extend(validate_file_content(rel_str, content))

    if all_violations:
        report_text = format_violation_report(all_violations, [])
        ws.ai_dir.mkdir(parents=True, exist_ok=True)
        ws.validation_report.write_text(report_text + "\n", encoding="utf-8")
        raise PatchRejectedError(
            f"{report_text}\n\n📄 Full report saved to: {ws.validation_report}"
        )

    print(
        f"✅ Architectural validation passed: {len(set(files_to_check))} file(s) verified with 0 violations."
    )


def git_rollback() -> None:
    """Roll back the most recent Git commit interactively."""
    root = get_project_root()
    if not is_git_repo(root):
        raise ConfigurationError("Current project is not a Git repository.")

    branch = get_current_branch(root)
    last_commit = run_git(
        args=["log", "-1", "--pretty=%B"],
        cwd=root,
        require_success=True,
    ).stdout.strip()
    confirm = (
        input(f'⚠️  Roll back last commit "{last_commit}"? (y/N): ')
        .strip()
        .lower()
    )
    if confirm != "y":
        print("Rollback cancelled.")
        return

    is_pushed = False
    remotes = run_git(
        args=["remote"],
        cwd=root,
        require_success=False,
    ).stdout.split()
    if "origin" in remotes:
        check_remote = run_git(
            args=["merge-base", "--is-ancestor", "HEAD", f"origin/{branch}"],
            cwd=root,
            require_success=False,
        )
        if check_remote.returncode == 0:
            is_pushed = True

    run_git(args=["reset", "--hard", "HEAD~1"], cwd=root, require_success=True)
    run_git(args=["clean", "-fd"], cwd=root, require_success=True)
    print(f'✨ Commit "{last_commit}" removed.')

    if is_pushed:
        remote_confirm = (
            input(f"Roll back branch '{branch}' on remote via force-push? (y/N): ")
            .strip()
            .lower()
        )
        if remote_confirm == "y":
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
        branches = run_git(
            args=["branch", "--list"],
            cwd=root,
            require_success=True,
        ).stdout
        print(f"🌿 Current branch: {current}\n{branches}")
        return

    res = run_git(
        args=["branch", "--list"],
        cwd=root,
        require_success=True,
    ).stdout.splitlines()
    existing_branches = [b.strip().lstrip("* ") for b in res]

    if branch_name in existing_branches:
        run_git(args=["switch", branch_name], cwd=root, require_success=True)
        print(f"🔀 Switched to branch: {branch_name}")
    else:
        run_git(
            args=["switch", "-c", branch_name],
            cwd=root,
            require_success=True,
        )
        print(f"🌱 Created and switched to new branch: {branch_name}")


def run_black(target: str) -> None:
    """Format target path with Black and commit if inside a clean Git repository."""
    root = get_project_root()
    has_git = is_git_repo(root)

    if has_git:
        status_res = run_git(
            args=["status", "--porcelain"],
            cwd=root,
            require_success=True,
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
        status_res = run_git(
            args=["status", "--porcelain"],
            cwd=root,
            require_success=True,
        )
        if not status_res.stdout.strip():
            print("ℹ️  No changes (code is already formatted).")
            return

        msg = "Format code with Black"
        run_git(args=["add", "-A"], cwd=root, require_success=True)
        run_git(args=["commit", "-m", msg], cwd=root, require_success=True)
        print(f'📦 Committed: "{msg}"')


def init_project(
    init_git: bool,
    remote_url: str | None,
) -> None:
    """Initialize .ai workspace directory, dumpignore, and optional Git setup."""
    ws = get_workspace_paths()
    ws.ai_dir.mkdir(exist_ok=True)

    print(f"🚀 Initializing AI DevTool in: {ws.root}")
    has_git = is_git_repo(ws.root)
    setup_git = True if init_git else (remote_url is not None)

    if setup_git and not has_git:
        init_res = run_git(
            args=["init", "-b", "main"],
            cwd=ws.root,
            require_success=False,
        )
        if init_res.returncode != 0:
            run_git(args=["init"], cwd=ws.root, require_success=True)
            run_git(
                args=["branch", "-M", "main"],
                cwd=ws.root,
                require_success=True,
            )
        has_git = True

    if has_git:
        gitignore = ws.root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(DEFAULT_GITIGNORE_TEMPLATE, encoding="utf-8")
        else:
            content = gitignore.read_text(encoding="utf-8")
            if f"{AI_DIR_NAME}/" not in content and AI_DIR_NAME not in content:
                with open(gitignore, "a", encoding="utf-8") as handle:
                    handle.write(f"\n# AI DevTool workdir\n{AI_DIR_NAME}/\n")

    if remote_url is not None and has_git:
        remotes = run_git(
            args=["remote"],
            cwd=ws.root,
            require_success=False,
        ).stdout.split()
        if "origin" in remotes:
            run_git(
                args=["remote", "set-url", "origin", remote_url],
                cwd=ws.root,
                require_success=True,
            )
        else:
            run_git(
                args=["remote", "add", "origin", remote_url],
                cwd=ws.root,
                require_success=True,
            )

    existing_cfg = load_config(ws.config_file)
    final_remote = remote_url if remote_url is not None else existing_cfg.remote_url
    save_config(
        ws.config_file,
        DevtoolConfig(use_git=has_git, remote_url=final_remote),
    )

    if not ws.default_patch.exists():
        ws.default_patch.write_text(PATCH_PLACEHOLDER_TEXT, encoding="utf-8")

    if not ws.dumpignore_file.exists():
        ws.dumpignore_file.write_text(
            DEFAULT_DUMPIGNORE_TEMPLATE, encoding="utf-8"
        )

    print("✨ Workspace initialized.")
