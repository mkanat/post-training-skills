#!/usr/bin/env python3
"""Audit a local SFT corpus from its checkout and prepare a private review workspace."""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import warnings
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import audit_corpus as audit
    from . import project_inputs as inputs
    from . import review_cases
    from . import sft_checks as checks
else:
    import audit_corpus as audit
    import project_inputs as inputs
    import review_cases
    import sft_checks as checks

HERE = Path(__file__).resolve().parent
RUBRIC = "sft-review / demonstration quality v1 / one reviewer"
_JSON_ONLY = re.compile(
    r"(?:return|respond with|output|reply with) (?:only (?:valid )?json|(?:valid )?json only)[.!]?",
    re.I,
)
_WORDS = re.compile(
    r'(?:use|include) (?:the word )?"([A-Za-z]+)" (at least|less than|exactly) (?:([0-9]{1,6}) times?|once)[.!]?',
    re.I,
)


def store(path, value):
    """Only derived reports are replaced. Never rewrite a source or a review form."""
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    write(path, text)


def write(path, text):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def auto_rules(row, view):
    """Narrow, independently measured properties. Never trust a row's own reference or verdict."""
    if view is None or view.final is None:
        return {}
    answer = view.final
    messages = row.get("messages")
    if messages:
        prompt = (
            messages[-2].get("content")
            if len(messages) > 1 and messages[-2].get("role") == "user"
            else None
        )
    else:
        prompt = row.get("prompt", row.get("instruction"))
    rules = {}
    if isinstance(prompt, str):
        # Only match an entire instruction or the last line. Never parse a quoted fragment as an instruction.
        last = prompt.strip().rsplit("\n", 1)[-1].strip()
        if _JSON_ONLY.fullmatch(last):
            try:
                checks.parse(answer)
            except checks.InvalidRow as exc:
                rules["json_syntax"] = {
                    "status": "unknown" if str(exc) == "json_too_deep" else "fail"
                }
            else:
                rules["json_syntax"] = {"status": "pass"}
        if m := _WORDS.fullmatch(last):
            word, relation, n = m.groups()
            n = int(n) if n else 1
            count = len(re.findall(rf"\b{re.escape(word)}\b", answer, re.I))
            ok = {
                "at least": count >= n,
                "less than": count < n,
                "exactly": count == n,
            }[relation.lower()]
            rules["word_frequency"] = {"status": "pass" if ok else "fail"}
    fence = chr(96) * 3
    stripped = answer.strip()
    if (
        stripped.startswith(fence)
        and stripped.endswith(fence)
        and stripped.count(fence) == 2
        and (program := next(checks.python_blocks(answer), None)) is not None
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(program)
        except (ValueError, SyntaxError):
            status = "fail"
        except RecursionError:
            status = "unknown"
        else:
            status = "pass"
        rules["python_ast"] = {"status": status}
    return rules


def evidence(train, destination, side):
    # Persist statuses only. The original answer keys stay in the caller's file.
    supplied = audit.lines(side) if side else None
    fingerprint = hashlib.sha256()
    with destination.open("xb") as out:
        for number, shard in enumerate(train, 1):
            for line, raw in enumerate(audit.lines(shard), 1):
                try:
                    row = checks.parse(raw)
                    view = checks.inspect_row(row)
                except checks.InvalidRow:
                    row, view = None, None
                rules = auto_rules(row, view)
                if supplied is not None:
                    extra = next(supplied, None)
                    statuses = audit.aligned_checks(raw, extra, view, f"{number}:{line}")
                    fingerprint.update(extra or b"")
                    if statuses.keys() & rules.keys():
                        raise ValueError("supplied name collides with an automatic check")
                    rules.update({k: {"status": v} for k, v in statuses.items()})
                audit.write_line(out, {"sha256": hashlib.sha256(raw).hexdigest(), "checks": rules})
    if supplied is not None and next(supplied, None) is not None:
        raise ValueError("extra evidence after last training record")
    return fingerprint.hexdigest() if side else None


def packed_bundles(root):
    """Only a complete local packed-layout signature can select the optional reader."""
    if not root.is_dir():
        return []

    def matches(path):
        return (
            (path / "tokenizer.json").is_file()
            and (path / "token_byte_lengths.bin").is_file()
            and any(
                (p.parent / "sft_L2048" / "ids.bin").is_file() for p in path.glob("*/manifest.json")
            )
        )

    if matches(root):
        return [root]
    return [
        p
        for base in (root, root / "data", root / "tmp", root / "datasets")
        if base.is_dir() and not base.is_symlink()
        for p in sorted(base.iterdir())
        if not p.name.startswith(".") and not p.is_symlink() and p.is_dir() and matches(p)
    ]


def packed(args, out, bundle):
    """Run the packed-data adapter in a project environment selected by the reviewing agent."""
    if not args.project_reader:
        raise ValueError(
            "packed bundle detected. Inspect the trusted reader, then use --project-reader with its checkout"
        )
    if args.heldout or args.checks:
        raise ValueError("packed adapter takes held-out sets and checks from the bundle")
    checkout = args.project_reader.resolve(strict=True)
    if not (checkout / "src" / "aro" / "data" / "posttrain_data.py").is_file():
        raise ValueError("project reader missing")
    python = checkout / ".venv" / "bin" / "python"
    cmd = [
        str(python) if python.is_file() else sys.executable,
        "-B",
        str(HERE / "audit_aro_v5.py"),
        str(bundle),
        "--out",
        str(out / "packed"),
        "--per-stratum",
        str(args.per_stratum),
        "--seed",
        str(args.seed),
        "--examples",
        str(args.examples),
        "--workers",
        str(args.workers),
    ]
    for previous in args.prior_review:
        cmd.extend(["--prior-review", str(previous.resolve(strict=True))])
    if args.prebuild:
        cmd.append("--prebuild")
    if args.review_plan:
        cmd.extend(["--review-plan", str(args.review_plan.resolve(strict=True))])
    if not args.redact:
        cmd.append("--include-text")
    if args.skip_spans:
        cmd.append("--skip-spans")
    process = subprocess.run(
        cmd, env={**os.environ, "PYTHONPATH": str(checkout / "src")}, cwd=out, check=False
    )
    result = out / "packed" / "result.json"
    if not result.is_file() or process.returncode not in (0, 1):
        raise ValueError("packed scan failed. Inspect the adapter error before continuing")
    detail = checks.parse(result.read_bytes())
    return {
        "adapter": "packed",
        "bundle": str(bundle),
        "result_sha256": inputs.sha(result),
        "audit_id": detail["audit_id"],
        "unresolved": [],
    }


def portable(args, out, root):
    selected, unresolved = inputs.discover(root, args.train, args.heldout)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        views = out / "views" if args.keep_views else Path(tmp)
        views.mkdir(exist_ok=True, mode=0o700)
        roster = []
        train = []
        held = []
        for n, entry in enumerate(selected, 1):
            path = views / f"{n}.jsonl"
            roster.append(inputs.export(entry, path))
            (train if entry.role == "train" else held).append(path)
        manifest = out / "inputs.json"
        store(manifest, {"inputs": roster})
        side = out / "checks.jsonl"
        supplied_sha = evidence(train, side, args.checks)
        label = "portable / " + (
            "provided evidence" if args.checks else "automatic property checks"
        )
        audit.scan(
            argparse.Namespace(
                train=train,
                heldout=held,
                prior_review=args.prior_review,
                checks=side,
                expect=manifest,
                out=out / "scan",
                label=label,
                seed=args.seed,
                per_stratum=args.per_stratum,
                prebuild=args.prebuild,
                review_plan=args.review_plan,
                examples=args.examples,
                include_text=not args.redact,
            )
        )
        report = audit.read_report(out / "scan" / "report.json")
        return {
            "adapter": "portable",
            "audit_id": report["audit_id"],
            "inputs_sha256": inputs.sha(manifest),
            "supplied_checks_sha256": supplied_sha,
            "unresolved": [str(p) for p in unresolved],
            "retained_views": args.keep_views,
        }


def workdir(out, project):
    return out / "packed" if project["adapter"] == "packed" else out


def verify(out, project):
    base = workdir(out, project)
    if project["adapter"] == "packed":
        if inputs.sha(base / "result.json") != project["result_sha256"]:
            raise ValueError("changed packed result")
    elif inputs.sha(out / "inputs.json") != project["inputs_sha256"]:
        raise ValueError("changed input roster")
    report = audit.read_report(base / "scan" / "report.json")
    if project["audit_id"] != report["audit_id"] or project["findings_sha256"] != inputs.sha(
        base / "scan" / "findings.jsonl"
    ):
        raise ValueError("changed report or findings")
    return base, report


def packed_findings(base):
    """Include independently checked packed-only exclusions in the project result."""
    artifacts = checks.parse((base / "result.json").read_bytes())["artifacts"]

    def read_verified(filename):
        path = base / filename
        if inputs.sha(path) != artifacts[filename]["sha256"]:
            raise ValueError(f"changed packed evidence in {filename}")
        return checks.parse(path.read_bytes())

    verified = read_verified("verified.json")
    probes = read_verified("evidence.json")["probes"]
    counts = {"Frozen exclusions": probes.get("frozen_exclusion", {}).get("rows", 0)}
    if verified.get("capability_panel_sha256"):
        counts["Pinned capability turn matches"] = probes.get("capability_overlap", {}).get(
            "rows", 0
        )
    return verified["absent_optional_splits"], counts


def review_inputs(out):
    """Bind working decisions to this project's scan and immutable evidence."""
    project = checks.parse((out / "project.json").read_bytes())
    if (
        project.get("run_id")
        != checks.digest({k: v for k, v in project.items() if k != "run_id"}).hex()
    ):
        raise ValueError("changed project receipt")
    base, report = verify(out, project)
    forms = sorted((out / "reviews").glob("*.jsonl"))
    if not forms or any(p.is_symlink() or not p.is_file() for p in forms):
        raise ValueError("expected review forms in the private reviews directory")
    return project, base, report, forms


def finish(out, rubric):
    project, base, report, forms = review_inputs(out)
    args = argparse.Namespace(
        report=base / "scan" / "report.json",
        reviews=forms,
        rubric=rubric,
        checks=base / "checks.jsonl",
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        audit.summarize(args)
    summary = checks.parse(buffer.getvalue())
    comparison: dict[str, Any] = review_cases.compare(report, args)
    if comparison["review_sha256"] != summary["review_sha256"]:
        raise ValueError("decisions changed during aggregation")
    store(out / "summary.json", summary)
    store(out / "comparison.json", comparison)
    train = report["train"]
    held = report["heldout"]
    invalid = sum(p["invalid"] for p in report["inputs"])
    coverage = train["reference_coverage"]
    flags = report["flagged_lines"]["train"]
    counts = [summary[k] for k in ("sample", "targeted_only")]
    pending = sum(s["pending"] for s in counts)
    uncertain = sum(s["uncertain"] for s in counts)
    failures = sum(s["fail"] for s in counts)
    gaps = []
    if not train["rows"]:
        gaps.append("No readable training examples.")
    if invalid:
        gaps.append(f"{invalid:,} invalid input records excluded. Inspect each invalid reason.")
    if not held or not held["rows"]:
        gaps.append("No readable held-out records. Split overlap is unknown.")
    if project["unresolved"]:
        gaps.append(
            f"{len(project['unresolved'])} unassigned candidate files. Check the project receipt and active reader."
        )
    if not summary["sample"]["selected"]:
        gaps.append("No probability sample drawn.")
    if pending or uncertain:
        gaps.append(f"{pending:,} pending and {uncertain:,} uncertain semantic decisions.")
    packed_counts = {}
    if project["adapter"] == "packed":
        absent, packed_counts = packed_findings(base)
        if absent:
            gaps.append(f"{len(absent)} optional splits missing.")
    limits = summary.get("limits", {})
    unresolved = [
        name for name, rule in limits.items() if rule["status"] in {"missing", "unresolved"}
    ]
    if unresolved:
        gaps.append("Cannot determine whether limits are met for " + ", ".join(unresolved) + ".")
    findings = bool(flags or failures or any(packed_counts.values()))
    state = "incomplete" if gaps else ("findings" if findings else "reviewed sample")
    deletion = train["issues"].get("filesystem_deletion_code", 0)
    deletion += (held or {}).get("issues", {}).get("filesystem_deletion_code", 0)
    safety = (
        "Treat corpus code and tests as untrusted. Before any build, test or replay, "
        "verify that untrusted execution is confined to a disposable, isolated runner. "
        "Static checks cannot establish safe execution."
    )
    if deletion:
        safety = (
            f"Possible file deletion code appeared in {deletion:,} record{'s' if deletion != 1 else ''}. "
            + safety
        )
    lines = [
        "# SFT corpus audit",
        "",
        f"**{state.capitalize()}**",
        "",
        safety,
        "",
        f"Readable records include {train['rows']:,} for training and {(held or {}).get('rows', 0):,} held out.",
        "",
        f"The scanner flagged {flags:,} training records. "
        f"At least one property failed on {coverage['any_fail']:,} records. "
        f"Checks produced a pass or fail on {coverage['any_pass_or_fail']:,} records. "
        f"No checks applied to {coverage['no_checks']:,}.",
        "",
        "## Coverage",
        "",
        *(f"- {g}" for g in gaps),
        *(
            f"- {k} affected {v:,} training record{'s' if v != 1 else ''}."
            for k, v in packed_counts.items()
        ),
        f"- Assistant actions under supervision total {train['assistant_turns']:,}.",
        f"- Scored token counts are available for {train['scored_tokens']['known_rows']:,} records. "
        f"Stepped token counts are available for {train['stepped_tokens']['known_rows']:,}.",
        "- A property check covers only its stated condition. Unflagged answers can still be wrong.",
        "- Establish effective labels, training exposure and split membership from the active reader and run.",
        "",
        "## Review decisions",
        "",
        "| Queue | Pass | Fail | Uncertain | Pending | Failures without checks | Failures passing all applied checks |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    details = []
    for name, key in (("Random", "sample"), ("Targeted", "targeted_only")):
        counts_row = summary[key]
        failed = comparison[key]["by_verdict"].get("fail", {})
        lines.append(
            f"| {name} | "
            + " | ".join(str(counts_row[k]) for k in ("pass", "fail", "uncertain", "pending"))
            + f" | {failed.get('no_checks', 0)} | {failed.get('all_applied_checks_pass', 0)} |"
        )
        for check, outcomes in sorted(comparison[key]["checks_on_failures"].items()):
            details.append(
                f"| {name} | `{check}` | {outcomes['pass']} | {outcomes['fail']} | {outcomes['unknown']} |"
            )
    if details:
        lines.extend(
            [
                "",
                "### Checks on failed demonstrations",
                "",
                "Multiple checks can cover one row. A syntax pass only establishes that code parses.",
                "",
                "| Queue | Check | Pass | Fail | Unknown |",
                "| --- | --- | ---: | ---: | ---: |",
                *details,
            ]
        )
    missed = len(comparison["sample"]["unflagged_failures"])
    lines.extend(
        [
            "",
            f"{missed} random-sample failures had no automated flag. Targeted cases are excluded from prevalence estimates.",
        ]
    )
    estimate = summary["estimate_for_readable_train_rows"]
    if estimate and estimate["defect_rate"] is not None:
        lo, hi = estimate["confidence_95"]
        lines.extend(
            [
                "",
                f"Estimated failure rate among readable training rows {estimate['defect_rate']:.2%} "
                f"(conservative 95% interval {lo:.2%} to {hi:.2%}).",
            ]
        )
    elif estimate and not pending:
        lower, upper = estimate["unresolved_range"]
        lo, hi = estimate["confidence_95"]
        lines.extend(
            [
                "",
                f"With uncertain judgments counted either way, the weighted estimate among readable training rows ranges from {lower:.2%} to {upper:.2%} (conservative 95% interval {lo:.2%} to {hi:.2%}).",
            ]
        )
    for field, bounds in summary["estimated_token_share_on_failed_rows"].items():
        if bounds is None:
            continue
        lower, upper = bounds
        share = f"{lower:.2%}" if lower == upper else f"{lower:.2%} to {upper:.2%}"
        lines.extend(
            [
                "",
                f"Estimated share of {field.replace('_', ' ')} on failed demonstrations is {share}. "
                "The calculation weights examples by length within each stratum. "
                "Ranges reflect uncertain judgments only. A few long examples can dominate a small sample.",
            ]
        )
    if risk := summary.get("token_risk"):
        lines.extend(["", "### Sources contributing to the lower scored-token estimate", ""])
        for source, contribution in sorted(
            risk["lower_by_source"].items(), key=lambda pair: -pair[1]
        ):
            if contribution:
                lines.append(f"- {source} adds {contribution * 100:.2f} percentage points.")
        if omission := risk["largest_drop"]:
            lines.extend(
                [
                    "",
                    f"Omitting just `{omission['ref']}` from its sample, keeping population "
                    f"weights fixed, lowers the estimate to {omission['lower_without_row']:.2%}. "
                    "Keep the original estimate for the decision.",
                ]
            )
    if plan := report.get("review_plan"):
        lines.extend(
            [
                "",
                "## Frozen review plan",
                "",
                f"The random sample includes {len(report['supplemental'])} additional blind draws. "
                "All prior matches and test workload leads are in the review queues.",
            ]
        )
        if limits:
            lines.extend(
                ["", "| Measure | Limit | Observed range | Status |", "| --- | ---: | ---: | --- |"]
            )
        for name, rule in limits.items():
            is_rate = name in ("rows", "scored_tokens") or name.endswith("/sample")
            fmt = ".2%" if is_rate else "d"
            limit = format(rule["limit"], fmt)
            span = rule["range"]
            observed = (
                "Unavailable"
                if span is None
                else " to ".join(dict.fromkeys(format(val, fmt) for val in span))
            )
            lines.append(f"| `{name}` | {limit} | {observed} | {rule['status']} |")
        if plan["prebuild"]:
            lines[0] = "# SFT pre-build pilot"
            if gaps or failures or coverage["any_fail"] or any(packed_counts.values()):
                decision = "**Hold the full build.**"
            elif flags:
                decision = "**Investigate flagged records before building.**"
            else:
                decision = "**Pilot reviewed.** Verify independent replay and recipe coverage before building."
            lines[2:2] = [decision, ""]
            lines.extend(
                [
                    "",
                    "This pilot cannot establish the quality or reproducibility of the final training corpus.",
                ]
            )
    if previous := report.get("prior_reviews"):
        n = sum(review["failed"] for review in previous.values())
        disputed = sum(review.get("uncertain", 0) for review in previous.values())
        remaining = sum(review["pending"] for review in previous.values())
        lines.extend(
            [
                "",
                "## Previous reviews",
                "",
                f"Compared {n:,} failures across {len(previous)} prior audits. "
                f"Earlier reviewers marked {disputed:,} cases uncertain. "
                + f"{remaining:,} previous decisions were pending.",
                "Inspect `prior_` matches in context. Each new example needs its own verdict.",
            ]
        )
        for name, key in (("Random", "sample"), ("Targeted", "targeted_only")):
            conflicts = comparison[key]["prior_pass_conflicts"]
            if conflicts:
                lines.extend(
                    [
                        "",
                        f"**{name} review conflicts**",
                        "",
                        "These failed demonstrations previously passed with identical context and masks. "
                        "Adjudicate both decisions before relying on either verdict.",
                        "",
                    ]
                )
                for ref, peers in conflicts.items():
                    lines.append(
                        f"- `{ref}` previously passed in " + ", ".join(f"`{p}`" for p in peers)
                    )
    if train["issues"]:
        lines.extend(
            [
                "",
                "## Training findings",
                "",
                "Counts can overlap. Inspect the linked record references before attributing a cause.",
                "",
            ]
        )
        for code, count in sorted(train["issues"].items(), key=lambda pair: (-pair[1], pair[0])):
            lines.append(f"- {code} ({count:,})")
    relative = base.relative_to(out)
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- [Scanner report]({relative / 'scan/report.json'})",
            f"- [Finding references]({relative / 'scan/findings.jsonl'})",
            "- [Decision totals](summary.json) and [missed issues](comparison.json)",
            "- [Project receipt](project.json)",
            "",
        ]
    )
    write(out / "REPORT.md", "\n".join(lines))
    print(
        f"{state}. {flags} flagged, {failures} reviewed failures, {pending} pending. {out / 'REPORT.md'}"
    )
    return int(bool(gaps or findings))


def run(args):
    if args.finish:
        if args.prior_review or args.prebuild or args.review_plan:
            raise ValueError("choose the plan and --prior-review when scanning, before --finish")
        return finish(args.finish.resolve(strict=True), args.rubric)
    root = args.project.resolve(strict=True)
    args.train = [p.resolve(strict=True) for p in args.train]
    args.heldout = [p.resolve(strict=True) for p in args.heldout]
    bundles = packed_bundles(root) if not args.train else []
    if len(bundles) > 1:
        raise ValueError("multiple packed builds. Trace the active config and select a bundle")
    if args.project_reader and not bundles:
        raise ValueError("no matching packed bundle in project")
    if args.out:
        out = args.out.absolute()
        out.mkdir(mode=0o700, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="sft-review-")).resolve()
    print(f"Private audit directory {out}", flush=True)
    project = packed(args, out, bundles[0]) if bundles else portable(args, out, root)
    base = workdir(out, project)
    project.update(
        version=1,
        findings_sha256=inputs.sha(base / "scan" / "findings.jsonl"),
        code={
            p.name: inputs.sha(p)
            for p in (Path(__file__), Path(inputs.__file__), Path(review_cases.__file__))
        },
        redacted=args.redact,
    )
    project["run_id"] = checks.digest(project).hex()
    if args.expect and project != checks.parse((args.expect / "project.json").read_bytes()):
        raise ValueError("inputs, options, code or scan differ from the expected run")
    (out / "reviews").mkdir(mode=0o700)
    for name in ("sample.jsonl", "targeted.jsonl"):
        shutil.copyfile(base / "scan" / name, out / "reviews" / name)
    store(out / "project.json", project)
    return finish(out, args.rubric)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    audit.review_plan.options(cli)
    cli.add_argument("project", nargs="?", type=Path, default=Path.cwd())
    cli.add_argument("--train", nargs="+", type=Path, default=[])
    cli.add_argument("--heldout", nargs="+", type=Path, default=[])
    cli.add_argument("--out", type=Path, help="new private directory (default: system scratch)")
    cli.add_argument(
        "--checks", type=Path, help="independent evidence aligned to normalized training bytes"
    )
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--per-stratum", type=int, default=20)
    cli.add_argument("--examples", type=int, default=2)
    cli.add_argument(
        "--redact",
        action="store_true",
        help="omit text from review forms and discard private views",
    )
    cli.add_argument(
        "--keep-views",
        action="store_true",
        help="retain normalized text views for private inspection",
    )
    cli.add_argument(
        "--prior-review",
        type=Path,
        action="append",
        default=[],
        help="check for recurrence of failures from a previous project review (repeatable)",
    )
    cli.add_argument("--expect", type=Path, help="require reproduction of a previous project scan")
    cli.add_argument("--finish", type=Path, help="refresh a private run after filling review forms")
    cli.add_argument("--rubric", default=RUBRIC)
    cli.add_argument(
        "--project-reader",
        type=Path,
        help="trusted project checkout for the detected packed-data reader",
    )
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--skip-spans", action="store_true")
    args = cli.parse_args(argv)
    if (
        min(args.per_stratum, args.examples) < 0
        or args.workers < 1
        or (args.redact and args.keep_views)
    ):
        cli.error("invalid sample size, worker count or view retention")
    try:
        return run(args)
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        sqlite3.Error,
        zlib.error,
        csv.Error,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
