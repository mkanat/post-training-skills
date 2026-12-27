#!/usr/bin/env python3
"""Prepare review forms, collect decisions, compare flags or retrieve verified evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import audit_corpus as audit
else:
    import audit_corpus as audit


def sample(report):
    return {ref: cell["source"] for cell in report["strata"] for ref in cell["sample"]}


def findings(report, path):
    """Reconcile the issue counts and retain only the selected occurrences."""
    issues = {}
    counts = [Counter() for _ in report["inputs"]]
    seen = [bytearray(entry["lines"]) for entry in report["inputs"]]
    fingerprint = hashlib.sha256()
    for raw in audit.lines(path):
        fingerprint.update(raw)
        row = audit.checks.parse(raw)
        if not isinstance(row, dict) or not isinstance(row.get("ref"), str):
            raise ValueError("invalid finding")
        ref = row["ref"]
        codes = row["issues"]
        if (
            not isinstance(codes, dict)
            or not codes
            or not re.fullmatch("[1-9][0-9]*:[1-9][0-9]*", ref)
        ):
            raise ValueError("invalid issue list or reference")
        shard, n = (int(k) - 1 for k in ref.split(":"))
        if shard >= len(seen) or n >= len(seen[shard]) or seen[shard][n]:
            raise ValueError("duplicate or unknown finding")
        seen[shard][n] = 1
        counts[shard].update(codes.keys())
        if ref in report["review_rows"]:
            issues[ref] = set(codes)
    for entry, actual in zip(report["inputs"], counts, strict=True):
        expected = Counter(entry["issues"])
        expected.update({"invalid." + k: n for k, n in entry["invalid_reasons"].items()})
        if actual != expected:
            raise ValueError("findings disagree with the report")
    return issues, fingerprint.hexdigest()


def checked_refs(report, path):
    """A passing check and no applicable check both produce no failure flag."""
    if not report["checks_sha256"] and not path:
        return {}
    if not path or not report["checks_sha256"]:
        raise ValueError("provide --checks exactly when the original scan used it")
    fingerprint = hashlib.sha256()
    checked = {}
    lines = audit.lines(path)
    for entry in report["inputs"]:
        if entry["role"] != "train":
            continue
        for n in range(1, entry["lines"] + 1):
            raw = next(lines, None)
            if raw is None:
                raise ValueError("incomplete checks file")
            fingerprint.update(raw)
            ref = f"{entry['shard']}:{n}"
            if ref in report["review_rows"]:
                record = audit.checks.parse(raw, decimal=True)
                if not isinstance(record, dict):
                    raise ValueError("invalid checks file")
                if record["checks"]:
                    checked[ref] = set(record["checks"])
    if next(lines, None) is not None or fingerprint.hexdigest() != report["checks_sha256"]:
        raise ValueError("checks file differs from the scan")
    return checked


def compare(report, args):
    """Cross-tabulate reviews after adjudication. Keep diagnostic cases separate."""
    reviews, revisions = audit.load_reviews(args.reviews, report["audit_id"], report["review_rows"])
    issues, digest = findings(report, args.report.with_name("findings.jsonl"))
    checked = checked_refs(report, args.checks)

    def tabulate(refs):
        by_verdict = {}
        missed = []
        checks_on_failures = {}
        conflicts = {}
        for ref in refs:
            verdict = reviews[ref]["verdict"] if ref in reviews else "pending"
            counts = by_verdict.setdefault(verdict, Counter())
            codes = issues.get(ref, set())
            names = checked.get(ref, set())
            failed = {k.removeprefix("fail.") for k in codes if k.startswith("fail.")}
            unknown = {k.removeprefix("unknown.") for k in codes if k.startswith("unknown.")}
            if not (failed | unknown) <= names:
                raise ValueError("reference findings disagree with check coverage")
            counts.update(
                rows=1,
                no_flags=int(not codes),
                no_checks=int(not names),
                all_applied_checks_pass=int(bool(names) and not (failed or unknown)),
                any_failed_check=int(bool(failed)),
                any_unknown_check=int(bool(unknown)),
            )
            if verdict == "fail":
                if peers := report.get("prior_pass_refs", {}).get(ref):
                    conflicts[ref] = peers
                if not codes:
                    missed.append(ref)
                for name in names:
                    status = "fail" if name in failed else "unknown" if name in unknown else "pass"
                    tally = checks_on_failures.setdefault(
                        name, {"pass": 0, "fail": 0, "unknown": 0}
                    )
                    tally[status] += 1
        return {
            "by_verdict": by_verdict,
            "unflagged_failures": missed,
            "checks_on_failures": checks_on_failures,
            "prior_pass_conflicts": conflicts,
        }

    return {
        "audit_id": report["audit_id"],
        "review_sha256": revisions,
        "checks_sha256": report["checks_sha256"],
        "findings_sha256": digest,
        "sample": tabulate(sample(report)),
        "targeted_only": tabulate(report["targeted"]),
    }


def inspect(report, args):
    """Read arbitrary witnesses without changing either review queue."""
    refs = set(args.refs)
    if len(refs) != len(args.refs) or any(
        not re.fullmatch("[1-9][0-9]*:[1-9][0-9]*", r) for r in refs
    ):
        raise ValueError("supply distinct shard:line references")
    shards = {int(r.split(":")[0]) for r in refs}
    if len(shards) != 1 or max(shards) > len(report["inputs"]):
        raise ValueError("supply references from one known shard")
    shard = shards.pop()
    expected = report["inputs"][shard - 1]
    records = []
    fingerprint = hashlib.sha256()
    n = 0
    for n, raw in enumerate(audit.lines(args.input), 1):
        fingerprint.update(raw)
        ref = f"{shard}:{n}"
        if ref in refs:
            records.append(
                {
                    "audit_id": report["audit_id"],
                    "ref": ref,
                    "role": expected["role"],
                    "row": audit.checks.parse(raw),
                }
            )
    if n != expected["lines"] or fingerprint.hexdigest() != expected["sha256"]:
        raise ValueError("input differs from scanned shard")
    if len(records) != len(refs):
        raise ValueError("reference outside scanned shard")
    return records


def batch(report, args):
    """Export only selected unreviewed rows. Hide diagnostics and any external keys."""
    completed, _ = audit.load_reviews(args.completed, report["audit_id"], report["review_rows"])
    kind = "targeted" if args.targeted else "sample"
    sources = sample(report)
    pool = set(report["targeted"] if args.targeted else sources)
    if args.source:
        if args.targeted or args.source not in sources.values():
            raise ValueError("source must name a sampled stratum in a probability batch")
        pool = {ref for ref in pool if sources[ref] == args.source}
    if args.refs:
        if not set(args.refs) <= pool:
            raise ValueError("ref is outside this selection")
        pool.intersection_update(args.refs)
    pending = pool - set(completed)
    forms = []
    for raw in audit.lines(args.report.with_name(kind + ".jsonl")):
        entry = audit.checks.parse(raw)
        if not isinstance(entry, dict) or entry.get("audit_id") != report["audit_id"]:
            raise ValueError("foreign review form")
        ref = entry["ref"]
        if not isinstance(ref, str) or ref not in pending:
            continue
        pending.remove(ref)
        form = {
            "ref": ref,
            "audit_id": report["audit_id"],
            "verdict": None,
            "category": None,
            "evidence": None,
        }
        if args.include_text:
            expected = report["review_rows"][ref].get("row_sha256")
            if (
                not expected
                or "row" not in entry
                or audit.checks.digest(entry["row"]).hex() != expected
            ):
                raise ValueError(f"missing or changed private copy for {ref}")
            form["row"] = entry["row"]
        forms.append(form)
        if len(forms) == args.limit:
            break
    if pending and len(forms) < args.limit:
        raise ValueError("missing selected form")
    return forms


def collect(report, args):
    """Require the same inputs and draw. Separately saved planned extras need their full text."""
    previous = audit.read_report(args.previous_report) if args.previous_report else report
    old_id = previous["audit_id"]
    extras = set(report.get("supplemental", [])) if args.supplemental else set()
    if args.supplemental and (
        not args.previous_report or not extras or extras.intersection(previous["review_rows"])
    ):
        raise ValueError("supply a separate planned draw outside the original review queues")
    if args.previous_report:

        def design(r):
            roster = [(e["role"], e["lines"], e["sha256"], e["invalid"]) for e in r["inputs"]]
            draw = [
                (
                    c["source"],
                    c["domain"],
                    c["stratum"],
                    c["rows"],
                    [ref for ref in c["sample"] if ref not in extras],
                )
                for c in r["strata"]
            ]
            return roster, r["seed"], r["per_stratum"], draw

        if design(previous) != design(report):
            raise ValueError("different input, population or sample")
    decisions, _ = audit.load_reviews(args.reviews, old_id, previous["review_rows"])
    if not decisions:
        raise ValueError("no completed decisions")
    ledger = []
    for ref, item in decisions.items():
        row = previous["review_rows"][ref]
        selected = report["review_rows"].get(ref)
        if selected != row or (args.previous_report and not row.get("row_sha256")):
            raise ValueError(f"changed, unbound or unselected record {ref}")
        entry = {"ref": ref, "audit_id": report["audit_id"], **item}
        if args.previous_report:
            entry["source_audit_id"] = old_id
        ledger.append(entry)
    if args.supplemental:
        selected_rows = {ref: report["review_rows"][ref] for ref in extras}
        supplemental, hashes = audit.load_reviews([args.supplemental], None, selected_rows)
        if supplemental.keys() != extras:
            raise ValueError("incomplete supplemental draw")
        for ref, item in supplemental.items():
            ledger.append(
                {
                    "ref": ref,
                    "audit_id": report["audit_id"],
                    "source_ledger_sha256": hashes[0],
                    **item,
                }
            )
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(required=True)
    take = tasks.add_parser("batch", help="prepare a batch of pending forms")
    take.set_defaults(run=batch)
    take.add_argument("report", type=Path)
    take.add_argument("--completed", nargs="+", type=Path, default=[])
    take.add_argument("--targeted", action="store_true")
    take.add_argument("--limit", type=int, default=10)
    take.add_argument("--source")
    take.add_argument("--refs", nargs="+")
    take.add_argument(
        "--include-text",
        action="store_true",
        help="include verified copies from a text-enabled scan",
    )
    save = tasks.add_parser(
        "collect", help="validate and consolidate reviewed forms without source text"
    )
    save.set_defaults(run=collect)
    save.add_argument("report", type=Path)
    save.add_argument("reviews", nargs="+", type=Path)
    save.add_argument(
        "--supplemental",
        type=Path,
        help="reconcile a complete predeclared extra draw with verified copies",
    )
    save.add_argument(
        "--previous-report",
        type=Path,
        help="explicitly reuse decisions from an identical population and sample",
    )
    show = tasks.add_parser("inspect", help="copy private witnesses from one verified input shard")
    show.set_defaults(run=inspect)
    show.add_argument("report", type=Path)
    show.add_argument("input", type=Path, help="original scanner input, JSONL or JSONL.gz")
    show.add_argument("--refs", nargs="+", required=True, help="shard:line references to inspect")
    comparison = tasks.add_parser("compare", help="compare review verdicts with scan findings")
    comparison.set_defaults(run=compare)
    comparison.add_argument("report", type=Path)
    comparison.add_argument("reviews", nargs="+", type=Path)
    comparison.add_argument("--checks", type=Path, help="same checks file as the original scan")
    for p in (take, save, show):
        p.add_argument("--out", type=Path, required=True, help="create a new private JSONL file")
    args = parser.parse_args()
    if getattr(args, "limit", 1) < 1:
        parser.error("limit must be positive")
    if args.run != compare and args.out.suffix == ".gz":
        parser.error("choose an uncompressed output filename")
    try:
        report = audit.read_report(args.report)
        records = args.run(report, args)
        if args.run == compare:
            print(json.dumps(records, indent=2, sort_keys=True))
            return 0
        with open(args.out, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            for r in records:
                audit.write_line(stream, r)
        print(f"Wrote {len(records)} rows to {args.out}")
        return 0
    except (OSError, EOFError, ValueError, KeyError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
