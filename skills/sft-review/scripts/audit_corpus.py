#!/usr/bin/env python3
"""Audit local JSONL demonstrations and summarize a separate semantic review."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import review_plan
    from . import sft_checks as checks
else:
    import review_plan
    import sft_checks as checks

VERSION = 1
TOKEN_FIELDS = ("scored_tokens", "stepped_tokens")
DIMENSIONS = ("source", "domain", "stratum")


def lines(path: Path) -> Iterator[bytes]:
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as stream:
        yield from stream


def write_line(stream, obj):
    stream.write(checks.canonical(obj) + b"\n")


def rank(seed, ref):
    # Rank physical occurrences independently, including byte-identical duplicates.
    return hashlib.sha256(f"{seed}/{ref}".encode()).digest()


def aligned_checks(raw, side, view, ref):
    """Trust only explicitly supplied check files, never fields in a demonstration."""
    if side is None:
        raise ValueError(f"checks ended before {ref}")
    evidence = checks.parse(side, decimal=True)
    if not isinstance(evidence, dict) or evidence.keys() != {"sha256", "checks"}:
        raise ValueError(f"expected sha256 and checks for {ref}")
    if evidence["sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"checks do not match bytes at {ref}")
    rules = evidence["checks"]
    if not isinstance(rules, dict) or (view is None and rules):
        raise ValueError(f"expected a checks object, empty for invalid rows at {ref}")
    if view is None:
        return {}
    result = {}
    for name, rule in rules.items():
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", name):
            raise ValueError(f"invalid check name at {ref}")
        try:
            result[name] = checks.check_final(view.final, rule)
        except ValueError as exc:
            raise ValueError(f"{name} at {ref}: {exc}") from exc
    return result


class Exposure:
    """A zero is observed data. An omitted count is unknown."""

    def __init__(self):
        self.known = Counter()
        self.tokens = Counter()

    def add(self, row):
        for field in TOKEN_FIELDS:
            if field in row:
                self.known[field] += 1
                self.tokens[field] += row[field]

    def describe(self):
        return {k: {"known_rows": self.known[k], "known_sum": self.tokens[k]} for k in TOKEN_FIELDS}


class Counts:
    """All counters use demonstrations as the unit, unless explicitly named."""

    def __init__(self):
        self.rows = self.turns = self.chars = 0
        self.reasoning_turns = self.reasoning_chars = 0
        self.tool_calls = self.calls_with_schema = 0
        self.references = defaultdict(Counter)
        self.with_checks = self.with_result = self.failed = self.unknown = 0
        self.exposure = Exposure()
        self.failed_exposure = Exposure()
        self.issues = Counter()

    def add(self, row, view, results):
        self.rows += 1
        self.turns += view.supervised_turns
        self.chars += view.target_chars
        self.reasoning_turns += view.reasoning_turns
        self.reasoning_chars += view.reasoning_chars
        self.tool_calls += view.tool_calls
        self.calls_with_schema += view.calls_with_schema
        self.exposure.add(row)
        for name, status in results.items():
            self.references[name][status] += 1
        if results:
            statuses = set(results.values())
            self.with_checks += 1
            self.with_result += bool(statuses & {"pass", "fail"})
            if "fail" in statuses:
                self.failed += 1
                self.failed_exposure.add(row)
            self.unknown += "unknown" in statuses

    def describe(self):
        return {
            "rows": self.rows,
            "assistant_turns": self.turns,
            "target_characters": self.chars,
            "reasoning_turns": self.reasoning_turns,
            "reasoning_characters": self.reasoning_chars,
            "tool_calls": self.tool_calls,
            "calls_with_schema": self.calls_with_schema,
            **self.exposure.describe(),
            "reference_coverage": {
                "any_check": self.with_checks,
                "any_pass_or_fail": self.with_result,
                "any_fail": self.failed,
                "failed_row_exposure": self.failed_exposure.describe(),
                "any_unknown": self.unknown,
                "no_checks": self.rows - self.with_checks,
            },
            "reference_checks": {
                name: {
                    **{s: stats[s] for s in ("pass", "fail", "unknown")},
                    "not_run": self.rows - sum(stats.values()),
                }
                for name, stats in self.references.items()
            },
            "issues": dict(self.issues),
        }


def initialize(db):
    # Disposable disk index. Neither text nor private reference answers go in it.
    db.executescript("""
        CREATE TABLE rows (
            rid INTEGER PRIMARY KEY, ref TEXT, held INTEGER, cell INTEGER,
            draw BLOB, scored INTEGER, stepped INTEGER, row_hash BLOB
        );
        CREATE TABLE marks (
            kind TEXT, digest BLOB, held INTEGER, rid INTEGER, target BLOB,
            PRIMARY KEY (kind, digest, held DESC, rid)
        ) WITHOUT ROWID;
        CREATE TABLE issues (
            -- A peer is a local row ID or an audit_id/ref from an earlier review.
            rid INTEGER, code TEXT, peer,
            PRIMARY KEY (rid, code)
        ) WITHOUT ROWID;
    """)


def prior_reviews(roots):
    """Match confirmed defects broadly and disputed or passed examples only in context."""
    witnesses = {}
    passes = defaultdict(set)
    history = {}
    for root in roots:
        scan = root / "scan" if (root / "scan").is_dir() else root / "packed/scan"
        report = read_report(scan / "report.json")
        identity, selected = report["audit_id"], report["review_rows"]
        decisions, revisions = load_reviews(
            sorted((root / "reviews").glob("*.jsonl")), identity, selected
        )
        if not decisions:
            raise ValueError(f"no previous review decisions in {root}")
        failed = {ref for ref, item in decisions.items() if item["verdict"] == "fail"}
        comparable = {
            ref
            for ref, decision in decisions.items()
            if decision["verdict"] != "fail" and "row_sha256" in selected[ref]
        }
        history[identity] = {
            "review_sha256": revisions,
            "reviewed": len(decisions),
            "pending": len(selected) - len(decisions),
            "failed": len(failed),
            "uncertain": sum(item["verdict"] == "uncertain" for item in decisions.values()),
        }
        for name in ("sample.jsonl", "targeted.jsonl"):
            for raw in lines(scan / name):
                item = checks.parse(raw)
                ref = item["ref"]
                if ref not in failed and ref not in comparable:
                    continue
                row = item.get("row")
                if row is None or checks.digest(row).hex() != selected[ref].get("row_sha256"):
                    raise ValueError(f"need the original verified text for {identity}/{ref}")
                keys = checks.inspect_row(row).keys
                if ref in comparable:
                    token = next(value for kind, value, _ in keys if kind == "example")
                    if decisions[ref]["verdict"] == "uncertain":
                        witnesses["uncertain", token] = f"{identity}/{ref}"
                    else:
                        passes[token].add(f"{identity}/{ref}")
                    continue
                failed.remove(ref)
                # The final supervised action may occur inside a longer new conversation.
                last = None
                for kind, token, _ in keys:
                    if kind == "final_target":
                        last = token
                    elif kind in ("example", "answer", "reasoning", "tool_call", "python_body"):
                        witnesses[kind, token] = f"{identity}/{ref}"
                if last is not None:
                    witnesses["final_target", last] = f"{identity}/{ref}"
        if failed:
            raise ValueError(f"missing original examples from {identity}")
    return witnesses, history, passes


def prior_pass_refs(db, passes, selected):
    """Join only after both draws. Keep these links out of findings and review forms."""
    matches = {}
    query = """
        SELECT r.ref FROM marks m JOIN rows r ON m.rid = r.rid
        WHERE m.kind = 'example' AND m.digest = ? AND m.held = 0
    """
    for token, peers in passes.items():
        for (ref,) in db.execute(query, (token,)):
            if ref in selected:
                matches[ref] = sorted(peers)
    return matches


def ingest(db, args, side, prior):
    strata = {}
    totals = [Counts(), Counts()]
    inputs = []
    paths = args.train + args.heldout
    for shard, path in enumerate(paths, 1):
        held = shard > len(args.train)
        fingerprint = hashlib.sha256()
        invalid = Counter()
        n = 0
        for n, raw in enumerate(lines(path), 1):
            fingerprint.update(raw)
            ref = f"{shard}:{n}"
            try:
                row = checks.parse(raw)
                view = checks.inspect_row(row, heldout=held)
            except checks.InvalidRow as exc:
                invalid[str(exc)] += 1
                view = None
                row = {}
                flags = {"invalid." + str(exc)}
            else:
                flags = view.flags
            results = {}
            if side is not None and not held:
                results = aligned_checks(raw, next(side, None), view, ref)
                for name, status in results.items():
                    if status != "pass":
                        flags.add(f"{status}.{name}")
            cell = None
            if view is not None:
                totals[held].add(row, view, results)
                if not held:
                    key = tuple(row.get(k) for k in DIMENSIONS)
                    if key not in strata:
                        strata[key] = (len(strata), Counts())
                    cell, stats = strata[key]
                    stats.add(row, view, results)
            rid = db.execute(
                "INSERT INTO rows VALUES(NULL,?,?,?,?,?,?,?)",
                (
                    ref,
                    held,
                    cell,
                    rank(args.seed, ref),
                    row.get("scored_tokens"),
                    row.get("stepped_tokens"),
                    checks.digest(row) if args.include_text and cell is not None else None,
                ),
            ).lastrowid
            db.executemany("INSERT INTO issues VALUES(?,?,NULL)", ((rid, flag) for flag in flags))
            if view is not None and prior and not held:
                for kind, token, _ in view.keys:
                    if kind == "example" and (dispute := prior.get(("uncertain", token))):
                        db.execute(
                            "INSERT INTO issues VALUES(?,?,?)", (rid, "prior_uncertain", dispute)
                        )
                    if peer := prior.get((kind, token)):
                        db.execute(
                            "INSERT OR IGNORE INTO issues VALUES(?,?,?)",
                            (rid, "prior_" + kind, peer),
                        )
            if view is not None:
                db.executemany(
                    "INSERT OR IGNORE INTO marks VALUES(?,?,?,?,?)",
                    (
                        (kind, token, held, rid, answer)
                        for kind, token, answer in view.keys
                        if args.heldout
                        or kind in ("id", "group_id", "example", "prompt", "python_body", "answer")
                    ),
                )
        if n == 0:
            raise ValueError(f"empty shard {shard}")
        inputs.append(
            {
                "shard": shard,
                "role": "heldout" if held else "train",
                "sha256": fingerprint.hexdigest(),
                "lines": n,
                "invalid": sum(invalid.values()),
                "invalid_reasons": dict(invalid),
            }
        )
    if side is not None and next(side, None) is not None:
        raise ValueError("extra lines in checks file")
    return inputs, totals, strata


def verify_inputs(inputs, path):
    """Check the full ordered roster, including any missing or extra shards."""
    manifest = checks.parse(path.read_bytes())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("inputs"), list):
        raise ValueError("expected a manifest with an inputs list")
    expected = manifest["inputs"]
    if len(expected) != len(inputs):
        raise ValueError("shard count differs from manifest")
    for actual, want in zip(inputs, expected, strict=True):
        if (
            not isinstance(want, dict)
            or type(want.get("lines")) is not int
            or any(actual[k] != want.get(k) for k in ("role", "lines", "sha256"))
        ):
            raise ValueError(f"shard {actual['shard']} differs from manifest")
    return manifest


def match(db):
    """Find witnesses with bounded memory even for a very frequent prompt."""
    ordered = db.execute("""
        SELECT kind, digest, held, rid, target FROM marks
        ORDER BY kind, digest, held DESC, rid
    """)
    insert = "INSERT OR IGNORE INTO issues VALUES(?,?,?)"
    for (kind, token), cluster in groupby(ordered, key=itemgetter(0, 1)):
        witness = first = last = first_target = alternative = None
        occurrences = 0
        for _, _, held, rid, target in cluster:
            if held:
                witness = rid
                continue
            occurrences += 1
            last = rid
            if witness is not None:
                db.execute(insert, (rid, "heldout_" + kind, witness))
                if first is None:
                    # Count every affected held-out line, even when many match
                    # one train record. Avoid materializing the Cartesian product.
                    db.execute(
                        """
                        INSERT OR IGNORE INTO issues
                        SELECT rid, ?, ? FROM marks WHERE kind=? AND digest=? AND held=1
                        """,
                        ("train_" + kind, rid, kind, token),
                    )
            if first is None:
                first, first_target = rid, target
            elif kind in ("id", "example"):
                db.execute(insert, (first, "duplicate_" + kind, rid))
                db.execute(insert, (rid, "duplicate_" + kind, first))
            elif kind == "prompt" and target != first_target:
                alternative = rid
        if (kind == "python_body" and occurrences >= 5) or (kind == "answer" and occurrences >= 10):
            # A long answer can be common even when all prompt digests differ.
            # Count distinct records, ignoring held-out copies and masked turns.
            db.execute(
                """
                INSERT OR IGNORE INTO issues
                SELECT rid, ?, CASE WHEN rid=? THEN ? ELSE ? END
                FROM marks WHERE kind=? AND digest=? AND held=0
                """,
                ("frequent_" + kind, first, last, first, kind, token),
            )
        if alternative is not None:
            # Include repeated copies of either answer, each with a different witness.
            db.execute(
                """
                INSERT OR IGNORE INTO issues
                SELECT rid, 'multiple_targets', CASE WHEN target=? THEN ? ELSE ? END
                FROM marks WHERE kind='prompt' AND digest=? AND held=0
            """,
                (first_target, alternative, first, token),
            )


def identity_coverage(db, held):
    coverage = {}
    for field in ("id", "group_id", "example"):
        count, distinct = db.execute(
            "SELECT COUNT(*), COUNT(DISTINCT digest) FROM marks WHERE kind=? AND held=?",
            (field, held),
        ).fetchone()
        coverage[field] = {"known_rows": count, "unique": distinct}
    return coverage


def select_sample(db, k):
    sample = defaultdict(list)
    if k:
        for cell, ref in db.execute("""
            SELECT cell,ref FROM rows WHERE cell IS NOT NULL ORDER BY cell, draw, rid
        """):
            if len(sample[cell]) < k:
                sample[cell].append(ref)
    return sample


def token_counts(scored, stepped):
    return {k: v for k, v in zip(TOKEN_FIELDS, (scored, stepped), strict=True) if v is not None}


def review_rows(db, sample, targeted):
    """Bind optional copies and lengths to the selected training occurrences."""
    selected = {ref for refs in sample.values() for ref in refs}
    selected.update(targeted)
    details = {}
    if selected:
        for ref, scored, stepped, row_hash in db.execute(
            "SELECT ref, scored, stepped, row_hash FROM rows WHERE cell IS NOT NULL"
        ):
            if ref in selected:
                details[ref] = token_counts(scored, stepped)
                if row_hash is not None:
                    details[ref]["row_sha256"] = row_hash.hex()
    return details


def write_findings(db, out, inputs, totals, strata, sample, examples, *, planned):
    """Record every finding but select a bounded, disjoint diagnostic queue."""
    by_cell = [stats for _, stats in strata.values()]
    sampled = {ref for refs in sample.values() for ref in refs}
    targeted = set()
    taken = Counter()
    affected = Counter(train=0, heldout=0)
    exposure = defaultdict(Exposure)
    for entry in inputs:
        entry["issues"] = Counter()
        entry["cross_split_lines"] = 0
    query = """
        SELECT r.ref,r.held,r.cell,r.scored,r.stepped,i.code,COALESCE(p.ref,i.peer)
        FROM issues i JOIN rows r ON r.rid=i.rid
        LEFT JOIN rows p ON p.rid=i.peer ORDER BY r.draw,r.rid,i.code
    """
    with (out / "findings.jsonl").open("wb") as stream:
        for (ref, held), items in groupby(db.execute(query), key=itemgetter(0, 1)):
            codes = {}
            entry = inputs[int(ref.split(":")[0]) - 1]
            for _, _, cell, scored, stepped, code, peer in items:
                codes[code] = peer
                if code.startswith("invalid."):
                    continue
                totals[held].issues[code] += 1
                entry["issues"][code] += 1
                if cell is not None:
                    by_cell[cell].issues[code] += 1
                    exposure[code].add(token_counts(scored, stepped))
                    required = planned and (
                        code.startswith("prior_")
                        or code
                        in {
                            "python_large_test_expansion",
                            "python_clock_test",
                            "unparsed_test_work",
                        }
                    )
                    if ref not in sampled and (required or taken[code] < examples):
                        taken[code] += 1
                        targeted.add(ref)
            affected["heldout" if held else "train"] += 1
            if any(code.startswith(("heldout_", "train_")) for code in codes):
                entry["cross_split_lines"] += 1
            write_line(stream, {"ref": ref, "issues": codes})
    return sorted(targeted), dict(affected), {k: v.describe() for k, v in exposure.items()}


def review_forms(args, report, out):
    """Keep random reviews blind to diagnostics. A second pass is opt-in."""
    sample = {ref for cell in report["strata"] for ref in cell["sample"]}
    targeted = set(report["targeted"])
    selected = sample | targeted
    with (out / "sample.jsonl").open("wb") as unbiased, (out / "targeted.jsonl").open("wb") as risk:

        def emit(ref, row=None):
            item = {
                "audit_id": report["audit_id"],
                "ref": ref,
                "verdict": None,
                "category": None,
                "evidence": None,
            }
            if row is not None:
                item["row"] = row
            write_line(unbiased if ref in sample else risk, item)

        if not args.include_text:
            for ref in sorted(selected):
                emit(ref)
            return
        for shard, path in enumerate(args.train, 1):
            fingerprint = hashlib.sha256()
            for n, raw in enumerate(lines(path), 1):
                fingerprint.update(raw)
                ref = f"{shard}:{n}"
                if ref in selected:
                    emit(ref, checks.parse(raw))
            if fingerprint.hexdigest() != report["inputs"][shard - 1]["sha256"]:
                raise ValueError(f"training shard {shard} changed during review export")


def scan(args):
    plan = review_plan.load(args)
    out = args.out
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    with (
        tempfile.TemporaryDirectory(dir=out) as scratch,
        closing(sqlite3.connect(Path(scratch) / "index.db")) as db,
    ):
        initialize(db)
        side_hash = hashlib.sha256()

        def side():
            for raw in lines(args.checks):
                side_hash.update(raw)
                yield raw

        prior, history, passes = prior_reviews(args.prior_review)
        inputs, totals, strata = ingest(db, args, side() if args.checks else None, prior)
        expected = verify_inputs(inputs, args.expect) if args.expect else {}
        match(db)
        sample = select_sample(db, args.per_stratum)
        additional = review_plan.supplement(db, strata, sample, plan, args.seed) if plan else []
        targeted, affected, sums = write_findings(
            db, out, inputs, totals, strata, sample, args.examples, planned=bool(plan)
        )
        if plan and "audit_id" in expected:
            # Updated diagnostics can displace earlier cases from the per-issue cap.
            previous = read_report(args.expect)
            drawn = {ref for refs in sample.values() for ref in refs}
            targeted = sorted((set(targeted) | set(previous["targeted"])) - drawn)
        report = {
            "version": VERSION,
            "label": args.label,
            "prior_reviews": history,
            "inputs": inputs,
            "checks_sha256": side_hash.hexdigest() if args.checks else None,
            "scripts": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    Path(__file__),
                    Path(checks.__file__),
                    Path(checks.signals.__file__),
                    Path(review_plan.__file__),
                )
            },
            "python": sys.version.split()[0],
            "seed": args.seed,
            "per_stratum": args.per_stratum,
            "examples_per_issue": args.examples,
            "train": totals[0].describe(),
            "heldout": totals[1].describe() if args.heldout else None,
            "train_identity": identity_coverage(db, False),
            "heldout_identity": identity_coverage(db, True) if args.heldout else None,
            "flagged_lines": dict(affected),
            "train_issue_exposure": dict(sums),
            "strata": [
                {
                    **dict(zip(DIMENSIONS, key, strict=True)),
                    **stats.describe(),
                    "sample": sample[idx],
                }
                for key, (idx, stats) in strata.items()
            ],
            "targeted": targeted,
            "review_rows": review_rows(db, sample, targeted),
        }
        if plan:
            report.update(review_plan=plan, supplemental=additional)
        if passes:
            report["prior_pass_refs"] = prior_pass_refs(db, passes, report["review_rows"])
    report["audit_id"] = checks.digest(report).hex()
    review_forms(args, report, out)
    # This is the completion marker. Never reuse a directory from a failed attempt.
    temporary = out / "report.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    temporary.rename(out / "report.json")
    invalid = sum(i["invalid"] for i in inputs)
    print(
        f"{totals[0].rows} readable train rows, {invalid} invalid input lines, "
        f"{sum(map(len, sample.values()))} sampled, {len(targeted)} targeted. See {out / 'report.json'}"
    )
    return int(invalid > 0 or any(s["fail"] for s in totals[0].references.values()))


def load_reviews(paths, audit_id, selected):
    reviews = {}
    revisions = []
    seen = set()
    for path in paths:
        fingerprint = hashlib.sha256()
        for n, raw in enumerate(lines(path), 1):
            fingerprint.update(raw)
            item = checks.parse(raw)
            if not isinstance(item, dict) or item.get("audit_id") != audit_id:
                raise ValueError(f"foreign audit at review line {n}")
            ref = item.get("ref")
            if not isinstance(ref, str) or ref not in selected or ref in seen:
                raise ValueError(f"unknown or duplicate ref at review line {n}")
            seen.add(ref)
            if audit_id is None and "row" not in item:
                raise ValueError(f"supplemental decision needs the original record at {ref}")
            if "row" in item and checks.digest(item["row"]).hex() != selected[ref].get(
                "row_sha256"
            ):
                raise ValueError(f"review content differs from the scan at {ref}")
            verdict = item["verdict"]
            if verdict is None:
                if item.get("category") or item.get("evidence"):
                    raise ValueError(f"missing verdict at {ref}")
                continue
            if verdict not in ("pass", "fail", "uncertain"):
                raise ValueError(f"invalid verdict at {ref}")
            evidence = item.get("evidence")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"missing evidence at {ref}")
            category = item.get("category")
            if verdict != "pass" and (
                not isinstance(category, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", category)
            ):
                raise ValueError(f"provide a short category code at {ref}")
            reviews[ref] = {
                "verdict": verdict,
                "category": category if verdict != "pass" else None,
                "evidence": evidence,
            }
        revisions.append(fingerprint.hexdigest())
    return reviews, revisions


def decisions(refs, reviews, rows) -> dict[str, Any]:
    outcomes = Counter()
    categories = defaultdict(Counter)
    exposure = defaultdict(Exposure)
    for ref in refs:
        item = reviews.get(ref, {})
        verdict = item.get("verdict", "pending")
        category = item.get("category")
        outcomes[verdict] += 1
        exposure[verdict].add(rows[ref])
        if verdict in ("fail", "uncertain"):
            categories[verdict][category] += 1
    return {
        "selected": len(refs),
        **{key: outcomes[key] for key in ("pass", "fail", "uncertain", "pending")},
        "categories": dict(categories),
        "exposure_by_verdict": {k: v.describe() for k, v in exposure.items()},
    }


def estimate(strata):
    """Stratified row prevalence, allowing unresolved cases to go either way."""
    total = sum(s["rows"] for s in strata)
    if not total or any(s["selected"] == 0 for s in strata):
        return None
    lower = upper = squares = 0.0
    for s in strata:
        weight = s["rows"] / total
        n = s["selected"]
        lower += weight * s["fail"] / n
        upper += weight * (n - s["pass"]) / n
        if n < s["rows"]:
            squares += weight * weight / n
    # Two one-sided Hoeffding bounds with 0.025 in each tail. A census has no
    # sampling error. Also intersect with the deterministic known-count bounds.
    radius = math.sqrt(math.log(40) * squares / 2)
    known_bad = sum(s["fail"] for s in strata)
    known_good = sum(s["pass"] for s in strata)
    if not squares:
        lower, upper = known_bad / total, (total - known_good) / total
    return {
        "population_rows": total,
        "defect_rate": lower
        if all(not s["uncertain"] and not s["pending"] for s in strata)
        else None,
        "unresolved_range": [lower, upper],
        "confidence_95": [
            max(known_bad / total, lower - radius),
            min((total - known_good) / total, upper + radius),
        ],
    }


def estimate_token_share(strata, field):
    """Within each cell weight sampled rows by length, then weight cells by known totals."""
    total = sum(s[field]["known_sum"] for s in strata)
    if not total or any(s[field]["known_rows"] != s["rows"] for s in strata):
        return None
    lower = upper = 0.0
    for s in strata:
        size = s[field]["known_sum"]
        if not size:
            continue
        by_verdict = {
            verdict: exposure[field]["known_sum"]
            for verdict, exposure in s["exposure_by_verdict"].items()
        }
        observed = sum(by_verdict.values())
        if not observed or s["pending"]:
            return None
        failed = by_verdict.get("fail", 0)
        lower += size * failed / observed
        upper += size * (failed + by_verdict.get("uncertain", 0)) / observed
    return [lower / total, upper / total]


def read_report(path):
    report = checks.parse(path.read_bytes())
    if not isinstance(report, dict):
        raise ValueError("expected report.json")
    audit_id = report.pop("audit_id")
    if report["version"] != VERSION or checks.digest(report).hex() != audit_id:
        raise ValueError("modified or incompatible report")
    report["audit_id"] = audit_id
    return report


def summarize(args):
    report = read_report(args.report)
    audit_id = report["audit_id"]
    sampled = [ref for cell in report["strata"] for ref in cell["sample"]]
    targeted = report["targeted"]
    rows = report["review_rows"]
    reviews, revisions = load_reviews(args.reviews, audit_id, rows)
    strata = [
        {
            **{key: cell[key] for key in (*DIMENSIONS, "rows", *TOKEN_FIELDS)},
            **decisions(cell["sample"], reviews, rows),
        }
        for cell in report["strata"]
    ]
    overall = decisions(sampled, reviews, rows)
    summary = {
        "audit_id": audit_id,
        "rubric": args.rubric,
        "review_sha256": revisions,
        "excluded_invalid_train_lines": sum(
            i["invalid"] for i in report["inputs"] if i["role"] == "train"
        ),
        "sample": overall,
        "estimate_for_readable_train_rows": estimate(strata),
        "estimated_token_share_on_failed_rows": {
            field: estimate_token_share(strata, field) for field in TOKEN_FIELDS
        },
        "strata": strata,
        "targeted_only": decisions(targeted, reviews, rows),
    }
    limits = review_plan.assess(report.get("review_plan", {}), summary)
    if limits:
        summary["limits"] = limits
    bounds = summary["estimated_token_share_on_failed_rows"]["scored_tokens"]
    if report.get("review_plan") and bounds:
        summary["token_risk"] = review_plan.token_risk(report, reviews, bounds[0])
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return int(
        not sampled
        or overall["pending"] > 0
        or overall["uncertain"] > 0
        or any(x["status"] != "within" for x in limits.values())
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    scan_cmd = commands.add_parser(
        "scan", help="scan local training shards and prepare review forms"
    )
    scan_cmd.set_defaults(run=scan)
    review_plan.options(scan_cmd)
    scan_cmd.add_argument(
        "train", nargs="+", type=Path, help="JSONL or JSONL.gz, one demonstration per line"
    )
    scan_cmd.add_argument(
        "--heldout", nargs="+", default=[], type=Path, help="separate evaluation shards"
    )
    scan_cmd.add_argument(
        "--checks", type=Path, help="aligned, independent evidence for each training line"
    )
    scan_cmd.add_argument(
        "--expect",
        type=Path,
        help="verify ordered shard roles, line counts and SHA-256 against a manifest or prior report",
    )
    scan_cmd.add_argument("--out", required=True, type=Path, help="new private output directory")
    scan_cmd.add_argument(
        "--label", default="", help="safe corpus build, population and adapter revision"
    )
    scan_cmd.add_argument(
        "--prior-review", type=Path, action="append", default=[], help="previous project review"
    )
    scan_cmd.add_argument("--seed", type=int, default=42)
    scan_cmd.add_argument(
        "--per-stratum", type=int, default=20, help="random rows per stratum (default 20)"
    )
    scan_cmd.add_argument(
        "--examples", type=int, default=2, help="additional examples per issue (default 2)"
    )
    scan_cmd.add_argument(
        "--include-text", action="store_true", help="copy selected training rows into review forms"
    )
    review_cmd = commands.add_parser(
        "summarize", help="aggregate adjudicated reviews and show gaps"
    )
    review_cmd.set_defaults(run=summarize)
    review_cmd.add_argument("report", type=Path, help="unaltered report.json from scan")
    review_cmd.add_argument(
        "reviews", nargs="+", type=Path, help="completed or partial JSONL forms"
    )
    review_cmd.add_argument("--rubric", required=True, help="review protocol and reviewer revision")
    args = parser.parse_args(argv)
    if args.run == scan and (args.per_stratum < 0 or args.examples < 0):
        parser.error("sample sizes must be nonnegative")
    try:
        return args.run(args)
    except (OSError, EOFError, ValueError, KeyError, sqlite3.Error, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
