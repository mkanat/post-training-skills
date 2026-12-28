#!/usr/bin/env python3
"""Blind a private challenge set and measure reviewer errors before scaling a screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import audit_corpus as audit
else:
    import audit_corpus as audit

LABELS = ("pass", "fail", "uncertain")
VISIBLE = {
    "messages",
    "prompt",
    "completion",
    "instruction",
    "input",
    "output",
    "answer",
    "response",
    "tools",
    "system",
}
MESSAGE_FIELDS = {
    "role",
    "name",
    "content",
    "reasoning",
    "tools",
    "tool_calls",
    "tool_call_id",
    "weight",
}


def reference(path):
    """The reviewer receives only the coordinator's explicitly selected visible fields."""
    cases = {}
    seen = set()
    fingerprint = hashlib.sha256()
    for n, raw in enumerate(audit.lines(path), 1):
        fingerprint.update(raw)
        item = audit.checks.parse(raw)
        if not isinstance(item, dict) or set(item) != {"case", "family", "verdict", "row"}:
            raise ValueError(f"expected case, family, verdict and row on line {n}")
        row = item["row"]
        if (
            not all(
                isinstance(item[k], str) and re.fullmatch(r"[\w.-]{1,128}", item[k])
                for k in ("case", "family")
            )
            or item["case"] in cases
            or item["verdict"] not in LABELS
            or not isinstance(row, dict)
            or not row
            or row.keys() - VISIBLE
        ):
            raise ValueError(f"invalid or duplicate control, label or visible fields on line {n}")
        if not audit.checks.inspect_row(row).supervised_turns or any(
            message.keys() - MESSAGE_FIELDS for message in row.get("messages", [])
        ):
            raise ValueError(f"missing target or unknown message fields on line {n}")
        digest = audit.checks.digest(row).hex()
        if digest in seen:
            raise ValueError(f"repeated control on line {n}")
        seen.add(digest)
        cases[item["case"]] = item
    if {"pass", "fail"} - {c["verdict"] for c in cases.values()}:
        raise ValueError("need both established defects and clean controls")
    return fingerprint.hexdigest(), cases


def roster(digest, cases, seed, reader):
    if not re.fullmatch(r"[\w.-]{1,80}", reader):
        raise ValueError("invalid reader name")
    identity = audit.checks.digest(["calibration-v1", digest, seed, reader]).hex()
    ordered = sorted(cases, key=lambda name: audit.checks.digest([identity, name]))
    return identity, {f"1:{n}": cases[name] for n, name in enumerate(ordered, 1)}


def panel(args):
    """Check exact rendered content even if case IDs or references have changed."""
    digest, cases = reference(args.key)
    rows = {audit.checks.digest(c["row"]) for c in cases.values()}
    prior = []
    for path in args.exclude_key:
        earlier, seen = reference(path)
        if any(audit.checks.digest(c["row"]) in rows for c in seen.values()):
            raise ValueError("control already used on an excluded panel")
        prior.append(earlier)
    return digest, cases, prior


def prepare(args):
    digest, cases, _ = panel(args)
    identity, table = roster(digest, cases, args.seed, args.reader)
    if args.out.suffix == ".gz":
        raise ValueError("use an uncompressed form")
    with open(args.out, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        for ref, case in table.items():
            audit.write_line(
                stream,
                {
                    "audit_id": identity,
                    "ref": ref,
                    "row": case["row"],
                    "verdict": None,
                    "category": None,
                    "evidence": None,
                },
            )
    print(f"Wrote {len(table)} blind controls to {args.out}")


def summary(cases, readers):
    """A concern by any reader withholds a record in the simulated screen."""
    counts = Counter({v: 0 for v in LABELS})
    matrix = {name: {v: Counter() for v in LABELS} for name in readers}
    escapes, withheld, unsafe, shared_false_alarms = [], [], [], []
    for key, case in cases.items():
        truth = case["verdict"]
        counts[truth] += 1
        votes = []
        for reader, answers in readers.items():
            vote = answers[key]
            matrix[reader][truth][vote] += 1
            votes.append(vote)
        if truth == "pass" and any(v != "pass" for v in votes):
            withheld.append(key)
            if all(v == "fail" for v in votes):
                shared_false_alarms.append(key)
        if all(v == "pass" for v in votes):
            if truth == "fail":
                escapes.append(key)
            if truth == "uncertain":
                unsafe.append(key)
    return {
        "reference_counts": counts,
        "reference_by_vote": matrix,
        "defects_accepted": escapes,
        "clean_withheld": withheld,
        "clean_unanimously_failed": shared_false_alarms,
        "ambiguous_accepted": unsafe,
    }


def score(args):
    digest, cases, prior = panel(args)
    readers, receipts = {}, {}
    for reader, filename in args.votes:
        if reader in readers:
            raise ValueError("duplicate reader")
        identity, table = roster(digest, cases, args.seed, reader)
        selected = {
            ref: {"row_sha256": audit.checks.digest(c["row"]).hex()} for ref, c in table.items()
        }
        votes, hashes = audit.load_reviews([Path(filename)], identity, selected)
        if votes.keys() != selected.keys():
            raise ValueError(f"incomplete blind ballot for {reader}")
        receipts[reader] = {
            "audit_id": identity,
            "votes_sha256": hashes[0],
            "differences": [
                {
                    "case": c["case"],
                    "ref": ref,
                    "expected": c["verdict"],
                    "actual": votes[ref]["verdict"],
                }
                for ref, c in table.items()
                if c["verdict"] != votes[ref]["verdict"]
            ],
        }
        readers[reader] = {table[ref]["case"]: vote["verdict"] for ref, vote in votes.items()}
    result = {
        "key_sha256": digest,
        "excluded_key_sha256": prior,
        "seed": args.seed,
        "readers": receipts,
        "case_votes": {
            k: {
                "row_sha256": audit.checks.digest(c["row"]).hex(),
                "reference": c["verdict"],
                "votes": {name: answers[k] for name, answers in readers.items()},
            }
            for k, c in cases.items()
        },
        "overall": summary(cases, readers),
        "families": {
            family: summary({k: c for k, c in cases.items() if c["family"] == family}, readers)
            for family in sorted({c["family"] for c in cases.values()})
        },
    }
    print(json.dumps(result, sort_keys=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    make = commands.add_parser("prepare", help="create one blind form per independent reader")
    make.set_defaults(run=prepare)
    make.add_argument("--reader", required=True)
    make.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("score", help="compare complete ballots against frozen labels")
    evaluate.set_defaults(run=score)
    evaluate.add_argument(
        "--votes", nargs=2, action="append", metavar=("READER", "FILE"), required=True
    )
    for command in (make, evaluate):
        command.add_argument("key", type=Path)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument(
            "--exclude-key", type=Path, action="append", default=[],
            help="reject repeated rendered controls from this previous key (repeatable)",
        )
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, EOFError, ValueError, KeyError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
