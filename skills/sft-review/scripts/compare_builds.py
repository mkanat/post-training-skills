"""Compare ordered SFT inputs across scans or two independent packed releases."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import audit_corpus, audit_project, project_inputs, sft_checks
else:
    import audit_corpus
    import audit_project
    import project_inputs
    import sft_checks


def snapshot(root):
    if (root / "project.json").is_file():
        project = sft_checks.parse((root / "project.json").read_bytes())
        _, report = audit_project.verify(root, project)
        return {
            f"{item['role']}/{item['shard']}": (item["lines"], item["sha256"])
            for item in report["inputs"]
        }
    if not (root / "manifest.json").is_file():
        raise ValueError(f"Expected a project audit directory or a packed release at {root}")
    if TYPE_CHECKING or __package__:
        from .aro_v5 import bundle
    else:
        from aro_v5 import bundle

    manifest, receipt = bundle.checked_release(root)
    bucket = manifest["buckets"]["2048"]
    return {
        "tokenizer": manifest["tokenizer_sha256"],
        "seed": manifest["seed"],
        "recipe": receipt["data_config_sha256"],
        "policy": receipt.get("sft_build_policy"),
        "sources": receipt["source_revisions"],
        "ids": bucket["ids_sha256"],
        "mask": bucket["mask_sha256"],
        "metadata": bucket["meta_sha256"],
        "exclusions": bundle.sha(root / "eval_exclusions.json"),
        "schedule": receipt["scheduled_prefix"],
    }


def roster(root):
    return Counter(
        record_id
        for raw in audit_corpus.lines(root / "sft_L2048/meta.jsonl")
        for record_id in json.loads(raw)["record_ids"]
    )


def compare(first, second):
    before, after = snapshot(first), snapshot(second)
    if ("metadata" in before) != ("metadata" in after):
        raise ValueError("use two scans or two releases")
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    result: dict[str, Any] = {"changed": changed}
    if "metadata" in changed:
        left, right = roster(first), roster(second)
        for label, delta in (("removed", left - right), ("added", right - left)):
            result[label] = {"records": delta.total(), "examples": delta.most_common(5)}
    return result


def admissions(path):
    """Normalize a dry run's verification decisions, ignoring worker order and elapsed time."""
    records = {}
    unresolved = set()
    for n, raw in enumerate(audit_corpus.lines(path), 1):
        item = sft_checks.parse(raw)
        rid = item["row_id"]
        if not isinstance(rid, str) or not rid or rid in records:
            raise ValueError(f"missing or repeated row ID at line {n}")
        program, suite = item["program_sha256"], item["tests_sha256"]
        if not all(re.fullmatch(r"[a-f0-9]{64}", h) for h in (program, suite)):
            raise ValueError(f"invalid program or test digest at line {n}")
        reasons = item["seed_reasons"]
        seeds = item["seeds"]
        if (
            not isinstance(reasons, dict)
            or not seeds
            or not all(type(seed) is int for seed in seeds)
            or len(seeds) != len(reasons)
            or set(map(str, seeds)) != reasons.keys()
        ):
            raise ValueError(f"incomplete per-seed outcomes at line {n}")
        verdict, accepted = item["verdict"], item["accepted"]
        if type(accepted) is not bool or (verdict is not None and type(verdict) is not bool):
            raise ValueError(f"invalid verification or admission at line {n}")
        statuses = set(reasons.values())
        if (
            not statuses <= {"pass", "test_fail"}
            or verdict is None
            or verdict != (statuses == {"pass"})
            or (accepted and not verdict)
        ):
            unresolved.add(rid)
        records[rid] = (program, suite, sorted(reasons.items()), verdict, accepted)
    if not records:
        raise ValueError("expected nonempty pilot receipts")
    return records, unresolved


def compare_admissions(first, second):
    if first.samefile(second):
        raise ValueError("supply receipts from independent runs")
    left, bad_left = admissions(first)
    right, bad_right = admissions(second)
    ids = left.keys() | right.keys()
    changed = sorted(k for k in ids if left.get(k) != right.get(k))
    unresolved = sorted(bad_left | bad_right)
    return {
        "rows": len(ids),
        "changed": len(changed),
        "unresolved": len(unresolved),
        "changed_examples": changed[:10],
        "unresolved_examples": unresolved[:10],
        "inputs": [project_inputs.sha(first), project_inputs.sha(second)],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("second", type=Path)
    cli.add_argument(
        "--admissions", action="store_true", help="compare two uncached JSONL verification pilots"
    )
    args = cli.parse_args()
    try:
        result = (compare_admissions if args.admissions else compare)(args.first, args.second)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return int(bool(result["changed"] or result.get("unresolved")))


if __name__ == "__main__":
    raise SystemExit(main())
