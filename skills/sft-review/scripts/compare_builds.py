"""Compare ordered SFT inputs across scans or two independent packed releases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import audit_project
    from .aro_v5 import bundle
else:
    import audit_project
    from aro_v5 import bundle


def snapshot(root):
    if (root / "project.json").is_file():
        _, report = audit_project.verify(root, bundle.load(root / "project.json"))
        return {
            f"{item['role']}/{item['shard']}": (item["lines"], item["sha256"])
            for item in report["inputs"]
        }
    if not (root / "manifest.json").is_file():
        raise ValueError(f"Expected a project audit directory or a packed release at {root}")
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
        for window in bundle.rows(root / "sft_L2048/meta.jsonl")
        for record_id in window["record_ids"]
    )


def compare(first, second):
    before, after = snapshot(first), snapshot(second)
    bundle.require(("metadata" in before) == ("metadata" in after), "use two scans or two releases")
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    result: dict[str, Any] = {"changed": changed}
    if "metadata" in changed:
        left, right = roster(first), roster(second)
        for label, delta in (("removed", left - right), ("added", right - left)):
            result[label] = {"records": delta.total(), "examples": delta.most_common(5)}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("second", type=Path)
    args = cli.parse_args()
    try:
        result = compare(args.first, args.second)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return int(bool(result["changed"]))


if __name__ == "__main__":
    raise SystemExit(main())
