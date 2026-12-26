"""Fingerprint a local ARO v5 bundle and reconcile build and schedule separately."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(obj):
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    )


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def stable(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def inventory(root):
    return {
        p.relative_to(root).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@dataclass(frozen=True)
class Bundle:
    data: Path
    build: Path

    @classmethod
    def locate(cls, path):
        root = path.resolve(strict=True)
        builds = [
            p.parent for p in root.glob("*/manifest.json") if (p.parent / "sft_L2048").is_dir()
        ]
        require(len(builds) == 1, "expected one L2048 build in the bundle")
        return cls(root, builds[0])

    @property
    def shard(self):
        return self.build / "sft_L2048"

    @property
    def manifest(self):
        return load(self.build / "manifest.json")

    def tokenizer(self):
        from aro.data.scaling_corpus import load_verified_tokenizer

        return load_verified_tokenizer(
            self.data / "tokenizer.json", expected_sha256=self.manifest["tokenizer_sha256"]
        )


PANEL_FILES = ("dev_capability.jsonl", "final_capability.jsonl")


def verify_panel_pins(receipt, data, total_records):
    """Historical recipes may omit the panels. A declared pair must be complete."""
    pins = receipt["public_contamination"].get("capability_panel_sha256", {})
    require(isinstance(pins, dict), "invalid capability panel pins")
    if pins:
        require(set(pins) == set(PANEL_FILES), "expected both capability panels")
        for name in PANEL_FILES:
            path = data / "b01_eval" / name
            require(path.is_file() and sha(path) == pins[name], f"capability panel {name}")
        require(len(set(pins.values())) == 2, "duplicate capability panels")
        check = receipt["decoded_shard_public_clearance"]
        require(
            check.get("hits") == 0 and check.get("checked_sft_records") == total_records,
            "incomplete capability clearance",
        )
    return pins


def test_coverage(receipt, source_rows, source_tokens):
    """An execution claim must agree with packed rows and tokens, including the unscheduled tail."""
    verified = {}
    for name, entry in receipt.get("quarantine", {}).items():
        if "tested_rows" not in entry and "tested_scored_tokens" not in entry:
            continue
        n, tokens = entry.get("tested_rows"), entry.get("tested_scored_tokens")
        require(
            type(n) is int
            and n == entry.get("accepted") == source_rows.get(name, 0)
            and type(tokens) is int
            and tokens == entry.get("scored_tokens") == source_tokens.get(name, 0),
            f"code test coverage disagrees with packed rows or tokens for {name}",
        )
        counts = {"rows": n, "scored_tokens": tokens}
        fields = (
            "prompt_tested_rows",
            "prompt_assertions",
            "distinct_solutions",
            "max_solution_repeats",
        )
        if any(k in entry for k in fields):
            require(all(type(entry.get(k)) is int for k in fields), "invalid prompt-test counts")
            samples, assertions, distinct, most = (entry[k] for k in fields)
            require(
                0 <= samples <= n
                and samples <= assertions
                and bool(samples) == bool(assertions)
                and 1 <= most <= n
                and distinct + most - 1 <= n <= distinct * most,
                "impossible prompt-test or repetition counts",
            )
            counts.update({k: entry[k] for k in fields})
        verified[name] = counts
    return verified


def reconcile(meta, manifest, receipt):
    """Compare the scheduled prefix at every update, including the final full update."""
    b = manifest["buckets"]["2048"]
    schedule = receipt["scheduled_prefix"]
    steps = schedule["total_steps"]
    require(type(steps) is int and steps > 0, "invalid schedule length")
    batch, rem = divmod(schedule["total_packed_positions"], steps * 2048)
    prefix = batch * steps
    require(not rem and 0 < batch and prefix <= b["num_windows"], "invalid scheduled prefix")
    updates = [0] * steps
    domain, source, source_rows = Counter(), Counter(), Counter()
    sd, ss = Counter(), Counter()
    positions = scheduled = windows = 0
    for w, info in enumerate(meta):
        windows += 1
        counts = info["record_scored_tokens"]
        require(sum(counts) == info["scored_tokens"], f"mask total at window {w}")
        positions += info["used_positions"]
        require(len(info["record_ids"]) == len(counts), f"record count at window {w}")
        for d, s, n in zip(info["domains"], info["sources"], counts, strict=True):
            source[s] += n
            domain[d] += n
            source_rows[s] += 1
            if w < prefix:
                sd[d] += n
                ss[s] += n
                scheduled += 1
                updates[w // batch] += n
    require(updates == schedule["update_scored_tokens"], "per-update scored tokens")
    require(
        domain == manifest["domain_scored_tokens"]
        and source == manifest["scored_tokens_by_source"],
        "build domain or source totals",
    )
    require(
        sd == schedule["domain_scored_tokens"] and ss == schedule["source_scored_tokens"],
        "scheduled domain or source totals",
    )
    require(sum(updates) == schedule["total_scored_tokens"], "scheduled token total")
    require(
        sum(source.values()) == b["scored_tokens"] == receipt["sft_scored_tokens_actual"],
        "build token total",
    )
    require(
        sum(source_rows.values()) == manifest["total_records"]
        and windows == b["num_windows"]
        and positions == b["used_positions"],
        "build rows, windows or occupied positions",
    )
    return {
        "source_rows": source_rows,
        "reported_test_coverage": test_coverage(receipt, source_rows, source),
        "scheduled_windows": prefix,
        "scheduled_records": scheduled,
        "scheduled_scored": sum(updates),
        "scheduled_steps": steps,
        "scheduled_windows_per_update": batch,
        "total_windows": windows,
        "total_records": sum(source_rows.values()),
        "total_scored": sum(source.values()),
        "total_used": positions,
    }


def checked_release(build):
    """Check recorded identities against the actual files without importing the trainer."""
    receipt = load(build / "build_receipt.json")
    manifest = load(build / "manifest.json")
    complete = load(build / "COMPLETE.json")
    require(set(manifest["buckets"]) == {"2048"}, "only a single L2048 bucket is supported")
    require(complete["build_id"] == manifest["build_id"] == receipt["build_id"], "build identity")
    require(receipt["manifest_digest"] == stable(manifest), "receipt manifest digest")
    require(manifest["tokenizer_sha256"] == receipt["tokenizer_sha256"], "tokenizer identity")
    for stem, suffix in [("ids", "bin"), ("mask", "bin"), ("meta", "jsonl")]:
        expected = manifest["buckets"]["2048"][stem + "_sha256"]
        require(
            sha(build / "sft_L2048" / f"{stem}.{suffix}") == expected, f"shard digest for {stem}"
        )
    require(sha(build / "manifest.json") == complete["manifest_sha256"], "completion marker")
    if "build_receipt_sha256" in complete:
        require(
            sha(build / "build_receipt.json") == complete["build_receipt_sha256"], "receipt digest"
        )
    return manifest, receipt


def verify(bundle):
    import numpy as np
    from aro.data.benchmark_registry import load_verified_posttrain_suite
    from aro.data.posttrain_data import verify_build_with_sha, verify_exclusion_payload
    from aro.data.scaling_corpus import token_utf8_byte_lengths

    build = bundle.build
    data = bundle.data
    manifest, receipt = checked_release(build)
    require(manifest["is_fixture"] is False and receipt["is_fixture"] is False, "fixture build")
    official, manifest_sha = verify_build_with_sha(build)
    require(manifest_sha == sha(build / "manifest.json"), "completion marker")
    x = load(build / "eval_exclusions.json")
    fps = verify_exclusion_payload(x, official)
    require(len(fps) == x["count"], "unique exclusion count")
    lengths = np.array(token_utf8_byte_lengths(bundle.tokenizer()), dtype="<u2")
    require(
        lengths.tobytes() == (data / "token_byte_lengths.bin").read_bytes(),
        "tokenizer byte lengths",
    )
    suites = {}
    expected_suites = receipt["public_contamination"]["suites"]
    for folder in ("public_base_eval", "public_posttrain_eval"):
        for path in sorted((data / folder).glob("*.json")):
            value = load(path)
            items = value["items"]
            require(path.stem not in suites, "duplicate suite name")
            require(value["sha256"] == stable(items), f"suite digest for {path.stem}")
            if folder == "public_posttrain_eval":
                pinned = expected_suites[path.stem]
                verified, identity = load_verified_posttrain_suite(path.parent, path.stem)
                require(
                    value["sha256"] == identity == pinned["sha256"]
                    and len(verified) == len(items) == value["count"] == pinned["count"],
                    f"pinned suite {path.stem}",
                )
            suites[path.stem] = len(items)
    missing = sorted(
        k for k in expected_suites if not (data / "public_posttrain_eval" / f"{k}.json").is_file()
    )
    require(not missing, f"missing build-pinned suites {missing}")
    pg = data / "b01_eval" / "pg19_eval.json"
    if pg.exists():
        require(load(pg)["tokenizer_sha256"] == manifest["tokenizer_sha256"], "PG19 tokenizer")
    optional = [
        "b01_eval/dev.bin",
        "b01_eval/final.bin",
        "b01_eval/dev_capability.jsonl",
        "b01_eval/final_capability.jsonl",
        "b01_eval/long_docs.json",
        "b01_eval/pg19_eval.json",
    ]
    optional.extend(
        f"public_base_eval/{name}.json"
        for name in (
            "arc_challenge",
            "arc_easy",
            "boolq",
            "hellaswag",
            "lambada_openai",
            "piqa",
            "sciq",
            "wikitext103",
            "winogrande",
        )
    )
    return dict(
        build_id=manifest["build_id"],
        manifest=manifest_sha,
        data_config_sha256=receipt.get("data_config_sha256"),
        sft_build_policy=receipt.get("sft_build_policy"),
        capability_panel_sha256=verify_panel_pins(receipt, data, manifest["total_records"]),
        exclusion_fingerprints=len(fps),
        tokenizer_entries=len(lengths),
        public_rows=suites,
        absent_optional_splits=[name for name in optional if not (data / name).is_file()],
        **reconcile(rows(bundle.shard / "meta.jsonl"), manifest, receipt),
    )
