"""Check exact supervision overlap directly on wire IDs and evaluation masks."""

from __future__ import annotations

import hashlib
import re
import struct
import subprocess
import tempfile
from array import array
from collections import Counter, defaultdict
from pathlib import Path

from .bundle import pack, require, rows


def keys(ids, header):
    """Yield (kind, digest) and end-exclusive action offsets, relative to the body."""
    raw = ids.tobytes()

    def fingerprint(lo, hi):
        return hashlib.sha256(raw[lo * 2 : hi * 2]).digest()

    yield ("full", fingerprint(0, len(ids))), 0, len(ids)
    pos = 0
    first = True
    while pos < len(ids):
        require(ids[pos] == 1, "wire turn start")
        end = ids.index(2, pos) + 1
        start = pos + len(header)
        if ids[pos:start] == header:
            joint = fingerprint(0, end)
            prompt = fingerprint(0, start)
            yield ("prefix", prompt), start, end
            yield ("joint", joint), start, end
            if first:
                yield ("first_joint", joint), start, end
            if end - 1 - start >= 32:
                yield ("long_action", fingerprint(start, end)), start, end
            if end == len(ids):
                yield ("last_prefix", prompt), start, end
            first = False
        if end == len(ids):
            break
        pos = ids.index(1, end)


def training(bundle):
    n = 0
    with (bundle.shard / "ids.bin").open("rb") as f:
        for w, meta in enumerate(rows(bundle.shard / "meta.jsonl")):
            seq = array("H", f.read(4098))
            require(len(seq) == 2049 and seq[0] == 0, "truncated training window")
            pos = 1
            for j, scored in enumerate(meta["record_scored_tokens"]):
                n += 1
                end = seq.index(0, pos)
                yield n, w, j, scored, seq[pos:end]
                pos = end + 1
        require(not f.read(1), "trailing training data")


def panel(bundle, held, header, max_context):
    lookup = defaultdict(list)
    info = {}
    counts = defaultdict(Counter)
    for entry in held:
        path = bundle.data / entry["path"]
        if not path.name.endswith("_capability.jsonl"):
            continue
        for line, doc in enumerate(rows(path), 1):
            ref = entry["shard"], line
            ids = array("H", doc["body_ids"])
            source, kind = doc["source"], doc["kind"]
            pay = doc["assistant_payload_mask"]
            scorable = len(ids) + 1 <= max_context
            stats = counts[path.stem]
            if scorable:
                for name in ("all", kind, source + "." + kind):
                    stats[name + ".rows"] += 1
                    stats[name + ".tokens"] += sum(pay)
            else:
                stats["over_context"] += 1
            if kind == "fim_psm":
                continue
            details = {
                "split": path.stem,
                "source": source,
                "kind": kind,
                "scorable": scorable,
                "held_payload": sum(pay),
                "held_body_length": len(ids),
            }
            for key, start, end in keys(ids, header):
                lookup[key].append(ref)
                if key[0] == "first_joint":
                    details["first_payload"] = sum(pay[start:end])
                if key[0] == "joint" and end == len(ids):
                    lookup[("final_target", key[1])].append(ref)
            info[ref] = details
    return lookup, info, counts


def compare(bundle, held, verified, out, max_context):
    header = array("H", bundle.manifest["assistant_header_ids"])
    lookup, info, panels = panel(bundle, held, header, max_context)
    if not info:
        return None
    matches = defaultdict(dict)
    train = defaultdict(Counter)
    exposure = defaultdict(Counter)
    n = 0
    for n, w, j, scored, seq in training(bundle):
        seen = set()
        for key, _start, _end in keys(seq, header):
            labels = ["joint", "final_target"] if key[0] == "joint" else [key[0]]
            for label in labels:
                for ref in lookup.get((label, key[1]), ()):
                    seen.add((info[ref]["split"], label))
                    if label not in matches[ref]:
                        matches[ref][label] = {
                            "ref": f"1:{n}",
                            "window": w,
                            "index": j,
                            "scheduled": w < verified["scheduled_windows"],
                        }
        for split, label in seen:
            train[split][label] += 1
            exposure[split][label] += scored
    require(n == verified["total_records"], "wire training row count")
    affected = defaultdict(Counter)
    bysource = defaultdict(lambda: defaultdict(Counter))
    with (out / "wire_witnesses.jsonl").open("xb") as stream:
        for (shard, line), hits in sorted(matches.items()):
            meta = info[shard, line]
            split, source = meta["split"], meta["source"]
            for label in hits:
                affected[split][label] += 1
                bysource[split][label][source] += 1
                if label in ("first_joint", "final_target") and meta["scorable"]:
                    stats = panels[split]
                    name = source + "." + meta["kind"] + "." + label
                    stats[name + ".rows"] += 1
                    stats[name + ".scheduled_rows"] += int(hits[label]["scheduled"])
                    field = "held_payload" if label == "final_target" else "first_payload"
                    stats[name + ".tokens"] += meta[field]
            stream.write(pack(dict(ref=f"{shard}:{line}", **meta, matches=hits)))
    return {
        "held": affected,
        "train": train,
        "train_scored": exposure,
        "by_held_source": bysource,
        "max_context": max_context,
        "panels": panels,
    }


def read_hits(path):
    with path.open(encoding="ascii") as stream:
        for line in stream:
            n, shard, item, field, i, j, length = map(int, line.split())
            require(length >= 48 and min(n, item) > 0 and min(i, j) >= 0, "invalid span witness")
            yield n, shard, item, field, i, j, length


def spans(bundle, out, fields, held, compiler, decoder):
    """Compile the bundled matcher in private scratch and verify each retained slice."""
    cpp = Path(__file__).with_name("spans.cpp")
    train_path = out / "train_spans.tsv"
    held_path = out / "held_spans.tsv"
    with tempfile.TemporaryDirectory(dir=out) as work:
        binary = Path(work) / "spans"
        subprocess.run([compiler, "-O3", "-std=c++20", str(cpp), "-o", str(binary)], check=True)
        subprocess.run(
            [
                str(binary),
                str(fields),
                str(bundle.shard / "ids.bin"),
                str(train_path),
                str(held_path),
            ],
            check=True,
        )
    suites = {e["shard"]: e for e in held}
    counts = {e["path"]: Counter(train=0, held=0) for e in held}
    check: dict[int, set[tuple[int, int, int, int, int, int]]] = defaultdict(set)
    needed = set()
    for kind, path in [("train", train_path), ("held", held_path)]:
        seen = set()
        for n, shard, item, field, i, j, length in read_hits(path):
            key = (shard, n if kind == "train" else item)
            require(key not in seen and item <= suites[shard]["lines"], "invalid span row")
            seen.add(key)
            counts[suites[shard]["path"]][kind] += 1
            needed.add((shard, item, field))
            check[n].add((shard, item, field, i, j, length))
    refs = {}
    with fields.open("rb") as f:
        while raw := f.read(16):
            d, h, k, size = struct.unpack("<IIII", raw)
            body = f.read(size * 2)
            require(len(body) == size * 2, "truncated evaluation sequence")
            if (d, h, k) in needed:
                refs[d, h, k] = array("H", body)
    public = []
    for n, _w, _idx, _count, seq in training(bundle):
        if n not in check:
            continue
        for shard, item, field, i, j, length in sorted(check.pop(n)):
            matched = seq[i : i + length]
            require(
                len(matched) == length and matched == refs[shard, item, field][j : j + length],
                "span mismatch in raw tokens",
            )
            if suites[shard]["path"].startswith("public_"):
                numeric = all(t >= 32 for t in matched) and bool(
                    re.fullmatch(rb"[\d,\s\[\]]+", decoder.literal(matched))
                )
                public.append(
                    {
                        "ref": f"1:{n}",
                        "held": f"{shard}:{item}",
                        "field": field,
                        "length": length,
                        "numeric_list_only": numeric,
                    }
                )
    require(not check, "span outside training roster")
    with (out / "public_spans.jsonl").open("xb") as stream:
        for entry in public:
            stream.write(pack(entry))
    return counts
