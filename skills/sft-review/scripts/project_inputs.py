"""Discover and normalize local text SFT data without importing a project's code."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib
import io
import os
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import sft_checks as checks
else:
    import sft_checks as checks

TRAIN = {"train", "training"}
HELD = {"validation", "valid", "val", "dev", "test", "eval", "evaluation", "heldout", "holdout"}
FORMATS = {"jsonl", "ndjson", "json", "csv", "tsv", "parquet"}
OTHER = {"arrow", "bin", "npy", "npz", "pkl", "pt", "safetensors", "tfrecord", "zst"}
SKIP = {
    "node_modules",
    "venv",
    "__pycache__",
    "site-packages",
    "target",
    "dist",
    "build",
    "wandb",
    "logs",
    "checkpoints",
    "runs",
    "outputs",
    "examples",
    "tests",
    "fixtures",
    "testdata",
    "vendor",
    "third_party",
    "cache",
    "tmp",
    "scratch",
}
ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "developer": "developer",
}
SHAPES = {"messages", "conversations", "instruction", "prompt", "question"}
JSON_LIMIT = 128 * 1024**2


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024**2), b""):
            digest.update(buf)
    return digest.hexdigest()


def extension(path):
    return path.removesuffix(".gz").rsplit(".", 1)[-1]


def split(value):
    if isinstance(value, str):
        if value.casefold() in TRAIN:
            return "train"
        if value.casefold() in HELD:
            return "heldout"
    return None


def infer(path):
    """A split marker must be a full word. Never match e.g. pretrained or latest."""
    for part in reversed(path.parts):
        tokens = set(re.findall("[a-z]+", part.casefold().replace("held-out", "heldout")))
        if tokens & TRAIN and tokens & HELD:
            return "ambiguous"
        if tokens & TRAIN:
            return "train"
        if tokens & HELD:
            return "heldout"
    return None


def binary(path: Path) -> gzip.GzipFile | io.BufferedReader:
    return gzip.GzipFile(filename=path, mode="rb") if path.name.endswith(".gz") else path.open("rb")


def walk(root, explicit=False):
    if root.is_file():
        yield root
        return
    if not root.is_dir():
        raise ValueError(f"missing data location {root}")

    def fail(exc):
        raise exc

    for directory, dirs, files in os.walk(root, onerror=fail):
        parent = Path(directory)
        if "project.json" in files and (parent / "scan" / "report.json").is_file():
            dirs.clear()
            continue
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".")
            and (explicit or d not in SKIP)
            and not (parent / d).is_symlink()
        )
        for name in sorted(files):
            p = parent / name
            if (
                not name.startswith(".")
                and not p.is_symlink()
                and p.is_file()
                and extension(name) in FORMATS | OTHER
            ):
                yield p


@dataclass(frozen=True)
class Input:
    path: Path
    role: str
    member: str | None = None


def split_object(path):
    """Detect a single JSON file with named split arrays."""
    if extension(path.name) != "json":
        return None
    with binary(path) as stream:
        head = stream.read(4096).lstrip()
    if not head.startswith(b"{") or not re.search(rb'"(?:train|training)"\s*:\s*\[', head, re.I):
        return None
    value = json_file(path)
    if not isinstance(value, dict) or not any(split(k) == "train" for k in value):
        return None
    if any(not split(k) or not isinstance(v, list) for k, v in value.items()):
        raise ValueError(f"ambiguous split object in {path}. Trace the reader before adapting it")
    return [Input(path, str(split(k)), k) for k in value]


def discover(root, train, heldout):
    """Inventory inputs. Force the caller to resolve competing training releases."""
    selected = []
    unresolved = []
    if train:
        for paths, role in ((train, "train"), (heldout, "heldout")):
            for path in paths:
                files = list(walk(path, explicit=True))
                if not files:
                    raise ValueError(f"empty input location {path}")
                for p in files:
                    if extension(p.name) not in FORMATS:
                        raise ValueError(f"unsupported file {p}. Use the project's reader")
                    if split_object(p):
                        raise ValueError(
                            f"{p} contains multiple splits. Pass it as the project path"
                        )
                    if path.is_dir() and infer(p.relative_to(path)) in (
                        {"train", "heldout", "ambiguous"} - {role}
                    ):
                        raise ValueError(f"conflicting split in {p}. Select individual files")
                    selected.append(Input(p, role))
    else:
        families = set()
        for path in walk(root):
            if heldout and any(path == p or path.is_relative_to(p) for p in heldout):
                continue
            relative = path.relative_to(root) if path != root else Path(path.name)
            role = infer(relative)
            if not role and root.name.casefold() in TRAIN | HELD:
                role = split(root.name)
            if extension(path.name) == "json":
                parts = split_object(path)
                if parts:
                    selected.extend(parts)
                    families.add(path)
                    continue
            if heldout and role == "heldout":
                continue
            if not role and (
                extension(path.name) in {"jsonl", "ndjson", "parquet", "arrow", "tfrecord"}
                or set(relative.parts[:-1]) & {"data", "datasets", "corpus", "sft"}
                or path == root
            ):
                unresolved.append(path)
                continue
            if role and (role == "ambiguous" or extension(path.name) not in FORMATS):
                unresolved.append(path)
                continue
            if role:
                selected.append(Input(path, role))
                if role == "train":
                    # Shards of train-00000-of-00005 or data/train/part-1 form one family.
                    family = re.sub(
                        r"[-_.]?(?:part[-_.]?)?\d+(?:[-_]of[-_]\d+)?$", "", path.name.split(".")[0]
                    )
                    families.add(path.parent / family)
        if len(families) > 1:
            raise ValueError(
                "multiple possible training sets. Check the active config and select --train and --heldout"
            )
        for path in heldout:
            files = list(walk(path, explicit=True))
            if not files:
                raise ValueError(f"empty held-out location {path}")
            for p in files:
                if extension(p.name) not in FORMATS:
                    raise ValueError(f"unsupported held-out file {p}")
                if split_object(p) or (
                    path.is_dir() and infer(p.relative_to(path)) in {"train", "ambiguous"}
                ):
                    raise ValueError(f"conflicting split in {p}. Select individual files")
                selected.append(Input(p, "heldout"))
    if not any(p.role == "train" for p in selected):
        detail = ", ".join(str(p) for p in unresolved[:8])
        raise ValueError(
            "no unambiguous training files. Trace the project's data loader and select inputs"
            + (f" ({detail})" if detail else "")
        )
    identities = [(p.path.stat().st_dev, p.path.stat().st_ino, p.member) for p in selected]
    if len(set(identities)) != len(identities):
        raise ValueError("one shard supplied twice or assigned to both splits")
    return sorted(selected, key=lambda entry: entry.role != "train"), unresolved


def json_file(path):
    with binary(path) as stream:
        raw = stream.read(JSON_LIMIT + 1)
    if len(raw) > JSON_LIMIT:
        raise ValueError(
            f"large JSON object in {path}. Export ordered JSONL with the project reader"
        )
    return checks.parse(raw)


def array_items(path) -> Iterator[bytes]:
    """Stream a top-level array, retaining one row plus a read buffer."""
    with binary(path) as stream:
        buf = b""
        while not buf.strip():
            buf = stream.read(65536)
            if not buf:
                raise ValueError("empty JSON file")
        if not buf.lstrip().startswith(b"["):
            raise ValueError("expected JSON array")
        buf = buf.lstrip()[1:]
        start = depth = 0
        string = escape = after_comma = False
        item = bytearray()
        while buf:
            for offset, c in enumerate(buf):
                if escape:
                    escape = False
                elif c == 92 and string:
                    escape = True
                elif c == 34:
                    string = not string
                elif not string:
                    if c == 93 and depth == 0:
                        item.extend(buf[start:offset])
                        if item.strip():
                            yield bytes(item)
                        elif after_comma:
                            raise ValueError("trailing comma in JSON array")
                        if buf[offset + 1 :].strip() or any(
                            block.strip() for block in iter(lambda: stream.read(65536), b"")
                        ):
                            raise ValueError("data after JSON array")
                        return
                    if c == 44 and depth == 0:
                        item.extend(buf[start:offset])
                        if not item.strip():
                            raise ValueError("missing JSON array element")
                        yield bytes(item)
                        after_comma = True
                        item.clear()
                        start = offset + 1
                    elif c in (91, 123):
                        depth += 1
                    elif c in (93, 125):
                        depth -= 1
                        if depth < 0:
                            raise ValueError("unbalanced JSON array")
            item.extend(buf[start:])
            if len(item) > JSON_LIMIT:
                raise ValueError("JSON array element too large")
            start = 0
            buf = stream.read(65536)
        raise ValueError("incomplete JSON array")


def records(entry: Input):
    """Yield source bytes in reader order, one logical record per output line."""
    path = entry.path
    ext = extension(path.name)
    if ext in {"jsonl", "ndjson"}:
        with binary(path) as stream:
            yield from stream
        return
    if ext == "json":
        with binary(path) as stream:
            array = stream.read(4096).lstrip().startswith(b"[")
        if array:
            for raw in array_items(path):
                yield checks.canonical(checks.parse(raw)) + b"\n"
            return
        obj = json_file(path)
        if entry.member:
            obj = obj[entry.member]
        elif isinstance(obj, dict) and not obj.keys() & SHAPES:
            keys = [
                k for k in ("data", "records", "rows", "examples") if isinstance(obj.get(k), list)
            ]
            if len(keys) != 1 or any(isinstance(v, list) and k not in keys for k, v in obj.items()):
                raise ValueError(f"unknown dataset object in {path}")
            obj = obj[keys[0]]
        for row in obj if isinstance(obj, list) else [obj]:
            yield checks.canonical(row) + b"\n"
        return
    if ext in {"csv", "tsv"}:
        with (
            binary(path) as stream,
            io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text,
        ):
            reader = csv.DictReader(text, delimiter="," if ext == "csv" else "\t", strict=True)
            headers = reader.fieldnames or []
            if not headers or len(set(headers)) != len(headers):
                raise ValueError("empty or duplicate column header")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("ragged delimited record")
                yield checks.canonical(row) + b"\n"
        return
    if ext == "parquet" and not path.name.endswith(".gz"):
        try:
            pq = importlib.import_module("pyarrow.parquet")
        except ImportError as exc:
            raise ValueError(
                "Parquet needs pyarrow. Use a project environment with it installed"
            ) from exc
        with pq.ParquetFile(path) as file:
            if len(set(file.schema_arrow.names)) != len(file.schema_arrow.names):
                raise ValueError("duplicate parquet column names")
            for batch in file.iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    yield checks.canonical(row) + b"\n"
        return
    raise ValueError(f"unsupported file type {path}")


def adapt(row):
    """Normalize explicit formats without guessing which of two answers is supervised."""
    if not isinstance(row, dict):
        return "original", row
    if len(row.keys() & SHAPES) > 1:
        if row.keys() & {"question", "conversations"}:
            raise ValueError("ambiguous example format. Trace the active reader")
        return "original", row
    if not row.keys() & SHAPES and {"input", "output"} <= row.keys():
        fields = row.copy()
        fields["instruction"] = fields.pop("input")
        return "input_output", fields
    if "conversations" in row:
        messages = []
        turns = row["conversations"]
        if not isinstance(turns, list):
            return "original", row
        for msg in turns:
            if not isinstance(msg, dict):
                return "original", row
            if {"from", "value"} <= msg.keys() and not msg.keys() & {"role", "content"}:
                msg = msg.copy()
                key = msg.pop("from")
                msg["role"] = ALIASES.get(key, key) if isinstance(key, str) else key
                msg["content"] = msg.pop("value")
            messages.append(msg)
        return "conversations", {
            **{k: v for k, v in row.items() if k != "conversations"},
            "messages": messages,
        }
    if "question" in row:
        fields = row.copy()
        fields["prompt"] = fields.pop("question")
        return "question", fields
    if isinstance(row.get("prompt"), list) and isinstance(row.get("completion"), list):
        messages = [*row["prompt"], *row["completion"]]
        for i, msg in enumerate(row["prompt"]):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                messages[i] = {**msg, "weight": 0}
        return "chat_completion", {
            **{k: v for k, v in row.items() if k not in {"prompt", "completion"}},
            "messages": messages,
        }
    return "original", row


def export(entry: Input, destination: Path) -> dict[str, Any]:
    original = sha(entry.path)
    formats = Counter()
    fingerprint = hashlib.sha256()
    lines = 0
    with destination.open("xb") as stream:
        for lines, raw in enumerate(records(entry), 1):
            try:
                row = checks.parse(raw)
            except checks.InvalidRow:
                formats["invalid"] += 1
            else:
                if isinstance(row, dict) and split(row.get("split")) not in (None, entry.role):
                    # Preserve the actual source label. The scanner will flag mismatches.
                    if row.get("split") not in {
                        "train",
                        "dev",
                        "validation",
                        "eval",
                        "test",
                        "heldout",
                    }:
                        raise ValueError(f"conflicting split at record {lines} of {entry.path}")
                kind, record = adapt(row)
                formats[kind] += 1
                if kind != "original":
                    raw = checks.canonical(record) + b"\n"
            fingerprint.update(raw)
            stream.write(raw)
    if sha(entry.path) != original:
        raise ValueError("source changed during conversion")
    return {
        "role": entry.role,
        "path": str(entry.path),
        "member": entry.member,
        "file_sha256": original,
        "lines": lines,
        "sha256": fingerprint.hexdigest(),
        "formats": dict(formats),
    }
