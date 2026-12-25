"""Create held-out views in suite order, retaining original token IDs for span checks."""

from __future__ import annotations

import itertools
import struct
from array import array

import numpy as np
from aro.data.chat_format import encode_literal

from .bundle import load, pack, require, rows, sha
from .decode import Decoder


def public(path, decoder, spans):
    for item in load(path)["items"]:
        prompt = item.get("prompt", item.get("question", item.get("text")))
        if "choices" in item:
            answer = item["choices"][item["answer"]]
        else:
            answer = item.get(
                "answer", item.get("target", item.get("code", item.get("canonical_solution")))
            )
        require(isinstance(prompt, str) and prompt.strip(), "unsupported public prompt")
        row = {"prompt": prompt}
        if isinstance(answer, str) and answer.strip():
            row["completion"] = answer
        fields = {}
        if spans:
            parts = [
                prompt,
                item.get("answer", item.get("target")),
                item.get("code", item.get("canonical_solution")),
                item.get("test"),
                item.get("test_setup_code"),
                item.get("suffix"),
                *item.get("choices", []),
                *item.get("test_list", []),
            ]
            for field, text in enumerate(parts, 1):
                if isinstance(text, str) and text:
                    fields[field] = encode_literal(decoder.tok, text)
        yield row, fields


def capability(path, decoder, _spans):
    for doc in rows(path):
        ids = doc["body_ids"]
        require(
            len(ids) == len(doc["assistant_payload_mask"]) == len(doc["control_mask"]),
            "capability mask lengths",
        )
        if doc["kind"] == "fim_psm":
            i = ids.index(5)
            j = ids.index(6)
            require(
                ids[0] == 4 and 0 < i < j and doc["middle_mask"] == doc["assistant_payload_mask"],
                "fill-in-the-middle order or mask",
            )
            row = {"prompt": decoder.text(ids[1:i] + ids[j + 1 :] + ids[i + 1 : j])}
        else:
            msgs, _ = decoder.parse_record(ids)
            row = {"messages": msgs}
        yield row, {0: ids}


def pretrain(path, decoder, _spans):
    ids = np.memmap(path, dtype="<u2", mode="r")
    locations = np.flatnonzero(ids == 0).tolist()
    require(
        locations and locations[0] == 0 and locations[-1] == len(ids) - 1, "document boundaries"
    )
    for i, j in itertools.pairwise(locations):
        seq = ids[i + 1 : j].tolist()
        yield {"prompt": decoder.text(seq)}, {0: seq}


def documents(path, decoder, _spans):
    docs = load(path)
    if isinstance(docs, dict):
        require(docs["count"] == len(docs["docs"]), "document roster")
        docs = docs["docs"]
    for doc in docs:
        ids = doc["token_ids"]
        raw = decoder.literal(ids)
        require(
            len(ids) == doc["num_tokens"] and len(raw) == doc["num_utf8_bytes"], "document lengths"
        )
        try:
            row = {"prompt": raw.decode("utf-8")}
        except UnicodeDecodeError as exc:
            if exc.reason != "unexpected end of data" or exc.end != len(raw):
                raise
            row = {
                "prompt": raw[: exc.start].decode("utf-8"),
                "partial_utf8_hex": raw[exc.start :].hex(),
            }
        yield row, {0: ids}


def groups(data):
    for directory in ("public_base_eval", "public_posttrain_eval"):
        for path in sorted((data / directory).glob("*.json")):
            yield path, public
    panel = data / "b01_eval"
    for pattern, fn in (
        ("*_capability.jsonl", capability),
        ("*.bin", pretrain),
        ("*.json", documents),
    ):
        for path in sorted(panel.glob(pattern)):
            yield path, fn


def export(bundle, directory, span_stream):
    decoder = Decoder(bundle)
    directory.mkdir(mode=0o700)
    manifest = []
    for shard, (source, fn) in enumerate(groups(bundle.data), 2):
        path = directory / (source.stem + ".jsonl")
        n = partial = 0
        with path.open("xb") as out:
            for n, (view, fields) in enumerate(fn(source, decoder, span_stream is not None), 1):
                view["source"] = source.stem
                out.write(pack(view))
                partial += int("partial_utf8_hex" in view)
                if span_stream is not None:
                    for field, seq in fields.items():
                        if len(seq) >= 48:
                            span_stream.write(struct.pack("<IIII", shard, n, field, len(seq)))
                            span_stream.write(array("H", seq))
        require(n > 0, f"empty evaluation shard {shard}")
        manifest.append(
            {
                "role": "heldout",
                "shard": shard,
                "path": source.relative_to(bundle.data).as_posix(),
                "audit_path": path.name,
                "lines": n,
                "sha256": sha(path),
                "partial_utf8": partial,
            }
        )
    return manifest
