"""Reconstruct every demonstration and verify its actual shifted targets."""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from aro.data import chat_format as wire
from aro.data.posttrain_data import read_batch
from aro.data.scaling_corpus import token_id_byte_table

from .bundle import pack, require, sha


class Decoder:
    def __init__(self, bundle):
        self.tok = bundle.tokenizer()
        self.table = token_id_byte_table(self.tok)
        self.headers = {
            role: [1, *wire.encode_literal(self.tok, role + "\n")]
            for role in ("system", "user", "assistant", "tool")
        }
        self.sep = list(wire.encode_literal(self.tok, "\n"))
        require(
            self.headers["assistant"] == bundle.manifest["assistant_header_ids"], "assistant header"
        )
        require(
            [self.tok.token_to_id(x) for x in wire.V5_SPECIAL_TOKENS] == list(range(32)),
            "v5 control vocabulary",
        )

    def literal(self, ids):
        require(not ids or min(ids) >= 32, "control token in literal")
        return b"".join(map(self.table.__getitem__, ids))

    def text(self, ids):
        return self.literal(ids).decode("utf-8")

    def payload(self, ids):
        body = self.text(ids)
        value = json.loads(body)
        require(wire.canonical_json(value) == body, "noncanonical JSON payload")
        return value

    def blocks(self, ids, lo, hi):
        start = 0
        while start < len(ids):
            require(ids[start] == lo, "tool control boundary")
            end = ids.index(hi, start + 1)
            yield self.payload(ids[start + 1 : end])
            start = end + 1

    def assistant(self, ids):
        parsed = wire.parse_assistant_turn_ids([*ids, 2], self.table)
        require(parsed.stop_reason == "im_end", "assistant terminator")
        think = None
        if ids[:1] == [14]:
            split = ids.index(15, 1)
            think = self.text(ids[1:split])
            ids = ids[split + 1 :]
        if ids[:1] == [10]:
            calls = tuple(wire.ToolCall(**x) for x in self.blocks(ids, 10, 11))
            content = ""
        else:
            calls = ()
            content = self.text(ids)
        require(
            (parsed.content, parsed.think, parsed.tool_calls) == (content, think, calls),
            "assistant parser disagrees with decoded action",
        )
        return wire.ChatTurn("assistant", content=content, think=think, tool_calls=calls)

    def turn(self, role, tokens):
        if role == "assistant":
            return self.assistant(tokens)
        if role == "system" and 8 in tokens:
            sep_at = tokens.index(8)
            require(tokens[-1] == 9, "tool declaration end")
            content = ""
            if sep_at:
                edge = sep_at - len(self.sep)
                require(edge > 0 and tokens[edge:sep_at] == self.sep, "tool declaration separator")
                content = self.text(tokens[:edge])
            tools = tuple(
                wire.ToolDeclaration(**x["function"]) for x in self.payload(tokens[sep_at + 1 : -1])
            )
            return wire.ChatTurn(role, content=content, tools=tools)
        if role == "tool":
            responses = tuple(wire.ToolResponse(**x) for x in self.blocks(tokens, 12, 13))
            return wire.ChatTurn(role, tool_responses=responses)
        return wire.ChatTurn(role, content=self.text(tokens))

    def parse_record(self, ids, mask=None):
        """Independently derive boundaries and actions. Compare training prefixes with serving."""
        turns = []
        messages = []
        spans = []
        start = 0
        expected = bytearray(len(ids))
        while start < len(ids):
            if start:
                require(ids[start : start + len(self.sep)] == self.sep, "turn separator")
                start += len(self.sep)
            role = next(
                (k for k, h in self.headers.items() if ids[start : start + len(h)] == h), None
            )
            if role is None:
                raise ValueError("turn header")
            start += len(self.headers[role])
            end = ids.index(2, start)
            if role == "assistant":
                spans.append((start, end + 1))
                expected[start : end + 1] = b"\x01" * (end + 1 - start)
                if mask is not None:
                    require(
                        wire.render_generation_prefix(self.tok, turns) == tuple(ids[:start]),
                        "generation prefix",
                    )
            turn = self.turn(role, ids[start:end])
            turns.append(turn)
            messages.extend(export_turn(turn))
            start = end + 1
        conv = wire.ChatConversation(tuple(turns), call_only=bool(turns[-1].tool_calls))
        rendered = wire.render_training_record(self.tok, conv)
        require(tuple(ids) == rendered.record.body_ids, "training render differs from shard")
        require(tuple(spans) == rendered.assistant_spans, "assistant boundaries")
        require(bytes(rendered.assistant_action_mask) == expected, "rendered action mask")
        require(mask is None or mask == expected, "packed action mask")
        return messages, len(spans)


def export_turn(turn):
    if turn.tool_responses:
        for response in turn.tool_responses:
            yield {
                "role": "tool",
                "tool_call_id": response.id,
                "name": response.name,
                "content": wire.canonical_json(response.content),
            }
        return
    msg = {"role": turn.role, "content": turn.content}
    if turn.think is not None:
        msg["reasoning"] = turn.think
    if turn.tool_calls:
        msg["tool_calls"] = [x.to_wire_dict() for x in turn.tool_calls]
    if turn.tools:
        msg["tools"] = [x.to_wire_dict() for x in turn.tools]
    yield msg


def export_window(decoder, w, row, scores, meta) -> Iterator[tuple[dict[str, Any], int]]:
    require(sum(scores) == meta["scored_tokens"], f"scored positions in window {w}")
    start = 0
    fields = zip(
        meta["record_ids"],
        meta["record_scored_tokens"],
        meta["sources"],
        meta["domains"],
        strict=True,
    )
    for j, (rid, count, source, domain) in enumerate(fields):
        end = row.index(0, start)
        require(
            not scores[end] and sum(scores[start:end]) == count and count > 0,
            f"scored count in window {w}, occurrence {j}",
        )
        try:
            messages, actions = decoder.parse_record(row[start:end], scores[start:end])
        except Exception as exc:
            raise ValueError(f"window {w}, occurrence {j} failed decoding") from exc
        yield (
            {
                "id": rid,
                "source": source,
                "domain": domain,
                "window": w,
                "index": j,
                "scored_tokens": count,
                "messages": messages,
            },
            actions,
        )
        start = end + 1
    require(
        start == meta["used_positions"]
        and not any(scores[start:])
        and row[start:] == [3] * (2048 - start),
        f"padding in window {w}",
    )


class Reader:
    def __init__(self, bundle):
        self.bundle = bundle
        self.decoder = Decoder(bundle)
        self.ids = np.memmap(bundle.shard / "ids.bin", dtype="<u2", mode="r").reshape(-1, 2049)
        self.packed = np.memmap(bundle.shard / "mask.bin", dtype=np.uint8, mode="r")

    def batch(self, i, size):
        batch = read_batch(self.bundle.build, i // size, 0, local_batch=size)
        x, y, m = batch.x.numpy(), batch.y.numpy(), batch.mask.numpy()
        raw = self.ids[i : i + size]
        require(
            np.all(raw[:, 0] == 0)
            and np.array_equal(x, raw[:, :-1])
            and np.array_equal(y, raw[:, 1:]),
            f"shifted batch starting at window {i}",
        )
        a, z = i * 2049, (i + size) * 2049
        bitstring = np.unpackbits(self.packed[a // 8 : (z + 7) // 8], bitorder="little")
        bits = bitstring[a % 8 : a % 8 + z - a].reshape(size, 2049)
        require(not bits[:, 0].any() and np.array_equal(m, bits[:, 1:]), f"mask at window {i}")
        return y, m

    def write(self, block):
        lo, meta, path = block
        stats = Counter()
        i = lo
        end = lo + len(meta)
        with path.open("xb") as out:
            while i < end:
                size = 128 if end - i >= 128 and i % 128 == 0 else 1
                y, m = self.batch(i, size)
                for w in range(i, i + size):
                    records = export_window(
                        self.decoder,
                        w,
                        y[w - i].tolist(),
                        m[w - i].tobytes(),
                        json.loads(meta[w - lo]),
                    )
                    for rec, actions in records:
                        out.write(pack(rec))
                        stats["rows"] += 1
                        stats["scored"] += rec["scored_tokens"]
                        stats["actions"] += actions
                        stats["with_think"] += any("reasoning" in x for x in rec["messages"])
                        stats["with_call"] += any("tool_calls" in x for x in rec["messages"])
                    stats["windows"] += 1
                i += size
        return path, stats


def init_worker(bundle):
    global reader
    reader = Reader(bundle)


reader: Reader


def write_block(block):
    return reader.write(block)


def blocks(bundle, directory):
    with (bundle.shard / "meta.jsonl").open("rb") as stream:
        lo = 0
        while lines := list(islice(stream, 2048)):
            yield lo, lines, directory / f"{lo}.jsonl"
            lo += len(lines)


def export(bundle, output, workers, verified) -> dict[str, Any]:
    """Merge completed blocks in physical order regardless of scheduling."""
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as work, output.open("xb") as stream:
        specs = blocks(bundle, Path(work))
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=init_worker,
            initargs=(bundle,),
        ) as pool:
            for path, partial in pool.map(write_block, specs):
                with path.open("rb") as part:
                    shutil.copyfileobj(part, stream)
                path.unlink()
                stats += partial
                if stats["windows"] % 16384 == 0:
                    print("Decoded", stats["windows"], "windows", flush=True)
    for key, field in [
        ("rows", "total_records"),
        ("scored", "total_scored"),
        ("windows", "total_windows"),
    ]:
        require(stats[key] == verified[field], f"decoded {key} disagrees with build")
    return {"stats": stats, "sha256": sha(output)}
