#!/usr/bin/env python3
"""Trace the v5 content split of complete held-out actions found inside SFT records."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from aro_v5.bundle import Bundle, inventory, load, require, rows, sha
from aro_v5.overlap import training
from audit_aro_v5 import provenance


def conversation_decoder(data):
    from aro.data import chat_format as wire
    from aro_v5.decode import Decoder

    class RecordingDecoder(Decoder):
        """Keep reconstructed turns through the normal round-trip checks."""

        def __init__(self, data):
            super().__init__(data)
            self.turns: list[wire.ChatTurn] = []

        def turn(self, role, tokens):
            value = super().turn(role, tokens)
            self.turns.append(value)
            return value

        def conversation(self, ids):
            self.turns.clear()
            self.parse_record(ids)
            return wire.ChatConversation(
                tuple(self.turns), call_only=bool(self.turns[-1].tool_calls)
            )

    return RecordingDecoder(data)


def route(conv):
    """Use the same conversation content key as the v5 SFT holdout filter."""
    from aro.data.sota_corpus import ExactDocDeduplicator
    from aro.data.v5_recipe import route_v5_group_split
    from aro.data.v5_stage_helpers import conv_firewall_text

    key = ExactDocDeduplicator.content_digest(conv_firewall_text(conv), preserve_code_format=False)
    return route_v5_group_split(key, is_capability=True)


def trace_pair(decoder, held, train):
    require(len(held) <= len(train) and held == train[: len(held)], "held-out tokens differ")
    short = decoder.conversation(held)
    full = decoder.conversation(train)
    first = next(t for t in full.turns if t.role == "assistant")
    return {
        "held_content_split": route(short),
        "train_content_split": route(full),
        "held_ends_at_first_call": bool(first.tool_calls)
        and len(short.turns) == full.turns.index(first) + 1,
        "train_continues": len(train) > len(held),
    }


def trace(root, run):
    from aro.data import sota_corpus, v5_recipe, v5_stage_helpers

    result = load(run / "result.json")
    data = Bundle.locate(root)
    require(result["inputs"] == inventory(data.data), "bundle changed")
    require(result["provenance"] == provenance(result["plan"]["spans"]), "audit code changed")
    require("wire_witnesses.jsonl" in result["artifacts"], "no capability comparisons in audit")
    for name in ("held.json", "wire_witnesses.jsonl"):
        require(sha(run / name) == result["artifacts"][name]["sha256"], f"changed {name}")
    witnesses = {
        r["ref"]: r for r in rows(run / "wire_witnesses.jsonl") if "final_target" in r["matches"]
    }
    needed = {r["matches"]["final_target"]["ref"] for r in witnesses.values()}
    locations = {}
    if needed:
        for n, w, j, _, ids in training(data):
            ref = f"1:{n}"
            if ref in needed:
                locations[ref] = (w, j, ids.tolist())
    decoder = conversation_decoder(data)
    details = []
    totals = Counter()
    for shard in load(run / "held.json"):
        if not shard["path"].endswith("_capability.jsonl"):
            continue
        for line, doc in enumerate(rows(data.data / shard["path"]), 1):
            ref = f"{shard['shard']}:{line}"
            if ref not in witnesses:
                continue
            match = witnesses[ref]["matches"]["final_target"]
            window, index, ids = locations[match["ref"]]
            require((window, index) == (match["window"], match["index"]), "wrong training location")
            pair = trace_pair(decoder, doc["body_ids"], ids)
            details.append({"held": ref, "train": match["ref"], "source": doc["source"], **pair})
            totals[(pair["held_content_split"], pair["train_content_split"])] += 1
    require(len(details) == len(witnesses), "incomplete capability roster")
    routing_modules = {}
    for module in (sota_corpus, v5_recipe, v5_stage_helpers):
        if not module.__file__:
            raise ValueError("missing routing source file")
        routing_modules[module.__name__] = sha(Path(module.__file__))
    return {
        "audit_id": result["audit_id"],
        "script_sha256": sha(Path(__file__)),
        "routing_modules": routing_modules,
        "routes": [
            {"held": h, "train": t, "rows": count} for (h, t), count in sorted(totals.items())
        ],
        "pairs": details,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="original local ARO v5 bundle")
    cli.add_argument("run", type=Path, help="completed audit directory with capability witnesses")
    args = cli.parse_args()
    try:
        print(json.dumps(trace(args.data, args.run), sort_keys=True, indent=2))
    except (OSError, KeyError, ValueError, ImportError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
