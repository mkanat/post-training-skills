#!/usr/bin/env python3
"""Replay current ARO admission rules and local generators against a frozen packed audit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any

import audit_corpus
from aro.data import chat_format as wire
from aro.data import posttrain_quality, posttrain_sources
from aro.data import posttrain_tasks as tasks
from aro_v5 import if_patterns, patterns
from aro_v5.bundle import load, require, rows, sha
from aro_v5.decode import export_turn
from aro_v5.if_patterns import rules


def conversation(messages):
    """Undo export_turn and verify exact equality, including parallel tool results."""
    turns: list[wire.ChatTurn] = []
    for role, group in groupby(messages, key=lambda m: m["role"]):
        if role == "tool":
            responses = tuple(
                wire.ToolResponse(m["tool_call_id"], m["name"], json.loads(m["content"]))
                for m in group
            )
            turns.append(wire.ChatTurn("tool", tool_responses=responses))
            continue
        for m in group:
            tools = tuple(wire.ToolDeclaration(**d["function"]) for d in m.get("tools", ()))
            calls = tuple(wire.ToolCall(**c) for c in m.get("tool_calls", ()))
            turns.append(wire.ChatTurn(role, m["content"], m.get("reasoning"), tools, calls))
    require([m for t in turns for m in export_turn(t)] == messages, "turn conversion mismatch")
    return wire.ChatConversation(tuple(turns), call_only=bool(turns[-1].tool_calls))


def regenerated(row, counts):
    """Check regenerated train references. Never execute code or tools from the data."""
    name = row["id"]
    prefix, _, raw_seed = name.rpartition("_train_")
    if prefix == "comp_chat":
        task = tasks.make_compositional_chat(int(raw_seed))
        conv = task.reference_conversation
        if conv is None:
            raise ValueError("missing chat reference")
        answer = conv.turns[-1].content
        require(tasks.verify_compositional_chat(task, answer)[0], f"chat verifier failed {name}")
        facts = conv.turns[0].content.partition("\n\n")[0]
        constraints = task.private_key["constraints"]
        if not isinstance(constraints, dict):
            raise ValueError("missing chat constraints")
        if constraints.get("list_kind") != "kv":
            values = re.findall(r"^- \w+: (.+)$", facts, re.M)
            require(len(values) == 6, "missing input facts")
            for turn in conv.turns:
                if turn.role == "assistant":
                    for v in values:
                        require(
                            re.search(rf"(?<!\w){re.escape(v)}(?!\w)", turn.content),
                            f"omission {name}",
                        )
            counts["chat_full_rewrites"] += 1
    elif prefix.startswith("verified_if_"):
        category: Any = prefix.removeprefix("verified_if_")
        task = tasks.make_verified_if(int(raw_seed), category=category)
        conv = task.reference_conversation
        if conv is None:
            raise ValueError("missing instruction reference")
        prompt, answer = (m.content for m in conv.turns)
        issues = list(patterns.instruction_context(prompt, answer))
        require(not issues, f"regenerated instruction context {name} {issues}")
        verified = rules(prompt, answer)
        require(all(verified.values()), f"failed independent instruction check {name}")
        counts.update(verified.keys())
        terms = Counter(re.findall(r"\b\w+\b", answer.casefold()))
        if_checks: Any = task.private_key["ifeval_checks"]
        for iid, params in if_checks:
            if iid == "keywords:frequency":
                n = terms[params["keyword"].casefold()]
                require((n >= params["frequency"]) == (params["relation"] == "at least"), name)
                counts["frequency"] += 1
            if iid == "keywords:existence":
                require(all(terms[k.casefold()] for k in params["keywords"]), name)
                counts["existence"] += 1
    elif prefix.startswith("contract_code_kv_string_parse_"):
        style: Any = prefix.removeprefix("contract_code_kv_string_parse_")
        task = tasks.make_contract_code(int(raw_seed), style=style)
        if task.private_key["family"] != "kv_string_parse":
            counts["parser_rerouted"] += 1
        else:
            code = str(task.private_key["golden_solution"])
            require(
                any(
                    isinstance(n, ast.ExceptHandler)
                    and isinstance(n.type, ast.Name)
                    and n.type.id == "ValueError"
                    for n in ast.walk(ast.parse(code))
                ),
                name,
            )
            require("word" in str(task.private_key["cases"]), name)
            counts["parser_with_negative_case"] += 1
    else:
        return None
    counts[row["source"]] += 1
    if task.reference_conversation is None:
        raise ValueError("missing reference")
    return (
        "regenerated"
        if [m for t in task.reference_conversation.turns for m in export_turn(t)] != row["messages"]
        else "unchanged"
    )


def replay(run: Path, ledgers, mode, data_config=None, *, require_clean=False):
    """Measure admissions on frozen rows. A retired source takes precedence over its old reasons."""
    from tools import modal_build_posttrain

    result = load(run / "result.json")
    train = "views/train.jsonl"
    for path in ["scan/report.json", "wire_witnesses.jsonl"]:
        if path in result["artifacts"]:
            require(sha(run / path) == result["artifacts"][path]["sha256"], f"changed {path}")
    report = audit_corpus.read_report(run / "scan/report.json")
    require(report["audit_id"] == result["audit_id"], "different scan")
    reviews, digests = audit_corpus.load_reviews(ledgers, report["audit_id"], report["review_rows"])
    wanted = (
        {
            w["matches"]["final_target"]["ref"]
            for w in rows(run / "wire_witnesses.jsonl")
            if "final_target" in w["matches"]
        }
        if "wire_witnesses.jsonl" in result["artifacts"]
        else set()
    )
    modules: list[Any] = [
        wire,
        tasks,
        posttrain_quality,
        posttrain_sources,
        modal_build_posttrain,
        patterns,
        if_patterns,
    ]
    active = None
    config_sha = None
    if data_config is not None:
        from aro.train import posttrain_config

        modules.append(posttrain_config)
        cfg = posttrain_config.load_data_config(data_config)
        config_sha = cfg.canonical_sha256()
        if require_clean:
            verified_path = run / "verified.json"
            require(
                sha(verified_path) == result["artifacts"]["verified.json"]["sha256"],
                "changed verification results",
            )
            verified = load(verified_path)
            require(verified.get("data_config_sha256") == config_sha, "different data recipe")
            if getattr(cfg, "require_tested_imported_code", False):
                coverage = verified.get("reported_test_coverage", {})
                required = {
                    s for s, weight in cfg.hf_source_shares.get("code", {}).items() if weight
                }
                require(
                    all(coverage.get(s, {}).get("rows", 0) > 0 for s in required),
                    "missing imported code test counts",
                )
        active = {
            name
            for group in cfg.hf_source_shares.values()
            for name, share in group.items()
            if share > 0
        }
    changed = Counter()
    local = Counter()
    present = Counter()
    exclusions = defaultdict(Counter)
    exposure = defaultdict(Counter)
    touched = {}
    missed = []
    seen = set()
    h = hashlib.sha256()
    with (run / train).open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            h.update(raw)
            ref = f"1:{line}"
            if mode == "reviewed" and ref not in reviews and ref not in wanted:
                continue
            row = json.loads(raw)
            source = row["source"]
            present[source] += 1
            outcome = None
            is_local = source.startswith("local_")
            if is_local:
                outcome = regenerated(row, local)
                if outcome == "regenerated":
                    changed[source] += 1
                if source == "local_python_tool":
                    local[source] += 1
                    outcome = posttrain_quality.sft_rejection(source, conversation(row["messages"]))
            if mode != "generators" and (not is_local or ref in wanted):
                conv = conversation(row["messages"])
                if not is_local:
                    if active is not None and source not in active:
                        outcome = "source_disabled"
                    else:
                        outcome = posttrain_quality.sft_rejection(source, conv)
                if not modal_build_posttrain.passes_v5_firewall_and_holdout(conv, None):
                    outcome = "holdout"
                if ref in wanted:
                    seen.add(ref)
                    if outcome != "holdout":
                        missed.append(ref)
            if outcome not in (None, "unchanged", "regenerated"):
                exclusions[source][outcome] += 1
                exposure[source][outcome] += row["scored_tokens"]
            if ref in reviews and (mode != "generators" or source.startswith("local_")):
                decision = reviews[ref]
                item = {
                    "source": source,
                    "verdict": decision["verdict"],
                    "outcome": outcome,
                    "category": decision["category"],
                }
                if (
                    mode != "generators"
                    and not source.startswith("local_")
                    and not outcome
                    and item["verdict"] == "fail"
                ):
                    item["content_sha256"] = posttrain_quality.content_sha256(
                        conversation(row["messages"])
                    )
                touched[ref] = item
    require(h.hexdigest() == result["artifacts"][train]["sha256"], "changed training view")
    if mode != "generators":
        require(seen == wanted, "incomplete overlap replay")
        require(touched.keys() == reviews.keys(), "incomplete review replay")
    return {
        "audit_id": report["audit_id"],
        "mode": mode,
        "data_config_sha256": config_sha,
        "data_config_file_sha256": sha(data_config) if data_config is not None else None,
        "regenerated_rows": changed,
        "ledger_sha256": digests,
        "script_sha256": sha(Path(__file__)),
        "modules": {m.__name__: sha(Path(m.__file__)) for m in modules},
        "rows": present,
        "local": local,
        "excluded": exclusions,
        "excluded_scored": exposure,
        "complete_overlap_training_rows_checked": len(seen),
        "missed": missed,
        "decisions": touched,
        "unresolved_failures": [
            ref
            for ref, x in touched.items()
            if x["verdict"] == "fail" and x["outcome"] in (None, "unchanged")
        ],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="original audit directory")
    cli.add_argument("--reviews", type=Path, nargs="+", default=[])
    cli.add_argument("--mode", choices=("full", "generators", "reviewed"), default="full")
    cli.add_argument(
        "--data-config", type=Path, help="check the imported source roster against this data recipe"
    )
    cli.add_argument(
        "--require-clean",
        action="store_true",
        help="fail on exclusions or changed references in a fresh build",
    )
    args = cli.parse_args()
    if args.require_clean and args.mode != "full":
        cli.error("--require-clean needs a full population replay")
    try:
        result = replay(
            args.run, args.reviews, args.mode, args.data_config, require_clean=args.require_clean
        )
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    dirty = args.require_clean and (result["excluded"] or result["regenerated_rows"])
    return 1 if dirty or result["missed"] or result["unresolved_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
