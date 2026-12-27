#!/usr/bin/env python3
"""Replay current ARO admission rules and local generators against a frozen packed audit."""

from __future__ import annotations

import argparse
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
from aro.data import posttrain_data, posttrain_quality, posttrain_sources
from aro.data import posttrain_tasks as tasks
from aro_v5 import if_patterns, overlap, patterns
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


def _reference(task):
    if task.reference_conversation is None:
        raise ValueError("missing reference")
    return [m for t in task.reference_conversation.turns for m in export_turn(t)]


def _broad_task(seed, messages):
    # The production ID encodes the draw seed but not the generator family.
    # Try the usual stratum first. An offset can shift the seed namespace, so
    # require a complete reference match before declaring any row unchanged.
    families = list(range(18))
    first = (seed - 1_400_000) // 100_000
    if first in families:
        families.remove(first)
        families.insert(0, first)
    for family in families:
        task = tasks.make_broad_code(seed, family=family)
        if _reference(task) == messages:
            return task
    return None


def check_generated_python(programs, counts):
    """Run only local generator outputs against their own private inputs and expected results."""
    batch = []
    for task in programs:
        answer = task.reference_conversation.turns[-1].content
        code = re.fullmatch(r"\s*```python\s*\n(.*?)```\s*", answer, re.DOTALL)
        if not code:
            raise ValueError(f"missing Python answer {task.task_id}")
        fn = task.private_key["function_name"]
        checks = [
            f"assert {fn}(*{case['args']!r}) == {case['expected']!r}"
            for case in task.private_key["cases"]
        ]
        require(checks, f"no Python examples {task.task_id}")
        batch.append((code[1], checks))
    passed = posttrain_sources.verify_python_code_tests_batch(batch)
    for task, (_, checks), ok in zip(programs, batch, passed, strict=True):
        require(ok, f"failed generated Python example {task.task_id}")
        counts["tested_python_rows"] += 1
        counts["generated_python_cases"] += len(checks)


def regenerated(row, counts, programs=None):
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
    elif prefix == "format_only_chat":
        task = tasks.make_format_only_chat(int(raw_seed))
    elif prefix == "code_python":
        task = tasks.make_code(int(raw_seed))
    elif prefix == "broad_code":
        task = _broad_task(int(raw_seed), row["messages"])
        if task is None:
            counts[row["source"]] += 1
            return "regenerated"
    elif prefix.startswith("contract_code_"):
        style: Any = prefix.rsplit("_", 1)[1]
        task = tasks.make_contract_code(int(raw_seed), style=style)
        family = task.private_key["family"]
        if prefix.startswith("contract_code_kv_string_parse_") and family != "kv_string_parse":
            counts["parser_rerouted"] += 1
        if family == "counter_freq_filter":
            prompt = task.prompt_turns[0].content.casefold()
            require(any(s in prompt for s in ("unchanged", "strip ", "lowercase")), name)
            counts["explicit_normalization"] += 1
        if family == "itertools_pair_target" and style != "prose":
            prompt = task.prompt_turns[0].content
            require(re.search(r"(?m)^(?:assert .+ == |[ \t]+)[1-9]\d*[ \t]*$", prompt), name)
            counts["positive_combination_example"] += 1
    else:
        return None
    counts[row["source"]] += 1
    if _reference(task) != row["messages"]:
        return "regenerated"
    if programs is not None and task.domain == "code":
        programs.append(task)
    return "unchanged"


def replay(run: Path, ledgers, mode, data_config=None, *, require_clean=False):
    """Measure admissions on frozen rows. A retired source takes precedence over its old reasons."""
    from tools import modal_build_posttrain

    run = run.resolve()
    result = load(run / "result.json")
    train = "views/train.jsonl"
    for path in ["scan/report.json", "wire_witnesses.jsonl"]:
        if path in result["artifacts"]:
            require(sha(run / path) == result["artifacts"][path]["sha256"], f"changed {path}")
    if (
        not ledgers
        and mode == "full"
        and run.name == "packed"
        and (run.parent / "project.json").is_file()
    ):
        from audit_project import review_inputs

        _, base, report, ledgers = review_inputs(run.parent)
        require(base == run, "different packed project")
    else:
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
        posttrain_data,
        posttrain_quality,
        posttrain_sources,
        modal_build_posttrain,
        patterns,
        if_patterns,
        overlap,
    ]
    active = None
    panels = set()
    shared = Counter()
    config_sha = None
    required_repeats = None
    code_bodies = Counter()
    if data_config is not None:
        from aro.train import posttrain_config

        modules.append(posttrain_config)
        cfg = posttrain_config.load_data_config(data_config)
        config_sha = cfg.canonical_sha256()
        pins = getattr(cfg, "capability_panel_sha256", {})
        if mode != "generators":
            panels = overlap.panel_index(run / "views/held", pins, result=result)
        if require_clean:
            verified_path = run / "verified.json"
            require(
                sha(verified_path) == result["artifacts"]["verified.json"]["sha256"],
                "changed verification results",
            )
            verified = load(verified_path)
            require(verified.get("data_config_sha256") == config_sha, "different data recipe")
            require(
                verified.get("capability_panel_sha256", {}) == pins, "different capability pins"
            )
            if getattr(cfg, "require_tested_imported_code", False):
                require(
                    verified.get("sft_build_policy") == posttrain_data.SFT_BUILD_POLICY,
                    "different SFT admission policy",
                )
                coverage = verified.get("reported_test_coverage", {})
                required_repeats = coverage.get("opencodeinstruct", {})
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
    programs = [] if require_clean else None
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
                outcome = regenerated(row, local, programs)
                if programs and len(programs) == 192:
                    check_generated_python(programs, local)
                    programs.clear()
                if outcome == "regenerated":
                    changed[source] += 1
                if source == "local_python_tool":
                    local[source] += 1
                    outcome = posttrain_quality.sft_rejection(source, conversation(row["messages"]))
            if mode != "generators" and (not is_local or ref in wanted):
                conv = conversation(row["messages"])
                if source == "opencodeinstruct":
                    contents = conv.turns[-1].content
                    blocks = re.findall(
                        r"\x60{3}(?:python3?|py)[ \t]*\r?\n(.*?)\x60{3}",
                        contents,
                        re.IGNORECASE | re.DOTALL,
                    )
                    if len(blocks) == 1:
                        code_bodies[hashlib.sha256(blocks[0].strip().encode()).digest()] += 1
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
            matches = overlap.panel_hits(panels, row["messages"])
            if matches:
                shared.update(matches)
                shared["rows"] += 1
                if outcome in (None, "unchanged", "regenerated"):
                    outcome = "capability_overlap"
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
    if programs:
        check_generated_python(programs, local)
    if mode != "generators":
        require(seen == wanted, "incomplete overlap replay")
        require(touched.keys() == reviews.keys(), "incomplete review replay")
    largest = max(code_bodies.values(), default=0)
    if required_repeats and hasattr(posttrain_data, "MAX_IDENTICAL_TESTED_SOLUTIONS"):
        require(
            sum(code_bodies.values()) == required_repeats["rows"]
            and len(code_bodies) == required_repeats.get("distinct_solutions")
            and largest == required_repeats.get("max_solution_repeats")
            and largest <= posttrain_data.MAX_IDENTICAL_TESTED_SOLUTIONS,
            "solution repetition counts disagree with packed Python or exceed the active limit",
        )
    return {
        "capability_keys_checked": len(panels),
        "capability_overlap": shared,
        "python_bodies_checked": sum(code_bodies.values()),
        "distinct_python_bodies": len(code_bodies),
        "max_python_body_repeats": largest,
        "audit_id": report["audit_id"],
        "mode": mode,
        "data_config_sha256": config_sha,
        "data_config_file_sha256": sha(data_config) if data_config is not None else None,
        "regenerated_rows": changed,
        "ledger_sha256": digests,
        "review_coverage": {
            "selected": len(report["review_rows"]),
            "sample_selected": len(report["review_rows"]) - len(report["targeted"]),
            "decided": len(reviews),
            "pending": len(report["review_rows"]) - len(reviews),
            "uncertain": sum(item["verdict"] == "uncertain" for item in reviews.values()),
            "replayed": len(touched),
        },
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
    cli.add_argument(
        "--reviews",
        type=Path,
        nargs="+",
        default=[],
        help="decision ledgers (full project replays default to the project's working reviews)",
    )
    cli.add_argument("--mode", choices=("full", "generators", "reviewed"), default="full")
    cli.add_argument(
        "--data-config", type=Path, help="check the imported source roster against this data recipe"
    )
    cli.add_argument(
        "--require-clean",
        action="store_true",
        help="require a completed blind sample, clean admissions and passing regenerated Python examples",
    )
    args = cli.parse_args()
    if args.require_clean and (args.mode != "full" or args.data_config is None):
        cli.error("--require-clean needs a full population replay and --data-config")
    try:
        result = replay(
            args.run, args.reviews, args.mode, args.data_config, require_clean=args.require_clean
        )
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    coverage = result["review_coverage"]
    incomplete = (
        not coverage["sample_selected"]
        or coverage["replayed"] < coverage["selected"]
        or coverage["uncertain"]
    )
    if incomplete:
        print(
            f"Replayed {coverage['replayed']} decisions for {coverage['selected']} selected rows. "
            f"The random sample had {coverage['sample_selected']} rows. "
            f"{coverage['uncertain']} decisions were uncertain. Semantic coverage is incomplete.",
            file=sys.stderr,
        )
    dirty = args.require_clean and (incomplete or result["excluded"] or result["regenerated_rows"])
    return 1 if dirty or result["missed"] or result["unresolved_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
