#!/usr/bin/env python3
"""Run the local checks supported by a project. No training, project imports or network."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from preference_inputs import GEN, RANK, ROLES, discover, loads, prepare

STAGES = {
    "pairs": ("train", "heldout", "prior"),
    "updates": ("updates", "schedule"),
    "compare": ("roster", "parent", "candidates", "reference"),
}
OPTIONS = {
    "pairs": {"expected_pairs", "sample", "seed"},
    "updates": {
        "expected_pairs",
        "expected_steps",
        "start",
        "objective",
        "beta",
        "gamma",
        "anchor",
    },
    "compare": {
        "objective",
        "beta",
        "gamma",
        "anchor",
        "ranking",
        "expected_cases",
        "required_gain",
        "resamples",
        "seed",
        "cluster_by",
    },
}
REQUIRED = {
    "train": "training pairs with their shared prompt and preference direction",
    "updates": "per-attempt global step, commit or skip status and committed pair counts",
    "roster": "an independently frozen dev roster with panel, case and group identities",
    "parent": "per-case scores or graded answers for the parent checkpoint",
}
SCRIPT = Path(__file__).with_name("audit_preferences.py")


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def options(plan, stage):
    params = plan.get("options", {}).get(stage, {})
    if not isinstance(params, dict) or set(params) - OPTIONS[stage]:
        raise ValueError(f"unknown {stage} option")
    if any(type(v) not in (str, int, float) for v in params.values()):
        raise ValueError("options must be numbers or strings")
    return [f"--{k.replace('_', '-')}={v}" for k, v in params.items()]


def execute(stage, paths, plan, target):
    """Run only the bundled standard-library audit, in an isolated working directory."""
    args = options(plan, stage)

    def file(role):
        return str(paths[role]["file"])

    if stage == "pairs":
        args = [file("train"), *args]
        if "heldout" in paths:
            args += ["--heldout", file("heldout")]
        if "prior" in paths:
            args += ["--prior", file("prior")]
    elif stage == "updates":
        args = [file("updates"), *args]
        if "schedule" in paths:
            args += ["--schedule", file("schedule")]
    else:
        policies = [s for s in paths if s == "parent" or s.startswith("candidate_")]
        shared = set.intersection(*(paths[s]["common"] for s in policies))
        ranking = (
            RANK <= shared
            and {"chosen_tokens", "rejected_tokens"} <= paths["roster"]["common"]
        )
        generation = GEN <= shared
        if not ranking and not generation:
            raise ValueError(
                "need explicit natural-log sums and scored-token counts or task verdicts, valid stops and output counts"
            )
        measure = (
            "both" if ranking and generation else "rank" if ranking else "generation"
        )
        args = [
            file("roster"),
            *(file(s) for s in policies),
            "--measure",
            measure,
            *args,
        ]
        if "reference" in paths and plan.get("options", {}).get("compare", {}).get(
            "objective"
        ) in ("dpo", "dpo-mean"):
            args += ["--reference", file("reference")]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-E",
            "-S",
            str(SCRIPT),
            stage,
            *args,
            "--out",
            str(target),
        ],
        cwd=target.parent,
        check=False,
        text=True,
        capture_output=True,
    )
    if proc.returncode:
        msg = proc.stderr.strip()
        if not msg.startswith("audit failed:"):
            msg = "the local audit could not apply these options or inputs"
        raise ValueError(msg.replace("audit failed: ", "")[:1500])
    return loads((target / "report.json").read_text(encoding="utf-8"))


def interval(ci, groups, cluster):
    if not ci:
        return " No uncertainty interval is available."
    if ci["degenerate"]:
        return " Every group resample gave the same change. This cannot establish equivalence."
    unit = "families" if cluster == "family" else "groups"
    includes_zero = (
        " This range includes no change." if ci["low"] <= 0 <= ci["high"] else ""
    )
    return (
        f" The 95% interval resampling {groups} {unit} is "
        f"{100 * ci['low']:+.1f} to {100 * ci['high']:+.1f} percentage points.{includes_zero}"
    )


PATTERNS = {
    "prefix": "early endings",
    "extension": "answers with extra text",
    "suffix": "answers missing initial text",
    "joined_lines": "answers joining separate lines",
    "missing_bullets": "answers without list markers",
    "extra_blank_lines": "answers with extra blank lines",
    "truncated_with_gaps": "early endings with extra blank lines",
    "continued_first_line": "answers adding text to the first line",
    "omitted_interior_lines": "answers omitting intermediate lines",
}


def readable_slice(label):
    name = label.partition("/")[2]
    return name if re.fullmatch(r"[\w .-]{1,64}", name) else "(see private report)"


def compare_coverage(stages, out, *, proposed=False, regraded=False):
    """Count observed failure patterns and training rejections separately on shared slices."""
    pairs = stages.get("proposal" if proposed else "pairs", {})
    evidence = stages.get("compare", {})
    if not pairs.get("completed") or not evidence.get("completed"):
        return
    comparison = pairs if proposed else evidence
    if regraded:
        if "regraded" not in evidence:
            return
        evidence = evidence["regraded"]
        comparison = comparison.setdefault("regraded", {"checks": []})
    source = "proposed" if proposed else "supplied training"
    dataset = "the proposed pairs" if proposed else "training"
    train = loads((out / pairs["report"]).read_text(encoding="utf-8"))["analysis"][
        "train"
    ]["slices"]
    checkpoints = loads((out / evidence["report"]).read_text(encoding="utf-8"))[
        "analysis"
    ]["checkpoints"]
    coverage = []
    absent = []
    for cp in checkpoints:
        role = cp["role"].replace("_", " ").capitalize()
        matched = examined = 0
        slices = cp["slices"]
        common = train.keys() & slices.keys()
        dimension = next(
            (d for d in ("family/", "domain/") if any(k.startswith(d) for k in common)),
            None,
        )
        for label in sorted(slices):
            if label != "all" and (not dimension or not label.startswith(dimension)):
                continue
            if label not in train:
                group = slices[label]
                if "pass_and_stop" in group["means"]:
                    failures = round(
                        group["cases"] * (1 - group["means"]["pass_and_stop"])
                    )
                    if failures:
                        absent.append(
                            dict(
                                role=cp["role"],
                                slice=label,
                                failed_generations=failures,
                                cases=group["cases"],
                            )
                        )
                continue
            for pattern, error in PATTERNS.items():
                failures = (
                    slices[label].get("review_flags", {}).get("failed_" + pattern, 0)
                )
                if not failures:
                    continue
                count = train[label]["rejection_patterns"].get(pattern, 0)
                total = train[label]["pairs"]
                coverage.append(
                    dict(
                        role=cp["role"],
                        slice=label,
                        pattern=pattern,
                        failed_generations=failures,
                        training_rejections=count,
                        training_pairs=total,
                    )
                )
                if label != "all" or dimension is None:
                    examined += 1
                    matched += count > 0
                if count == 0 and (label != "all" or dimension is None):
                    location = "" if label == "all" else " in " + readable_slice(label)
                    comparison["checks"].append(
                        f"{role}{location} failed in {failures} {'case' if failures == 1 else 'cases'} involving {error}. The same text pattern appears in 0/{total} {source} rejections. Verify coverage and build independent training examples if missing."
                    )
        if examined:
            unit = dimension.rstrip("/") if dimension else "overall"
            comparison.setdefault("coverage_summary", {})[cp["role"]] = dict(
                by=unit, examined=examined, matched=matched, missing=examined - matched
            )
            scope = (
                f"within shared {unit} labels"
                if dimension
                else "across all tasks, without shared task labels"
            )
            comparison["checks"].append(
                f"{role} had a matching rejection in {dataset} for {matched}/{examined} observed failure patterns {scope}. "
                "A text match can still miss the underlying error. Check meaning and frequency separately."
            )
    if coverage:
        comparison["coverage"] = coverage
    if absent:
        comparison["missing_training_slices"] = absent
        for row in sorted(absent, key=lambda r: r["failed_generations"], reverse=True)[
            :8
        ]:
            role = row["role"].replace("_", " ").capitalize()
            label = row["slice"]
            comparison["checks"].append(
                f"{role} failed on {row['failed_generations']}/{row['cases']} generations in "
                f"{label.partition('/')[0]} {readable_slice(label)}. No {source} pairs carry that label. "
                "Check label mappings and whether these tasks should be held out."
            )


def generation_checks(cp, role):
    """Surface within-checkpoint failures even without any measured change."""
    slices = cp["slices"]
    item = slices["all"]
    flags = item.get("review_flags", {})
    if not flags:
        return []
    lines = []
    if flags.get("rank_only"):
        wins = item["ranking"]["wins"]
        noun = "ranking win" if wins == 1 else "ranking wins"
        lines.append(
            f"{role} failed to produce a passing answer with a valid stop on {flags['rank_only']} of {wins} {noun}."
        )
    for pattern, description in PATTERNS.items():
        flag = "unrepresented_" + pattern
        if flags.get(flag):
            lines.append(
                f"{role} had {flags[flag]} {'failure' if flags[flag] == 1 else 'failures'} involving {description} with valid stops that differ from the offered rejection."
            )
    if flags.get("failed_outside_pair"):
        lines.append(
            f"{role} had {flags['failed_outside_pair']} nonempty failures with valid stops that matched neither alternative. Inspect missing contrasts before tuning the objective."
        )
    if flags.get("stop_only_gain"):
        lines.append(
            f"{role} gained {flags['stop_only_gain']} through valid stopping alone under the recorded content grade."
        )
    if flags.get("changed_passing_answer"):
        lines.append(
            f"{role} had {flags['changed_passing_answer']} answers that changed while still passing. Verify correctness on these cases too."
        )
    if flags.get("grader_disagreement"):
        lines.append(
            f"{role}'s recorded grade disagreed with the independent check on {flags['grader_disagreement']} of {item['independent_checked']} regraded cases. "
            f"Only the recorded grader passed {flags.get('recorded_pass_only', 0)} and only the independent grader passed {flags.get('independent_pass_only', 0)}. Resolve these before claiming a gain."
        )
    if flags.get("rejection_passed") or flags.get("chosen_failed"):
        lines.append(
            f"{role} passed on {flags.get('rejection_passed', 0)} exact rejections and failed on {flags.get('chosen_failed', 0)} exact chosen answers. Reconcile the labels with the grader."
        )
    dimension = "family" if any(k.startswith("family/") for k in slices) else "domain"
    patterns = []
    for label, group in slices.items():
        if not label.startswith(dimension + "/"):
            continue
        issues = group.get("review_flags", {})
        if not issues.get("rank_only"):
            continue
        n = group["cases"]
        name = readable_slice(label)
        wins = group["ranking"]["wins"]
        successes = round(n * group["means"]["pass_and_stop"])
        misses = issues["rank_only"]
        patterns.append(
            (
                misses / wins,
                misses,
                f"{role} in {dimension} {name} had {wins}/{n} ranking wins and {successes}/{n} successful generations. Generation failed on {misses} of those wins.",
            )
        )
    lines += [s for _, _, s in sorted(patterns, reverse=True)[:8]]
    lines.append(
        "Inspect compare/findings.jsonl by checkpoint role and roster line. Treat these flags as leads for review."
    )
    return lines


def describe(report):
    data = report["analysis"]
    if report["mode"] == "pairs":
        t = data["train"]
        total = t["slices"]["all"]
        n = total["pairs"]
        votes = (total["votes"] or {}).get("pairs_with_votes", 0)
        ratings = sum(
            s["available"] for s in (total["rating_gaps_by_source"] or {}).values()
        )
        lines = [
            f"{n} training pairs, {total['distinct_prompts']} distinct prompts. The duplicate and text checks flagged {t['flagged_rows']} rows. Votes on {votes} pairs, ratings on {ratings}."
        ]
        if votes:
            v = total["votes"]
            lines.append(
                f"Both answers received votes on {v['both_sides_supported']} training pairs and the rejected answer led on {v['rejected_leads']}."
            )
        if ratings:
            gaps = list(total["rating_gaps_by_source"].values())
            lines.append(
                f"Ratings favored the rejected answer on {sum(r['reversed'] for r in gaps)} training pairs and tied on {sum(r['ties'] for r in gaps)}. Verify the direction of each rating scale."
            )
        for split, label in (("train", "Training"), ("heldout", "Development")):
            if not data[split]:
                continue
            if prior := data.get("prior_overlap"):
                hits = prior[split]
                lines.append(
                    f"Against {prior['user_turns']} supplied earlier user turns, "
                    f"{hits['exact_rows']}/{hits['pairs']} {label.lower()} pairs share an exact turn "
                    f"and {hits['folded_rows']} match after folding, including exact matches."
                )
                if hits["folded_rows"]:
                    lines.append(
                        "Check development independence before using these scores."
                        if split == "heldout"
                        else "Check whether reusing earlier prompts in preference training was intentional."
                    )
            features = data[split]["slices"]["all"]["features"]
            for cue, unit in (
                ("shorter_tokens", "tokens"),
                ("shorter_chars", "characters"),
            ):
                if cue not in features:
                    continue
                vals = features[cue]
                lines.append(
                    f"By {unit}, the chosen {label.lower()} answer was longer in {vals['losses']}, shorter in {vals['wins']} and equal in {vals['ties']} pairs."
                )
            for key, v in features.items():
                size = data[split]["slices"]["all"]["pairs"]
                if (
                    key.startswith("custom.")
                    or size < 2
                    or max(v["wins"], v["losses"]) != size
                ):
                    continue
                if key.startswith("shorter_"):
                    direction = "shorter" if v["wins"] else "longer"
                    unit = "token" if key == "shorter_tokens" else "character"
                    lines.append(
                        f"Choosing the {direction} answer by {unit} count predicts all {size} {label.lower()} labels."
                    )
                else:
                    side = "chosen" if v["wins"] else "rejected"
                    lines.append(
                        f"The {key.replace('_', ' ')} rule selects the {side} answer on all {size} {label.lower()} pairs."
                    )
        if data["overlap"]:
            lines.append(
                f"The splits share {data['overlap']['prompt']['distinct_shared']} exact prompts and {data['overlap']['folded_prompt']['distinct_shared']} folded prompts."
            )
        return lines
    if report["mode"] == "updates":
        t = data["committed"]
        lines = [
            f"{data['attempts']} attempts, {t['stepped']} committed, {data['skipped']} skipped, {t['pairs']} pair exposures."
        ]
        if data["schedule"]:
            lines.append(
                f"Scheduled scored-token counts matched on {data['schedule']['steps_checked']} committed updates. Equal counts alone cannot prove row identity."
            )
        if "absolute_margin_error" in data["metrics"]:
            metrics = data["metrics"]
            lines.append(
                f"Maximum absolute SimPO margin error was {metrics['absolute_margin_error']['max']:.4g}. Minimum reported loss minus its theoretical lower bound was {metrics['loss_minus_lower_bound']['min']:.4g}."
            )
        return lines
    lines = []
    labels = {
        "win": "Strict ranking",
        "valid_stop": "Valid stops",
        "pass_and_stop": "Passing with a valid stop",
        "independent_pass_and_stop": "Passing the independent check with a valid stop",
    }
    for cp in data["checkpoints"]:
        item = cp["slices"]["all"]
        n = item["cases"]
        values = []
        if "ranking" in item:
            values.append(f"{item['ranking']['wins']}/{n} strict ranking wins")
        for key, label in (
            ("valid_stop", "valid stops"),
            ("pass_and_stop", "grade passes with valid stop"),
            ("independent_pass_and_stop", "independent passes with valid stop"),
        ):
            if key in item["means"]:
                values.append(f"{round(item['means'][key] * n)}/{n} {label}")
        role = cp["role"].replace("_", " ").capitalize()
        lines.append(f"{role} had " + ", ".join(values) + ".")
        if (
            item.get("independent_checked")
            and "independent_pass_and_stop" not in item["means"]
        ):
            lines.append(
                f"{role} has independent grades for {item['independent_checked']}/{n} cases. Whole-panel change needs all cases at each checkpoint."
            )
        lines.extend(generation_checks(cp, role))
        if cp["role"] == "parent" and "ranking" in item:
            more = item["ranking"]["max_additional_strict_wins"]
            lines.append(
                f"At most {more} additional strict wins are possible on this roster."
            )
        if "vs_parent" in item:
            for metric, outcome in item["vs_parent"]["outcomes"].items():
                if metric not in labels:
                    continue
                tail = interval(
                    outcome["delta_ci95"],
                    item["groups"],
                    report["options"]["cluster_by"],
                )
                change = 100 * item["vs_parent"]["mean_change"][metric]
                lines.append(
                    f"{labels[metric]} improved on {outcome['gains']} and regressed on {outcome['losses']} of {n} cases ({change:+.1f} percentage points).{tail}"
                )
            changes = item["vs_parent"]["mean_change"]
            if changes.get("win", 0) > 0:
                for metric, grader in (
                    ("pass_and_stop", "recorded"),
                    ("independent_pass_and_stop", "independent"),
                ):
                    outcome = item["vs_parent"]["outcomes"].get(metric)
                    if outcome and outcome["gains"] <= outcome["losses"]:
                        trend = "declined" if outcome["gains"] < outcome["losses"] else "was unchanged"
                        lines.append(
                            f"{role} improved ranking while generation success {trend} "
                            f"under the {grader} grader. A ranking gain alone cannot "
                            "establish better generated answers."
                        )
    if data.get("raw_win_requirement", {}).get("possible") is False:
        lines.append("The requested ranking gain is impossible on this roster.")
    return lines


def check_families(paths, plan, out, report, result):
    """Show sensitivity to repeated templates without changing the primary comparison."""
    opts = report["options"]
    checkpoints = report["analysis"]["checkpoints"]
    if (
        len(checkpoints) < 2
        or not opts["resamples"]
        or opts["cluster_by"] != "group_id"
        or "family" not in paths["roster"]["common"]
    ):
        return
    slices = checkpoints[0]["slices"]
    families = sum(key.startswith("family/") for key in slices)
    if families == 1:
        result["gaps"].append(
            "Only one task family is represented. Transfer to other families is unmeasured."
        )
        return
    if families == slices["all"]["cases"]:
        return
    params = plan.get("options", {}).get("compare", {}) | {"cluster_by": "family"}
    try:
        sensitivity = execute(
            "compare", paths, {"options": {"compare": params}}, out / "compare-family"
        )
    except (OSError, ValueError) as exc:
        result["gaps"].append(f"Could not resample complete families. {exc}")
        return
    result["family_report"] = "compare-family/report.json"
    result["checks"].append(
        f"Repeating the comparison with {families} whole task families accounts for related prompts. These intervals do not cover variation across training runs or grader errors."
    )
    for cp in sensitivity["analysis"]["checkpoints"][1:]:
        item = cp["slices"]["all"]
        role = cp["role"].replace("_", " ").capitalize()
        for metric, label in (
            ("win", "ranking"),
            ("valid_stop", "valid stops"),
            ("pass_and_stop", "grade passes with a valid stop"),
            ("independent_pass_and_stop", "independent passes with a valid stop"),
        ):
            outcome = item["vs_parent"]["outcomes"].get(metric)
            if (
                outcome
                and outcome["delta_ci95"]
                and not outcome["delta_ci95"]["degenerate"]
            ):
                result["checks"].append(
                    f"{role} {label}."
                    + interval(outcome["delta_ci95"], item["groups"], "family")
                )


def check_regrades(paths, plan, out, report, result):
    """Rebuild findings on the same answers when complete independent grades differ."""
    groups = [c["slices"]["all"] for c in report["analysis"]["checkpoints"]]
    if not all("independent_pass_and_stop" in g["means"] for g in groups):
        return
    if not any(g.get("review_flags", {}).get("grader_disagreement") for g in groups):
        return
    regraded = paths.copy()
    for key, info in paths.items():
        if key != "parent" and not key.startswith("candidate_"):
            continue
        original = info["file"]
        updated = original.with_suffix(".regraded.jsonl")
        with (
            original.open(encoding="utf-8") as source,
            updated.open("x", encoding="utf-8") as target,
        ):
            for line in source:
                row = loads(line)
                row["passed"] = row.pop("independent_passed")
                print(json.dumps(row, allow_nan=False), file=target)
        regraded[key] = dict(info, file=updated)
    # Uncertainty intervals for the independent grades already appear in the original reports.
    params = plan.get("options", {}).get("compare", {}) | {"resamples": 0}
    findings = execute(
        "compare", regraded, {"options": {"compare": params}}, out / "compare-regraded"
    )
    checks = []
    for cp in findings["analysis"]["checkpoints"]:
        role = cp["role"].replace("_", " ").capitalize()
        checks.extend(
            line.replace("compare/findings.jsonl", "compare-regraded/findings.jsonl")
            for line in generation_checks(cp, role)
        )
    result["regraded"] = {"report": "compare-regraded/report.json", "checks": checks}


def review(stage, plan, ambiguous, root, out, scratch, limits):
    result = {"completed": False, "inputs": {}, "checks": [], "gaps": []}
    gaps = result["gaps"]
    paths = {}
    blocked = False
    for role in STAGES[stage]:
        required = role in REQUIRED
        if role in ambiguous:
            gaps.append(
                f"Resolve competing {role} files using run configuration and artifact identity."
            )
            blocked |= required or role == "candidates"
            continue
        if role not in plan:
            if required:
                gaps.append("Locate " + REQUIRED[role] + ".")
                blocked = True
            continue
        specs = plan[role] if role == "candidates" else [plan[role]]
        if not isinstance(specs, list) or not specs:
            raise ValueError("candidates must be a nonempty list")
        for i, spec in enumerate(specs, 1):
            key = f"candidate_{i}" if role == "candidates" else role
            provenance = []
            result["inputs"][key] = provenance
            kind = "scores" if role in ("parent", "candidates", "reference") else role
            path = scratch / (key + ".jsonl")
            try:
                proof = prepare(root, spec, kind, path, provenance, limits)
            except (
                OSError,
                ValueError,
                TypeError,
                OverflowError,
                EOFError,
                RecursionError,
            ) as e:
                reason = (
                    str(e)
                    if isinstance(e, ValueError)
                    else "unsupported or unreadable export"
                )
                gaps.append(f"{key}: {reason}")
                blocked |= required or role == "candidates"
                continue
            paths[key] = dict(proof, file=path)
            if proof["local_ids"]:
                result["checks"].append(
                    f"{key} uses {proof['local_ids']} content-based local IDs for sampling only."
                )
    if (
        stage == "updates"
        and "updates" in paths
        and "stepped" not in paths["updates"]["common"]
    ):
        gaps.append(
            "Interval summaries cannot establish committed exposure. Locate global attempt outcomes and pair counts."
        )
        blocked = True
    if (
        stage == "compare"
        and "reference" in paths
        and plan.get("options", {}).get("compare", {}).get("objective")
        not in ("dpo", "dpo-mean")
    ):
        gaps.append(
            "Reference rows were available but unused. Verify the objective and reference identity before computing relative scores."
        )
    if blocked:
        return result
    subset = False
    for role, files in result["inputs"].items():
        missing = sum(len(i.get("blank_rows", [])) for i in files)
        if missing:
            subset = True
            original = sum(i["rows"] for i in files)
            result["checks"].insert(
                0,
                f"Partial analysis only. {missing} of {original} {role} rows have blank text. See blank_rows for source locations.",
            )
            gaps.append(
                "Verify why blank examples exist and how the project handles them before interpreting subset results."
            )
    folder = stage + "-subset" if subset else stage
    try:
        report = execute(stage, paths, plan, out / folder)
    except (OSError, ValueError) as exc:
        gaps.append(str(exc))
        return result
    result.update(completed=not subset, report=f"{folder}/report.json")
    result["checks"] += describe(report)
    if stage == "pairs":
        result["answer_diversity"] = {
            k: v["diversity"] for k, v in paths.items() if k != "prior"
        }
        for k, v in paths.items():
            for branch, d in v["diversity"].items():
                if d["most_frequent"] > 1:
                    result["checks"].append(
                        f"The most frequent {branch} answer in {k} appears in {d['most_frequent']} of {v['count']} pairs."
                    )
    if stage == "pairs" and "heldout" not in paths:
        gaps.append("Cross-split overlap needs a separate development pair export.")
    if stage == "pairs" and "prior" not in paths:
        gaps.append(
            "If the parent had prior training on relevant prompts, locate its user turns or check overlap directly in the packed data."
        )
    if stage == "compare":
        check_families(paths, plan, out, report, result)
        if result["completed"]:
            check_regrades(paths, plan, out, report, result)
        if len(report["analysis"]["checkpoints"]) == 1:
            gaps.append(
                "Parent screen only. Locate comparable results for a later checkpoint to measure change."
            )
        if report["options"]["measure"] == "rank":
            gaps.append(
                "Ranking only. Locate graded free generations with stop flags and lengths on these prompts."
            )
        elif report["options"]["measure"] == "generation":
            gaps.append(
                "Generation only. Fixed-pair ranking needs scored sums and counts for both answers and matching counts on the frozen roster."
            )
        if report["options"]["measure"] != "rank":
            first = report["analysis"]["checkpoints"][0]["slices"]["all"]
            if "visible_answers" not in first:
                gaps.append(
                    "Locate visible answers keyed by case to inspect unchanged grades and missing contrasts."
                )
            elif "matches_chosen" not in first["means"]:
                gaps.append(
                    "Locate both answer texts on the roster to check whether actual failures match the offered rejections."
                )
            if any(
                c["slices"]["all"]["independent_checked"] < first["cases"]
                for c in report["analysis"]["checkpoints"]
            ):
                gaps.append(
                    "Independent correctness checks are incomplete. Test wrong answers that preserve the required format or signature and regrade changed answers, including stable passes."
                )
    return result


def check_proposal(plan, stages, root, out, scratch, limits):
    """Recheck a proposed dataset without reassigning any checkpoint or update."""
    trial = plan["proposal"].copy()
    if "heldout" in plan:
        trial["heldout"] = plan["heldout"]
    folder = out / "proposal"
    folder.mkdir(mode=0o700)
    normalized = scratch / "proposal"
    normalized.mkdir(mode=0o700)
    result = review("pairs", trial, {}, root, folder, normalized, limits)
    stages["proposal"] = result
    if "report" in result:
        result["report"] = "proposal/" + result["report"]
    result["checks"].insert(
        0,
        "These proposed pairs are a separate coverage check. The historical training inputs and checkpoint results are unchanged.",
    )
    if "compare" not in stages:
        return
    if not stages["compare"]["completed"]:
        result["gaps"].append(
            "Matched generation evidence is needed to check coverage of observed failures."
        )
        return
    expected = stages["pairs"]["inputs"].get("heldout")
    if expected and expected != result["inputs"].get("heldout"):
        result["completed"] = False
        result["gaps"].append(
            "Development inputs changed between checks. Verify the frozen files."
        )
        return
    compare_coverage(stages, out, proposed=True)
    compare_coverage(stages, out, proposed=True, regraded=True)
    if result["completed"] and not result.get("coverage"):
        result["checks"].append(
            "No comparable text patterns were measured. Inspect generation evidence, grading and task labels before inferring coverage."
        )


def private_destination(root):
    """Keep prior plans discoverable by project without implicitly trusting/reusing them."""
    key = hashlib.sha256(os.fsencode(root)).hexdigest()
    try:
        state = os.environ.get("XDG_STATE_HOME")
        base = (
            Path(state)
            if state and Path(state).is_absolute()
            else Path.home() / ".local/state"
        )
        history = base / "preference-review" / key
        if history.resolve().is_relative_to(root):
            raise ValueError("history must stay outside the project")
        for directory in (history.parent, history):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if directory.is_symlink() or (
                os.name == "posix"
                and (
                    directory.stat().st_uid != os.getuid()
                    or directory.stat().st_mode & 0o077
                )
            ):
                raise ValueError("history is not private")
        previous = max(
            (
                p
                for p in history.glob("run-*")
                if not p.is_symlink()
                and (p / "review.json").is_file()
                and not (p / "review.json").is_symlink()
            ),
            key=lambda p: (p / "review.json").stat().st_mtime_ns,
            default=None,
        )
        out = Path(tempfile.mkdtemp(dir=history, prefix="run-"))
        return out, "history", previous.name if previous else None
    except (ValueError, OSError, RuntimeError):
        return Path(tempfile.mkdtemp(prefix="preference-review-")), "temporary", None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project or local export directory",
    )
    cli.add_argument(
        "--out",
        type=Path,
        help="Fresh private directory, defaults to local per-project history",
    )
    cli.add_argument(
        "--plan", type=Path, help="Explicit JSON file bindings instead of discovery"
    )
    cli.add_argument(
        "--proposal",
        type=Path,
        help="Separate JSON training-pair plan to check against the same dev results",
    )
    cli.add_argument("--scope", choices=["all", *STAGES], default="all")
    cli.add_argument(
        "--max-mib", type=int, default=64, help="Maximum input MiB per role"
    )
    cli.add_argument(
        "--max-rows", type=int, default=100000, help="Maximum input rows per role"
    )
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    if not root.is_dir() or min(args.max_mib, args.max_rows) < 1:
        raise ValueError("need a project directory and positive input limits")
    stages = list(STAGES) if args.scope == "all" else [args.scope]
    hints, ambiguous = [], {}
    if args.proposal and (not args.plan or "pairs" not in stages):
        raise ValueError("--proposal requires --plan and scope all or pairs")
    if args.plan:
        plan = loads(args.plan.read_text(encoding="utf-8"))
        if not isinstance(plan, dict) or set(plan) - set(ROLES) - {
            "options",
            "proposal",
        }:
            raise ValueError("unknown plan role")
        if args.proposal:
            if "proposal" in plan:
                raise ValueError("choose one proposal")
            plan["proposal"] = loads(args.proposal.read_text(encoding="utf-8"))
        if "proposal" in plan:
            trial = plan["proposal"]
            if (
                not isinstance(trial, dict)
                or "train" not in trial
                or set(trial) - {"train", "prior", "options"}
                or not isinstance(trial.get("options", {}), dict)
                or set(trial.get("options", {})) - {"pairs"}
            ):
                raise ValueError(
                    "a proposal needs train and accepts only prior and pairs options"
                )
            options(trial, "pairs")
        params = plan.get("options", {})
        if not isinstance(params, dict) or set(params) - set(STAGES):
            raise ValueError("expected options by audit stage")
        for stage in params:
            options(plan, stage)
    else:
        roles = {role for stage in stages for role in STAGES[stage]}
        plan, hints, ambiguous = discover(root, roles)
    if args.out:
        out = args.out.resolve()
        out.mkdir(mode=0o700, parents=True)
        storage, previous = "explicit", None
    else:
        out, storage, previous = private_destination(root)
    limits = {"bytes": args.max_mib * 1024 * 1024, "rows": args.max_rows}
    save(out / "plan.json", plan)
    results = {}
    with tempfile.TemporaryDirectory(dir=out) as temp:
        for stage in stages:
            results[stage] = review(
                stage, plan, ambiguous, root, out, Path(temp), limits
            )
        compare_coverage(results, out)
        compare_coverage(results, out, regraded=True)
        if "proposal" in plan and "pairs" in stages:
            check_proposal(plan, results, root, out, Path(temp), limits)
    state = {
        "version": 1,
        "scope": args.scope,
        "storage": storage,
        "previous_review": previous,
        "limits": limits,
        "stages": results,
        "other_candidates": hints,
        "ambiguous": ambiguous,
        "scripts": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                Path(__file__).with_name("preference_inputs.py"),
            ]
        },
    }
    save(out / "review.json", state)
    summary = ["# Preference evidence", ""]
    if storage == "temporary":
        summary += [
            "Private history is unavailable. This report is temporary. Retain it in approved private storage for future reviews.",
            "",
        ]
    if previous:
        summary += [
            "A previous review of this directory is available. Check its plan and notes before requesting data. No previous settings were applied automatically.",
            "",
        ]
    if "inventory" in ambiguous:
        summary += [ambiguous["inventory"], ""]
    if hints:
        summary += [
            "Inspect unclassified candidate paths in review.json before requesting data.",
            "",
        ]
    for stage, details in results.items():
        status = (
            "ran"
            if details["completed"]
            else "partial"
            if "report" in details
            else "pending"
        )
        summary += [f"## {stage} • {status}", ""]
        summary += ["- " + s for s in details["checks"]]
        summary += ["- " + s.replace("\n", "\n  ") for s in details["gaps"]]
        if details.get("regraded", {}).get("checks"):
            summary += ["", "### Independent grades on these same answers", ""]
            summary += ["- " + s for s in details["regraded"]["checks"]]
        summary.append("")
    summary += [
        "Verify the resolved inputs, label direction and grader before interpreting any result. This report makes no promotion decision."
    ]
    output = "\n".join(summary) + "\n"
    (out / "summary.md").write_text(output, encoding="utf-8")
    print(output)
    print(out / "review.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RecursionError) as e:
        sys.exit(f"review failed: {e}")
