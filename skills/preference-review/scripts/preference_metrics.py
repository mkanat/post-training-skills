"""Independent fixed-pair scoring, generation outcomes and paired comparisons."""

import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import fmean, median


def folded(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def repeated_line(s):
    lines = [line.strip() for line in s.splitlines() if line.strip()]
    return len(lines) > len(set(lines))


def repeated_trigram(s):
    words = folded(s).split()
    triples = list(zip(words, words[1:], words[2:], strict=False))
    return len(triples) > len(set(triples))


def text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty string {key}")
    return value


def integer(row, key, minimum=0):
    value = row.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer {key} >= {minimum}")
    return value


def number(row, key):
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"expected finite {key}")
    return value


def check_objective(args):
    if args.objective == "raw":
        if args.beta is not None or args.gamma is not None or args.anchor:
            raise ValueError("raw diagnostics do not use beta, gamma or anchor")
    elif args.beta is None or not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("provide positive finite --beta")
    if args.objective == "simpo":
        if args.gamma is None or not math.isfinite(args.gamma) or args.gamma < 0:
            raise ValueError("provide nonnegative finite absolute --gamma")
    elif args.gamma is not None:
        raise ValueError("only SimPO uses --gamma here")
    if not math.isfinite(args.anchor) or args.anchor < 0:
        raise ValueError("anchor must be finite and nonnegative")


def check_options(args):
    check_objective(args)
    if args.required_gain is not None and (
        args.measure == "generation" or args.required_gain < 0
    ):
        raise ValueError(
            "--required-gain needs a ranking and a nonnegative count of additional wins"
        )
    if args.measure == "generation" and args.objective != "raw":
        raise ValueError("objective diagnostics require rank or both")
    if args.objective.startswith("dpo") != bool(args.reference):
        raise ValueError("supply --reference exactly for DPO variants")
    if 0 < args.resamples < 100:
        raise ValueError("use at least 100 resamples or 0 to disable")


def index(rows, role):
    keys = {}
    for line, row in enumerate(rows, 1):
        key = text(row, "id")
        if key in keys:
            raise ValueError(f"{role} line {line}: duplicate id")
        keys[key] = row
    return keys


def unique(rows, key):
    values = {text(row, key) for row in rows}
    if len(values) != 1:
        raise ValueError(f"mixed {key} identities")
    return values.pop()


def align(rows, role, roster, panel, protocol):
    records = index(rows, role)
    missing = roster.keys() - records.keys()
    extra = records.keys() - roster.keys()
    if missing or extra:
        absent = [n for n, k in enumerate(roster, 1) if k in missing]
        unknown = [n for n, k in enumerate(records, 1) if k in extra]
        raise ValueError(
            f"roster mismatch: {len(absent)} missing (roster lines {absent[:10]}), "
            f"{len(unknown)} unexpected (input lines {unknown[:10]})"
        )
    if unique(rows, "panel") != panel:
        raise ValueError("panel mismatch")
    if unique(rows, "protocol") != protocol:
        raise ValueError("protocol mismatch")
    for line, (key, row) in enumerate(records.items(), 1):
        if "case_hash" in roster[key] and text(row, "case_hash") != text(
            roster[key], "case_hash"
        ):
            raise ValueError(f"line {line}: case_hash mismatch")
        for field in ("group_id", "domain", "source", "family"):
            if field in row and row[field] != roster[key].get(field):
                raise ValueError(f"{role} line {line}: {field} mismatch")
    return unique(rows, "checkpoint"), records


def branch_scores(case, row):
    result = {}
    for branch in ("chosen", "rejected"):
        field = branch + "_tokens"
        count = integer(case, field, 1)
        if integer(row, field, 1) != count:
            raise ValueError(f"{field} disagrees with frozen roster")
        total = number(row, branch + "_sum")
        if total > 0:
            raise ValueError("expected nonpositive log-probability sums")
        result[branch + "_nll"] = -total / count
    result["mean_gap"] = result["rejected_nll"] - result["chosen_nll"]
    result["sum_gap"] = row["chosen_sum"] - row["rejected_sum"]
    return result


def contrast_loss(z):
    return max(0, -z) + math.log1p(math.exp(-abs(z)))


def evaluate(args, case, row, reference):
    measures = {}
    if args.measure != "generation":
        measures.update(branch_scores(case, row))
        gap = measures[args.ranking + "_gap"]
        measures["win"] = int(gap > 0)
        measures["tie"] = int(gap == 0)
        if "chosen_next_logp" in row or "rejected_next_logp" in row:
            chosen = number(row, "chosen_next_logp")
            rejected = number(row, "rejected_next_logp")
            if (
                chosen > 0
                or rejected > 0
                or math.exp(chosen) + math.exp(rejected) > 1 + 1e-5
            ):
                raise ValueError("invalid distinct next-token log probabilities")
            measures["first_divergence_gap"] = chosen - rejected
            measures["first_divergence_win"] = int(chosen > rejected)
            measures["chosen_next_probability"] = math.exp(chosen)
            measures["rejected_next_probability"] = math.exp(rejected)
        for key in ("stop_at_end", "stop_before_end", "entropy"):
            if key in row:
                value = number(row, key)
                if value < 0 or (key != "entropy" and value > 1):
                    raise ValueError(f"invalid {key}")
                measures[key] = value
        if args.objective != "raw":
            if reference is not None:
                field = "sum_gap" if args.objective == "dpo" else "mean_gap"
                relative = measures[field] - reference[field]
                measures["reference_relative_gap"] = relative
                z = args.beta * relative
            else:
                z = args.beta * measures["mean_gap"] - args.gamma
            if not math.isfinite(z):
                raise ValueError("nonfinite logit")
            measures["logit"] = z
            measures["clears_margin"] = int(z > 0)
            e = math.exp(-abs(z))
            measures["contrast_loss"] = contrast_loss(z)
            measures["loss"] = (
                measures["contrast_loss"] + args.anchor * measures["chosen_nll"]
            )
            measures["gap_sensitivity"] = args.beta * (e if z >= 0 else 1) / (1 + e)
    if args.measure != "rank":
        for key in ("passed", "valid_stop"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} must be true or false")
            measures[key] = int(row[key])
        measures["output_tokens"] = integer(row, "output_tokens")
        measures["pass_and_stop"] = measures["passed"] * measures["valid_stop"]
        if "generated" in row:
            answer = row["generated"]
            if not isinstance(answer, str):
                raise ValueError("generated must be a string")
            measures["empty_output"] = int(not answer.strip())
            measures["repeated_line"] = int(repeated_line(answer))
            measures["repeated_trigram"] = int(repeated_trigram(answer))
            if "chosen" in case or "rejected" in case:
                chosen, rejected = text(case, "chosen"), text(case, "rejected")
                if chosen == rejected:
                    raise ValueError("identical text alternatives")
                measures["matches_chosen"] = int(answer == chosen)
                measures["matches_rejected"] = int(answer == rejected)
                measures["matches_neither"] = int(answer not in (chosen, rejected))
                measures["partial_chosen"] = int(
                    bool(answer) and answer != chosen and chosen.startswith(answer)
                )
                measures["extended_chosen"] = int(
                    answer != chosen and answer.startswith(chosen)
                )
        if "win" in measures:
            measures["rank_and_generate"] = measures["win"] * measures["pass_and_stop"]
            measures["rank_only"] = measures["win"] * (1 - measures["pass_and_stop"])
    return measures


def text_patterns(chosen, other):
    """Describe literal relationships, without guessing which text is correct."""
    if chosen == other or not other.strip():
        return []
    patterns = []
    if chosen.startswith(other):
        patterns.append("prefix")
    if other.startswith(chosen):
        patterns.append("extension")
    if chosen.endswith(other):
        patterns.append("suffix")
    lines = chosen.splitlines()
    if len(lines) >= 2:
        if all(lines) and any(other == sep.join(lines) for sep in (" ", ", ", "; ")):
            patterns.append("joined_lines")
        if re.search(r"(?m)^[ \t]*[-*+][ \t]+\S", chosen) and not re.search(
            r"(?m)^[ \t]*[-*+][ \t]+\S", other
        ):
            patterns.append("missing_bullets")
        actual = other.splitlines()
        content = [s for s in actual if s.strip()]
        if len(actual) > len(lines) and content == [s for s in lines if s.strip()]:
            patterns.append("extra_blank_lines")
        if (
            lines[0]
            and other.startswith(lines[0] + " ")
            and "joined_lines" not in patterns
        ):
            patterns.append("continued_first_line")
        if all(s.strip() for s in lines) and 0 < len(content) < len(lines):
            if len(actual) > len(content) and content == lines[: len(content)]:
                patterns.append("truncated_with_gaps")
            if (
                len(content) >= 2
                and content[0] == lines[0]
                and content[-1] == lines[-1]
            ):
                rest = iter(lines[1:-1])
                if all(s in rest for s in content[1:-1]):
                    patterns.append("omitted_interior_lines")
    return patterns


def review_flags(case, values, observed, previous, baseline):
    """Identify cases to inspect, without treating a text difference as a grading error."""
    if "passed" not in values:
        return []
    flags = []
    if values.get("rank_only"):
        flags.append("rank_only")
    if "independent_passed" in observed:
        independent = observed["independent_passed"]
        if type(independent) is not bool:
            raise ValueError("independent_passed must be true or false")
        if independent != observed["passed"]:
            flags.append("grader_disagreement")
            flags.append(
                "independent_pass_only" if independent else "recorded_pass_only"
            )
    if values.get("matches_rejected") and values["passed"]:
        flags.append("rejection_passed")
    if values.get("matches_chosen") and not values["passed"]:
        flags.append("chosen_failed")
    if (
        "matches_neither" in values
        and values["valid_stop"]
        and not values["passed"]
        and not values["empty_output"]
    ):
        if values["matches_neither"]:
            flags.append("failed_outside_pair")
        for pattern in text_patterns(case["chosen"], observed["generated"]):
            flags.append("failed_" + pattern)
            if values["matches_neither"]:
                flags.append("unrepresented_" + pattern)
    if baseline and baseline["pass_and_stop"] != values["pass_and_stop"]:
        flags.append("gained_pass" if values["pass_and_stop"] else "lost_pass")
    if baseline and values["pass_and_stop"]:
        if baseline["passed"] and not baseline["valid_stop"]:
            flags.append("stop_only_gain")
        if baseline["pass_and_stop"] and observed.get("generated") != previous.get(
            "generated"
        ):
            flags.append("changed_passing_answer")
    return flags


def bootstrap(groups, seed, resamples):
    """Resample whole groups with replacement, retaining the case-weighted statistic."""
    totals = [(sum(groups[g]), len(groups[g])) for g in sorted(groups)]
    if len(totals) < 2 or not resamples:
        return None
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        draw = rng.choices(totals, k=len(totals))
        samples.append(sum(x for x, _ in draw) / sum(n for _, n in draw))
    samples.sort()
    low, high = (
        samples[int(0.025 * resamples)],
        samples[math.ceil(0.975 * resamples) - 1],
    )
    return {"low": low, "high": high, "degenerate": samples[0] == samples[-1]}


def summarize(rows):
    means = {key: fmean(r[key] for r in rows) for key in rows[0]}
    result = {"means": means}
    if "win" in means:
        wins = sum(r["win"] for r in rows)
        ties = sum(r["tie"] for r in rows)
        result["ranking"] = {
            "wins": wins,
            "ties": ties,
            "losses": len(rows) - wins - ties,
            "max_additional_strict_wins": len(rows) - wins,
        }
    if "output_tokens" in means:
        lengths = [r["output_tokens"] for r in rows]
        result["output_tokens"] = {"median": median(lengths), "max": max(lengths)}
    if "gap_sensitivity" in means:
        values = sorted((r["gap_sensitivity"] for r in rows), reverse=True)
        result["top_decile_sensitivity_share"] = (
            sum(values[: math.ceil(len(values) / 10)]) / sum(values)
            if sum(values)
            else None
        )
    return result


def contrast(before, after, groups, args, intervals):
    pairs = list(zip(before, after, strict=True))
    result = {
        "mean_change": {k: fmean(b[k] - a[k] for a, b in pairs) for k in before[0]}
    }
    outcomes = {}
    for metric in (
        "win",
        "clears_margin",
        "passed",
        "valid_stop",
        "pass_and_stop",
        "independent_pass_and_stop",
    ):
        if metric not in before[0]:
            continue
        deltas = defaultdict(list)
        counts = Counter()
        for (a, b), group in zip(pairs, groups, strict=True):
            delta = b[metric] - a[metric]
            deltas[group].append(delta)
            counts[delta] += 1
        outcomes[metric] = {
            "gains": counts[1],
            "losses": counts[-1],
            "unchanged": counts[0],
            "delta_ci95": bootstrap(deltas, args.seed, args.resamples)
            if intervals
            else None,
        }
    result["outcomes"] = outcomes
    if "mean_gap" in before[0]:
        improved = [(a, b) for a, b in pairs if b["mean_gap"] > a["mean_gap"]]
        result["mean_gap_increases"] = {
            "total": len(improved),
            "chosen_more_likely": sum(
                b["chosen_nll"] < a["chosen_nll"] for a, b in improved
            ),
            "chosen_unchanged_or_worse": sum(
                b["chosen_nll"] >= a["chosen_nll"] for a, b in improved
            ),
        }
    if "rank_only" in before[0]:
        transfer = Counter(
            (b["win"] - a["win"], b["pass_and_stop"] - a["pass_and_stop"])
            for a, b in pairs
        )
        result["joint_changes"] = [
            {"win_change": i, "pass_and_stop_change": j, "cases": n}
            for (i, j), n in sorted(transfer.items())
        ]
    return result


def compare(args, load):
    check_options(args)
    roster = index(load(args.roster, "roster"), "roster")
    panel = unique(roster.values(), "panel")
    if args.expected_cases is not None and args.expected_cases != len(roster):
        raise ValueError("roster size differs from --expected-cases")
    slices = defaultdict(list)
    clusters = {}
    for key, case in roster.items():
        group = text(case, "group_id")
        cluster = text(case, args.cluster_by)
        if clusters.setdefault(group, cluster) != cluster:
            raise ValueError(f"--cluster-by {args.cluster_by} splits a roster group")
        slices["all"].append(key)
        for field in ("domain", "source", "family"):
            if field in case:
                slices[field + "/" + text(case, field)].append(key)
        if args.measure != "generation":
            c = integer(case, "chosen_tokens", 1)
            r = integer(case, "rejected_tokens", 1)
            direction = "shorter" if c < r else "longer" if c > r else "equal"
            slices["chosen_length/" + direction].append(key)
    parent = load(args.parent, "parent")
    protocol = unique(parent, "protocol")
    files = {"parent": args.parent}
    files.update({f"candidate_{i}": p for i, p in enumerate(args.candidates, 1)})
    if args.reference:
        files["reference"] = args.reference
    policies = {}
    problems = []
    for role, path in files.items():
        try:
            rows = parent if role == "parent" else load(path, role)
            policies[role] = align(rows, role, roster, panel, protocol)
        except ValueError as error:
            problems.append(f"{role}: {error}")
    if problems:
        raise ValueError("\n".join(problems))
    ref_id, raw = policies.pop("reference", (None, {}))
    # A targeted sample can reveal disagreements but cannot estimate whole-panel change.
    fully_regraded = args.measure != "rank" and all(
        "independent_passed" in row
        for _, observations in policies.values()
        for row in observations.values()
    )
    reference = {key: branch_scores(roster[key], row) for key, row in raw.items()}
    result = {
        "panel": panel,
        "protocol": protocol,
        "reference": ref_id,
        "roster_basis": "observed only" if args.observed_roster else "supplied roster",
        "checkpoints": [],
    }
    base = {}
    expected_fields = None
    checkpoints = set()
    details = []
    findings = []
    for i, (role, (checkpoint, aligned)) in enumerate(policies.items()):
        if checkpoint in checkpoints:
            raise ValueError("repeated checkpoint identity in comparison")
        checkpoints.add(checkpoint)
        data = {}
        by_key = {}
        for line, (key, case) in enumerate(roster.items(), 1):
            try:
                values = evaluate(args, case, aligned[key], reference.get(key))
                flags = review_flags(
                    case,
                    values,
                    aligned[key],
                    policies["parent"][1][key],
                    base.get(key),
                )
                if fully_regraded:
                    values["independent_pass_and_stop"] = int(
                        aligned[key]["independent_passed"] and values["valid_stop"]
                    )
            except ValueError as error:
                raise ValueError(f"{role}, roster line {line}: {error}") from error
            if expected_fields is None:
                expected_fields = values.keys()
            elif values.keys() != expected_fields:
                raise ValueError(
                    "inconsistent diagnostic coverage across cases or checkpoints"
                )
            data[key] = values
            by_key[key] = flags
            if flags:
                findings.append({"roster_line": line, "role": role, "flags": flags})
            detail = {"roster_line": line, "role": role, "values": values}
            if i:
                detail["change"] = {k: v - base[key][k] for k, v in values.items()}
            details.append(detail)
        if i == 0:
            base = data
        stats = {}
        for label, keys in sorted(slices.items()):
            groups = [roster[k][args.cluster_by] for k in keys]
            selected = [data[k] for k in keys]
            entry = {
                "cases": len(keys),
                "groups": len(set(groups)),
                **summarize(selected),
            }
            counts = Counter(flag for key in keys for flag in by_key[key])
            if counts:
                entry["review_flags"] = dict(counts)
            if "passed" in selected[0]:
                entry["independent_checked"] = sum(
                    "independent_passed" in aligned[k] for k in keys
                )
            if "empty_output" in selected[0]:
                counts = Counter(aligned[k]["generated"] for k in keys)
                entry["visible_answers"] = {
                    "distinct": len(counts),
                    "most_common_count": max(counts.values()),
                }
            if i:
                entry["vs_parent"] = contrast(
                    [base[k] for k in keys],
                    selected,
                    groups,
                    args,
                    label == "all" or label.startswith("domain/"),
                )
            stats[label] = entry
        result["checkpoints"].append(
            {"role": role, "checkpoint": checkpoint, "slices": stats}
        )
    if args.required_gain is not None:
        wins = [cp["slices"]["all"]["ranking"]["wins"] for cp in result["checkpoints"]]
        required = wins[0] + args.required_gain
        result["raw_win_requirement"] = {
            "additional_wins": args.required_gain,
            "target_wins": required,
            "possible": required <= len(roster),
            "candidates": [
                {
                    "role": f"candidate_{i}",
                    "net_wins": value - wins[0],
                    "meets_count": value >= required,
                }
                for i, value in enumerate(wins[1:], 1)
            ],
        }
    return result, {"cases": details, "findings": findings}
