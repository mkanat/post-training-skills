#!/usr/bin/env python3
"""Reproducible diagnostics for local preference JSONL exports. Python 3.10+."""

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from preference_metrics import (
    check_objective,
    compare,
    contrast_loss,
    folded,
    integer,
    number,
    repeated_line,
    repeated_trigram,
    text,
    text_patterns,
)


def unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def finite_float(raw):
    result = float(raw)
    if not math.isfinite(result):
        raise ValueError("nonfinite JSON number")
    return result


def read(path, role, inventory):
    """Fingerprint the exact decompressed data consumed, including newlines."""
    digest = hashlib.sha256()
    records = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                obj = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=unique_keys,
                    parse_constant=finite_float,
                    parse_float=finite_float,
                )
                if not isinstance(obj, dict):
                    raise ValueError("expected an object")
            except ValueError as error:
                raise ValueError(f"{role} line {line}: {error}") from error
            records.append(obj)
    if not records:
        raise ValueError(f"{role} is empty")
    inventory.append(
        {"role": role, "lines": len(records), "sha256": digest.hexdigest()}
    )
    return records


def cues(answer):
    stripped = answer.strip()
    match = re.search(r"(?m)^\s*def\s+\w+\s*\(([^()\n]*)\)", answer)
    return {
        "shorter_chars": -len(answer),
        "fewer_lines": -len(answer.splitlines()),
        "initial_uppercase": stripped[:1].isupper(),
        "ends_in_punctuation": stripped.endswith((".", "!", "?", "。", "！", "？")),
        "more_punctuation": sum(
            unicodedata.category(c).startswith("P") for c in answer
        ),
        "code_fence": chr(96) * 3 in answer,
        "blank_line": bool(re.search(r"\n[ \t]*\n", answer)),
        "repeated_line": repeated_line(answer),
        "repeated_trigram": repeated_trigram(answer),
        "python_parameters": (
            sum(bool(arg.strip()) for arg in match[1].split(",")) if match else None
        ),
    }


def advantages(row):
    left, right = cues(row["chosen"]), cues(row["rejected"])
    if "chosen_tokens" in row or "rejected_tokens" in row:
        left["shorter_tokens"] = -integer(row, "chosen_tokens", 1)
        right["shorter_tokens"] = -integer(row, "rejected_tokens", 1)
    extra = row.get("features", {})
    if not isinstance(extra, dict):
        raise ValueError("features must map names to two finite measurements")
    for key, values in extra.items():
        if not key.strip() or not isinstance(values, list) or len(values) != 2:
            raise ValueError("expected named [chosen, rejected] measurements")
        left["custom." + key], right["custom." + key] = [
            number({"feature": v}, "feature") for v in values
        ]
    return {
        name: (value > right[name]) - (value < right[name])
        for name, value in left.items()
        if value is not None and right[name] is not None
    }


class Slice:
    def __init__(self):
        self.n = 0
        self.features = defaultdict(Counter)
        self.votes = Counter()
        self.gaps = defaultdict(list)
        self.prompts = Counter()
        self.groups = Counter()
        self.rejections = Counter()

    def add(self, row, signals, patterns):
        self.n += 1
        self.prompts[row["prompt"]] += 1
        self.rejections.update(patterns)
        if "group_id" in row:
            self.groups[text(row, "group_id")] += 1
        for name, direction in signals.items():
            self.features[name][direction] += 1
        if "chosen_score" in row or "rejected_score" in row:
            gap = number(row, "chosen_score") - number(row, "rejected_score")
            if not math.isfinite(gap):
                raise ValueError("nonfinite rating gap")
            self.gaps[text(row, "source")].append(gap)
        if "votes" in row:
            votes = row["votes"]
            allowed = {"chosen", "rejected", "tie", "both_bad", "invalid"}
            if not isinstance(votes, dict) or set(votes) - allowed:
                raise ValueError("invalid vote fields")
            counts = Counter({k: integer(votes, k) for k in votes})
            self.votes["pairs_with_votes"] += 1
            self.votes["no_decisive_vote"] += not (
                counts["chosen"] + counts["rejected"]
            )
            self.votes["both_sides_supported"] += (
                min(counts["chosen"], counts["rejected"]) > 0
            )
            self.votes["rejected_leads"] += counts["rejected"] > counts["chosen"]
            self.votes.update(counts)

    def report(self):
        features = {}
        for name, counts in sorted(self.features.items()):
            n = counts.total()
            features[name] = {
                "available": n,
                "wins": counts[1],
                "ties": counts[0],
                "losses": counts[-1],
                "half_tie_accuracy": (counts[1] + 0.5 * counts[0]) / n,
                "decisive": n - counts[0],
            }
        return {
            "pairs": self.n,
            "distinct_prompts": len(self.prompts),
            "rejection_patterns": dict(self.rejections),
            "rows_with_group": self.groups.total(),
            "distinct_groups": len(self.groups),
            "largest_group": max(self.groups.values(), default=None),
            "features": features,
            "votes": dict(self.votes) or None,
            "rating_gaps_by_source": {
                source: {
                    "available": len(values),
                    "ties": values.count(0),
                    "reversed": sum(gap < 0 for gap in values),
                    "min": min(values),
                    "max": max(values),
                    "mean": math.fsum(values) / len(values),
                }
                for source, values in self.gaps.items()
            }
            or None,
        }


def sample_lines(rows, split, seed, sample_size):
    """Select the same private line numbers for manual review and fixed rescoring."""
    ranks = defaultdict(list)
    for line, row in enumerate(rows, 1):
        source = row.get("source", "(unknown)")
        key = hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()
        ranks[source].append((key, line))
    return [
        {"split": split, "source": source, "line": line}
        for source, ranked in sorted(ranks.items())
        for _, line in sorted(ranked)[:sample_size]
    ]


def audit_pairs(rows, split, seed, sample_size):
    slices = defaultdict(Slice)
    indexes = defaultdict(dict)
    issues = Counter()
    findings = []
    seen = set()
    for line, row in enumerate(rows, 1):
        try:
            key = text(row, "id")
            if key in seen:
                raise ValueError("duplicate id")
            seen.add(key)
            prompt, chosen, rejected = [
                text(row, k) for k in ("prompt", "chosen", "rejected")
            ]
            source = text(row, "source") if "source" in row else "(unknown)"
            signals = advantages(row)
            patterns = text_patterns(chosen, rejected)
            slices["all"].add(row, signals, patterns)
            slices["source/" + source].add(row, signals, patterns)
            for field in ("domain", "family"):
                if field in row:
                    slices[field + "/" + text(row, field)].add(row, signals, patterns)
            if "shorter_tokens" in signals:
                group = {-1: "longer", 0: "equal", 1: "shorter"}[
                    signals["shorter_tokens"]
                ]
                slices["chosen_length/" + group].add(row, signals, patterns)
        except ValueError as error:
            raise ValueError(f"{split} line {line}: {error}") from error
        fields = {
            "id": key,
            "prompt": prompt,
            "folded_prompt": folded(prompt),
            "pair": (prompt, *sorted((chosen, rejected))),
            "oriented": (prompt, chosen, rejected),
        }
        for field in ("group_id", "family"):
            if field in row:
                fields[field] = row[field]
        flags = {}
        if chosen == rejected:
            flags["identical"] = line
        elif folded(chosen) == folded(rejected):
            flags["only_case_or_spacing_or_unicode"] = line
        reverse = (prompt, rejected, chosen)
        if chosen != rejected and reverse in indexes["oriented"]:
            flags["reversed_label"] = indexes["oriented"][reverse]
        for field, value in fields.items():
            peer = indexes[field].setdefault(value, line)
            if peer != line and field in ("oriented", "prompt"):
                flags["repeated_" + field] = peer
        if flags:
            findings.append({"split": split, "line": line, "witness_lines": flags})
            issues.update(flags.keys())
    sample = sample_lines(rows, split, seed, sample_size) if sample_size else []
    summary = {
        "slices": {k: v.report() for k, v in sorted(slices.items())},
        "flagged_rows": len(findings),
        "issue_counts": dict(issues),
    }
    return summary, indexes, sample, findings


def blind_review(rows, sample, args, load):
    """Generate a private form or map completed, independently reviewed ballots back."""
    if not sample:
        raise ValueError("a review requires a positive --sample")
    form, mapping = {}, {}
    for selection in sample:
        line = selection["line"]
        row = rows[line - 1]
        chosen, rejected = row["chosen"], row["rejected"]
        identity = [args.seed, row["id"], row["prompt"], chosen, rejected]
        digest = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode()
        ).digest()
        # Keep the ordering bit out of the opaque identifier shown to the reviewer.
        side = "A" if digest[0] % 2 else "B"
        item = digest[1:].hex()
        a, b = (chosen, rejected) if side == "A" else (rejected, chosen)
        form[item] = dict(item=item, prompt=row["prompt"], A=a, B=b, verdict=None)
        mapping[item] = (line, side, selection["source"])
    if args.review_form:
        return {"items": len(form)}, {"review_form": [form[k] for k in sorted(form)]}
    votes = defaultdict(Counter)
    if len({p.resolve() for p in args.decisions}) != len(args.decisions):
        raise ValueError("repeated review file")
    for i, path in enumerate(args.decisions, 1):
        seen = set()
        for index, ballot in enumerate(load(path, f"review_{i}"), 1):
            key = text(ballot, "item")
            if key not in form or key in seen:
                raise ValueError(f"review {i} line {index}: unknown or duplicate item")
            seen.add(key)
            if any(
                k in ballot and ballot[k] != form[key][k] for k in ("A", "B", "prompt")
            ):
                raise ValueError(f"review {i} line {index}: changed content")
            decision = text(ballot, "verdict")
            if decision in ("A", "B"):
                decision = "chosen" if decision == mapping[key][1] else "rejected"
            elif decision not in ("tie", "both_bad", "uncertain", "invalid"):
                raise ValueError(f"review {i} line {index}: unknown verdict")
            votes[key][decision] += 1
        if len(seen) != len(form):
            raise ValueError(f"review {i}: {len(form) - len(seen)} missing ballots")
    slices = defaultdict(Counter)
    results = []
    for key, (line, _, source) in mapping.items():
        counts = votes[key]
        results.append({"line": line, "source": source, "votes": dict(counts)})
        for label in ("all", "source/" + source):
            summary = slices[label]
            summary.update(counts)
            summary["items"] += 1
            summary["both_sides_supported"] += (
                min(counts["chosen"], counts["rejected"]) > 0
            )
            summary["rejected_leads"] += counts["rejected"] > counts["chosen"]
            summary["no_decisive_vote"] += not (counts["chosen"] + counts["rejected"])
    return {"review_files": len(args.decisions), "slices": slices}, {"reviews": results}


def prior_overlap(prior, splits):
    """Count affected pairs once, keeping only line numbers as evidence."""

    def turns(row):
        if "user_turns" not in row:
            return [text(row, "prompt")]
        values = row["user_turns"]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(s, str) and s.strip() for s in values)
        ):
            raise ValueError("expected nonempty user turns")
        return values

    wanted = {turn for rows in splits.values() for row in rows for turn in turns(row)}
    folded_wanted = {folded(t) for t in wanted}
    exact, normalized = {}, {}
    count = 0
    for prior_line, row in enumerate(prior, 1):
        for turn in turns(row):
            count += 1
            if turn in wanted:
                exact.setdefault(turn, prior_line)
            key = folded(turn)
            if key in folded_wanted:
                normalized.setdefault(key, prior_line)
    result = {"user_turns": count, "rows": len(prior)}
    hits = []
    for split, rows in splits.items():
        summary = {"pairs": len(rows), "exact_rows": 0, "folded_rows": 0}
        for line, row in enumerate(rows, 1):
            values = turns(row)
            literal = [exact[t] for t in values if t in exact]
            near = [normalized[f] for t in values if (f := folded(t)) in normalized]
            if near:
                summary["folded_rows"] += 1
                summary["exact_rows"] += bool(literal)
                hits.append(
                    {
                        "split": split,
                        "line": line,
                        "prior_line": min(literal or near),
                        "exact": bool(literal),
                    }
                )
        result[split] = summary
    return result, hits


def pairs(args, load):
    rows = load(args.train, "train")
    if args.expected_pairs is not None and len(rows) != args.expected_pairs:
        raise ValueError("training row count differs from --expected-pairs")
    train, indexes, sample, flags = audit_pairs(rows, "train", args.seed, args.sample)
    result = {"train": train, "heldout": None, "overlap": None}
    splits = {"train": rows}
    if args.heldout:
        splits["heldout"] = load(args.heldout, "heldout")
        heldout, other, _, more = audit_pairs(
            splits["heldout"], "heldout", args.seed, 0
        )
        flags.extend(more)
        overlap = {}
        for field in ("id", "group_id", "family", "prompt", "folded_prompt", "pair"):
            if field not in other or field not in indexes:
                overlap[field] = None
                continue
            matches = sorted(
                (line, indexes[field][key])
                for key, line in other[field].items()
                if key in indexes[field]
            )
            overlap[field] = {
                "distinct_shared": len(matches),
                "heldout_distinct": len(other[field]),
                "examples": [{"heldout": i, "train": j} for i, j in matches[:5]],
            }
        result.update(heldout=heldout, overlap=overlap)
    details = {"findings": flags, "sample": sample}
    if args.prior:
        result["prior_overlap"], details["prior_overlap"] = prior_overlap(
            load(args.prior, "prior"), splits
        )
    if args.review_form or args.decisions:
        result["independent_review"], extra = blind_review(rows, sample, args, load)
        details.update(extra)
    return result, details


def check_schedule(steps, rows):
    """Compare the declared committed order with per-step scored-token totals."""
    offset = 0
    ids = Counter()
    sources = Counter()
    for step in steps:
        i = step["step"]
        n = step["pair_count"]
        batch = rows[offset : offset + n]
        if len(batch) != n:
            raise ValueError(f"schedule runs out at step {i}")
        tokens = 0
        for row in batch:
            if "step" in row and integer(row, "step") != i:
                raise ValueError(f"schedule step mismatch at step {i}")
            tokens += integer(row, "chosen_tokens", 1) + integer(
                row, "rejected_tokens", 1
            )
            ids[text(row, "id")] += 1
            sources[text(row, "source") if "source" in row else "(unknown)"] += 1
        if "scored_tokens" not in step:
            raise ValueError(f"--schedule needs scored_tokens at step {i}")
        if tokens != step["scored_tokens"]:
            raise ValueError(
                f"scheduled tokens disagree at step {i}, schedule lines {offset + 1}-{offset + n}"
            )
        offset += n
    if offset != len(rows):
        raise ValueError(f"schedule has {len(rows) - offset} unused rows")
    return {
        "steps_checked": len(steps),
        "distinct_ids": len(ids),
        "repeated_exposures": len(rows) - len(ids),
        "exposures_by_source": sources,
    }


def updates(args, load):
    check_objective(args)
    records = load(args.log, "updates")
    if args.expected_steps is not None and len(records) != args.expected_steps:
        raise ValueError("attempt count differs from --expected-steps")
    total = Counter()
    attempts = []
    metrics = (
        "loss",
        "win_rate",
        "chosen_nll",
        "rejected_nll",
        "margin",
        "grad_norm",
        "lr",
    )
    for i, row in enumerate(records, args.start):
        if integer(row, "step") != i:
            raise ValueError(
                f"expected contiguous attempts starting at {args.start}, missing {i}"
            )
        if type(row.get("stepped")) is not bool:
            raise ValueError("stepped must be true or false")
        if not row["stepped"]:
            text(row, "skipped_reason")
            total["skipped"] += 1
            continue
        if row.get("skipped_reason") is not None:
            raise ValueError("committed step has a skip reason")
        n = integer(row, "pair_count", 1)
        total["stepped"] += 1
        total["pairs"] += n
        step = {"step": i, "pair_count": n}
        for key in ("scored_tokens", "consumed_tokens"):
            if key in row:
                step[key] = integer(row, key, 1)
                total[key] += step[key]
                total["steps_with_" + key] += 1
        if step.get("scored_tokens", 0) > step.get("consumed_tokens", math.inf):
            raise ValueError("scored_tokens exceeds consumed_tokens")
        for key in metrics:
            if key in row:
                step[key] = number(row, key)
                if key == "win_rate" and not 0 <= step[key] <= 1:
                    raise ValueError("expected win_rate in [0, 1]")
                if (
                    key in {"lr", "grad_norm", "chosen_nll", "rejected_nll"}
                    and step[key] < 0
                ):
                    raise ValueError(f"negative {key}")
        if args.objective == "simpo":
            chosen = number(step, "chosen_nll")
            z = args.beta * (number(step, "rejected_nll") - chosen) - args.gamma
            if not math.isfinite(z):
                raise ValueError(f"nonfinite reconstructed margin at step {i}")
            step["absolute_margin_error"] = abs(number(step, "margin") - z)
            # Convexity gives a bound. The mean of the pair losses is not determined by z.
            step["loss_minus_lower_bound"] = number(step, "loss") - (
                contrast_loss(z) + args.anchor * chosen
            )
        attempts.append(step)
    if not attempts:
        raise ValueError("no committed updates")
    if args.expected_pairs is not None and total["pairs"] != args.expected_pairs:
        raise ValueError("committed pair count differs from --expected-pairs")
    summary = {}
    for metric in (*metrics, "absolute_margin_error", "loss_minus_lower_bound"):
        available = [r for r in attempts if metric in r]
        if not available:
            continue
        weights = [
            1 if metric in ("lr", "grad_norm") else r["pair_count"] for r in available
        ]
        values = [r[metric] for r in available]
        summary[metric] = {
            "steps": len(values),
            "mean": math.fsum(x * w for x, w in zip(values, weights, strict=True))
            / sum(weights),
            "min": min(values),
            "max": max(values),
            "first": values[0],
            "last": values[-1],
        }
    return {
        "attempts": len(records),
        "first_attempt": args.start,
        "last_attempt": records[-1]["step"],
        "skipped": total["skipped"],
        "committed": dict(total),
        "schedule": check_schedule(attempts, load(args.schedule, "schedule"))
        if args.schedule
        else None,
        "metrics": summary,
    }, {"committed": attempts}


def objective_arguments(parser, modes):
    parser.add_argument("--objective", choices=modes, default="raw")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--gamma", type=float, help="Absolute SimPO margin")
    parser.add_argument(
        "--anchor", type=float, default=0, help="Chosen mean NLL coefficient"
    )


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    modes = root.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="New private directory")
    common.add_argument("--label", help="Public-safe run or export revision")
    p = modes.add_parser(
        "pairs", parents=[common], help="Audit labels, shortcuts and overlap"
    )
    p.add_argument("train", type=Path)
    p.add_argument("--heldout", type=Path)
    p.add_argument("--prior", type=Path, help="Earlier prompt or user_turns records")
    review = p.add_mutually_exclusive_group()
    review.add_argument(
        "--review-form",
        action="store_true",
        help="Write a PRIVATE blinded sample WITH RAW TEXT for local review",
    )
    review.add_argument(
        "--decisions",
        type=Path,
        action="append",
        help="Completed review JSONL, once per independent reviewer",
    )
    p.add_argument("--expected-pairs", type=int)
    p.add_argument(
        "--sample", type=int, default=10, help="Review rows per training source"
    )
    p.add_argument("--seed", type=int, default=1729)
    p = modes.add_parser(
        "updates", parents=[common], help="Reconcile committed training exposure"
    )
    p.add_argument("log", type=Path)
    p.add_argument(
        "--schedule",
        type=Path,
        help="Pairs in expected committed order with both scored counts, including repeats",
    )
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--expected-steps", type=int, help="Including skipped attempts")
    p.add_argument("--expected-pairs", type=int, help="Across committed steps")
    objective_arguments(p, ("raw", "simpo"))
    p = modes.add_parser(
        "compare", parents=[common], help="Screen a parent or compare checkpoints"
    )
    p.add_argument("roster", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("candidates", nargs="*", type=Path)
    p.add_argument("--measure", choices=("rank", "generation", "both"), required=True)
    p.add_argument(
        "--observed-roster", action="store_true", help="Roster inferred from results"
    )
    p.add_argument("--expected-cases", type=int)
    p.add_argument(
        "--cluster-by",
        choices=("group_id", "domain", "family", "source"),
        default="group_id",
        help="Resample complete clusters, never splitting an existing group",
    )
    p.add_argument(
        "--required-gain",
        type=int,
        help="Required net increase in the number of strict raw wins over the parent",
    )
    p.add_argument("--ranking", choices=("mean", "sum"), default="mean")
    objective_arguments(p, ("raw", "simpo", "dpo", "dpo-mean"))
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--resamples", type=int, default=1000, help="Paired group bootstrap, 0 disables"
    )
    p.add_argument("--seed", type=int, default=1729)
    return root


def main():
    args = parser().parse_args()
    if args.out.exists():
        raise ValueError("choose a fresh --out directory")
    for field in ("start", "sample", "resamples"):
        if getattr(args, field, 0) < 0:
            raise ValueError(f"negative {field}")
    files = [Path(__file__), Path(__file__).with_name("preference_metrics.py")]
    scripts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    inventory = []
    result, details = {"pairs": pairs, "compare": compare, "updates": updates}[
        args.mode
    ](args, lambda path, role: read(path, role, inventory))
    options = {
        k: v
        for k, v in vars(args).items()
        if k
        not in {
            "out",
            "mode",
            "train",
            "heldout",
            "prior",
            "decisions",
            "candidates",
            "roster",
            "parent",
            "reference",
            "log",
            "schedule",
        }
    }
    report = {
        "version": 1,
        "mode": args.mode,
        "options": options,
        "inputs": inventory,
        "scripts": scripts,
        "analysis": result,
    }
    body = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    args.out.mkdir(mode=0o700, parents=True)
    for name, rows in details.items():
        with (args.out / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)
    (args.out / "report.json").write_text(body + "\n", encoding="utf-8")
    print(args.out / "report.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, OverflowError, EOFError) as error:
        sys.exit(f"audit failed: {error}")
