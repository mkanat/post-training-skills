"""Predeclared extra blind draws and quality limits for an offline SFT pilot or release."""

from __future__ import annotations

import hashlib
import heapq
import math
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import sft_checks
else:
    import sft_checks


def options(parser):
    parser.add_argument(
        "--prebuild", action="store_true", help="review an inert pilot before building"
    )
    parser.add_argument(
        "--review-plan", type=Path, help="frozen supplemental draw and quality limits (JSON)"
    )


def _rate(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected a failure rate between 0 and 1")


def load(args):
    if not args.prebuild and args.review_plan is None:
        return None
    if not args.per_stratum:
        raise ValueError("a planned review needs a nonzero random draw")
    plan = sft_checks.parse(args.review_plan.read_bytes()) if args.review_plan else {}
    fields = {"extra_per_source", "max_row_rate", "max_token_share", "source_limits"}
    if not isinstance(plan, dict) or plan.keys() - fields:
        raise ValueError("unknown review plan settings")
    extras = plan.get("extra_per_source", {})
    if not isinstance(extras, dict) or any(type(n) is not int or n < 0 for n in extras.values()):
        raise ValueError("extra_per_source requires nonnegative integer counts")
    for key in ("max_row_rate", "max_token_share"):
        if key in plan:
            _rate(plan[key])
    groups = plan.get("source_limits", {})
    if not isinstance(groups, dict):
        raise ValueError("expected named source_limits")
    for rule in groups.values():
        if not isinstance(rule, dict) or not rule or rule.keys() - {"max_sample_rate", "forbid"}:
            raise ValueError("expected max_sample_rate or forbid in source_limits")
        if "max_sample_rate" in rule:
            _rate(rule["max_sample_rate"])
        categories = rule.get("forbid", [])
        if not isinstance(categories, list) or not all(
            isinstance(c, str) and c for c in categories
        ):
            raise ValueError("forbid requires a list of review categories")
    return {**plan, "prebuild": args.prebuild}


def groups(plan, strata):
    for pattern, rule in plan.get("source_limits", {}).items():
        yield pattern, rule, [s for s in strata if fnmatchcase(s["source"] or "", pattern)]


def supplement(db, strata, sample, plan, seed):
    """Extend the blind draw before looking at any flags or outcomes."""
    sources = {key[0] for key in strata}
    extra = plan.get("extra_per_source")
    if extra is not None:
        if extra.keys() - sources:
            raise ValueError("extra_per_source names a missing source")
        counts = {idx: extra.get(key[0], 0) for key, (idx, _) in strata.items()}
    else:
        complete = all(c.exposure.known["scored_tokens"] == c.rows for _, c in strata.values())
        weights = {
            idx: c.exposure.tokens["scored_tokens"] if complete else c.rows
            for idx, c in strata.values()
        }
        counts = dict.fromkeys(sorted(weights, key=weights.__getitem__, reverse=True)[:3], 30)
    for pattern, _, cells in groups(plan, [{"source": s} for s in sources]):
        if not cells:
            raise ValueError(f"no source matches {pattern}")
    selected = []
    for idx, count in counts.items():
        if not count:
            continue
        primary = set(sample[idx])
        candidates = db.execute("SELECT ref FROM rows WHERE cell=?", (idx,))
        more = heapq.nsmallest(
            count,
            (ref for (ref,) in candidates if ref not in primary),
            key=lambda ref: hashlib.sha256(f"{seed + 1}:{ref}".encode()).digest(),
        )
        sample[idx].extend(more)
        selected.extend(more)
    return selected


def assess(plan, summary):
    """Report explicit limits separately from the strict known-failure replay."""
    result = {}

    def check(name, limit, bounds):
        if bounds is None:
            status = "missing"
        elif bounds[0] > limit and not math.isclose(bounds[0], limit, rel_tol=1e-12):
            status = "exceeded"
        elif bounds[1] > limit and not math.isclose(bounds[1], limit, rel_tol=1e-12):
            status = "unresolved"
        else:
            status = "within"
        result[name] = {"limit": limit, "range": bounds, "status": status}

    if "max_row_rate" in plan:
        estimate = summary["estimate_for_readable_train_rows"]
        check("rows", plan["max_row_rate"], estimate and estimate["unresolved_range"])
    if "max_token_share" in plan:
        check(
            "scored_tokens",
            plan["max_token_share"],
            summary["estimated_token_share_on_failed_rows"]["scored_tokens"],
        )
    for pattern, rule, cells in groups(plan, summary["strata"]):
        total = sum(s["selected"] for s in cells)
        unknown = sum(s["uncertain"] + s["pending"] for s in cells)
        if "max_sample_rate" in rule:
            n = sum(s["fail"] for s in cells)
            check(pattern + "/sample", rule["max_sample_rate"], [n / total, (n + unknown) / total])
        for category in rule.get("forbid", []):
            n = sum(s["categories"].get("fail", {}).get(category, 0) for s in cells)
            check(pattern + "/" + category, 0, [n, n + unknown])
    return result


def token_risk(report, reviews, lower):
    """Attribute estimated exposure and check sensitivity to a single long failure."""
    population = report["train"]["scored_tokens"]["known_sum"]
    rows = report["review_rows"]
    contributions = Counter()
    largest_drop = 0.0
    omission = None
    for cell in report["strata"]:
        weight = cell["scored_tokens"]["known_sum"] / population
        if not weight:
            continue
        lengths = {ref: rows[ref]["scored_tokens"] for ref in cell["sample"]}
        total = sum(lengths.values())
        failures = [ref for ref in lengths if reviews[ref]["verdict"] == "fail"]
        failed = sum(lengths[ref] for ref in failures)
        contributions[cell["source"] or "(unknown)"] += weight * failed / total
        if not failures or total == failed or len(lengths) == cell["rows"]:
            continue
        ref = max(failures, key=lengths.__getitem__)
        remaining = (failed - lengths[ref]) / (total - lengths[ref])
        drop = weight * (failed / total - remaining)
        if drop > largest_drop:
            largest_drop = drop
            omission = {"ref": ref, "lower_without_row": lower - drop}
    return {"lower_by_source": contributions, "largest_drop": omission}
