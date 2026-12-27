#!/usr/bin/env python3
"""Audit a local ARO v5 L2048 bundle with the production reader, offline."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import review_plan
from aro_v5 import bundle, evidence, overlap
from aro_v5.bundle import digest, inventory, load, pack, require, save, sha

HERE = Path(__file__).resolve().parent
AUDIT = HERE / "audit_corpus.py"


def provenance(use_spans):
    directory = HERE / "aro_v5"
    files = [
        Path(__file__),
        AUDIT,
        HERE / "sft_checks.py",
        HERE / "sft_signals.py",
        HERE / "review_plan.py",
        *sorted(directory.glob("*.py")),
    ]
    if use_spans:
        files.append(directory / "spans.cpp")
    reader = {}
    for name in ("benchmark_registry", "chat_format", "posttrain_data", "scaling_corpus"):
        spec = find_spec("aro.data." + name)
        if spec is None or not spec.origin:
            raise ValueError("use a trusted ARO project environment with its source tree")
        reader[name] = sha(Path(spec.origin))
    return {
        "python": sys.version.split()[0],
        "modules": reader,
        "libraries": {k: version(k) for k in ("numpy", "tokenizers", "torch")},
        "scripts": {p.resolve().relative_to(HERE).as_posix(): sha(p) for p in files},
    }


def scan(plan, out, views, verified, adapted, held, identity):
    roster = {
        "inputs": [
            {"role": "train", "lines": verified["total_records"], "sha256": adapted["sha256"]},
            *held,
        ]
    }
    save(out / "view_manifest.json", roster)
    cmd = [sys.executable, "-B", str(AUDIT), "scan", str(views / "train.jsonl")]
    if held:
        cmd += ["--heldout", *(str(views / "held" / e["audit_path"]) for e in held)]
    cmd += [
        "--checks",
        str(out / "checks.jsonl"),
        "--expect",
        str(out / "view_manifest.json"),
        "--seed",
        str(plan["seed"]),
        "--per-stratum",
        str(plan["per_stratum"]),
        "--examples",
        str(plan["examples"]),
        "--out",
        str(out / "scan"),
        "--label",
        "aro-v5-" + identity,
    ]
    for previous in plan["prior_reviews"]:
        cmd.extend(["--prior-review", previous])
    if plan["prebuild"]:
        cmd.append("--prebuild")
    if plan["review_plan"] is not None:
        save(out / "review_plan.json", plan["review_plan"])
        cmd.extend(["--review-plan", str(out / "review_plan.json")])
    if plan["include_text"]:
        cmd.append("--include-text")
    code = subprocess.run(cmd, check=False).returncode
    require(code in (0, 1), "scanner did not finish")
    report = load(out / "scan/report.json")
    stats = report["train"]
    require(not any(f["invalid"] for f in report["inputs"]), "invalid adapter rows")
    require(
        stats["rows"] == verified["total_records"]
        and stats["scored_tokens"]["known_sum"] == verified["total_scored"]
        and stats["assistant_turns"] == adapted["stats"]["actions"],
        "scan reconciliation",
    )
    require(
        sum(e["lines"] for e in held) == (report["heldout"] or {}).get("rows", 0),
        "held-out coverage",
    )
    return report, code


def run(args):
    require(sys.byteorder == "little", "little-endian host required for raw uint16 arrays")
    data = bundle.Bundle.locate(args.data)
    out = args.out.resolve()
    require(not out.is_relative_to(data.data), "put output outside the data bundle")
    out.mkdir(mode=0o700, exist_ok=False)
    design = {
        "prebuild": args.prebuild,
        "review_plan": load(args.review_plan) if args.review_plan else None,
        "seed": args.seed,
        "per_stratum": args.per_stratum,
        "examples": args.examples,
        "max_context": args.max_context,
        "spans": not args.skip_spans,
        "include_text": args.include_text,
        "prior_reviews": [str(p.resolve(strict=True)) for p in args.prior_review],
    }
    expected = load(args.expect) if args.expect else None
    print("Checking source files, build integrity and scheduled prefix", flush=True)
    inputs = inventory(data.data)
    code = provenance(design["spans"])
    frozen = {"version": 1, "plan": design, "inputs": inputs, "provenance": code}
    if args.expect is not None:
        require(
            isinstance(expected, dict) and all(expected.get(k) == v for k, v in frozen.items()),
            "options, inputs, code or library versions differ from expected run",
        )
    save(out / "inputs.json", inputs)
    save(out / "plan.json", design)
    verified = bundle.verify(data)
    save(out / "verified.json", verified)
    if verified["absent_optional_splits"]:
        print("Optional comparison gaps are listed in verified.json", flush=True)

    # Heavy runtime imports are specific to this optional adapter.
    from aro_v5 import decode, heldout

    with tempfile.TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch)
        views = out / "views" if args.include_text else tmp / "views"
        views.mkdir(mode=0o700)
        train = views / "train.jsonl"
        print("Verifying raw, shifted, rendered and generation tokens", flush=True)
        adapted = decode.export(data, train, args.workers, verified)
        save(out / "decoded.json", adapted)
        fields = tmp / "eval_fields.bin"
        print("Checking held-out views and token overlaps", flush=True)
        with fields.open("xb") if design["spans"] else nullcontext(None) as stream:
            held = heldout.export(data, views / "held", stream)
        save(out / "held.json", held)
        exact = overlap.compare(data, held, verified, out, args.max_context)
        save(out / "exact_wire.json", exact)
        spans = None
        if design["spans"]:
            spans = overlap.spans(
                data, out, fields, held, os.environ.get("CXX", "c++"), decode.Decoder(data)
            )
        save(out / "spans.json", spans)
        print("Checking reference answers, trajectories and source-specific patterns", flush=True)
        checks, templates = evidence.build(data, train, out, verified, adapted["sha256"])
        save(out / "evidence.json", checks)
        save(out / "templates.json", templates)
        print("Scanning the full population and selecting review forms", flush=True)
        report, status = scan(design, out, views, verified, adapted, held, digest(pack(frozen)))
    require(
        inputs == inventory(data.data) and code == provenance(design["spans"]),
        "inputs or code changed during audit",
    )
    if checks["probes"].get("frozen_exclusion") or checks["probes"].get("capability_overlap"):
        status = 1
    result = {
        **frozen,
        "artifacts": inventory(out),
        "audit_id": report["audit_id"],
        "exit_status": status,
    }
    if expected is not None:
        require(result == expected, "output differs from expected audit")
    save(out / "result.tmp", result)
    (out / "result.tmp").rename(out / "result.json")
    print("Rows with failed independent checks:", report["train"]["reference_coverage"]["any_fail"])
    print("Completed", out / "result.json", flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="local bundle root with tokenizer, build and evaluation directories"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new private directory outside the bundle"
    )
    parser.add_argument(
        "--expect",
        type=Path,
        help="require identical inputs, options, code and artifacts to prior result.json",
    )
    parser.add_argument(
        "--prior-review", type=Path, action="append", default=[], help="previous project review"
    )
    parser.add_argument("--workers", type=int, default=2, help="decoder worker processes")
    parser.add_argument(
        "--max-context",
        type=int,
        default=2048,
        help="capability panel body plus one seed token must fit",
    )
    review_plan.options(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-stratum", type=int, default=20)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="retain decoded private train and eval views and copy selected train rows",
    )
    parser.add_argument(
        "--skip-spans", action="store_true", help="skip the optional C++20 contiguous token search"
    )
    args = parser.parse_args()
    if min(args.workers, args.max_context) < 1 or min(args.per_stratum, args.examples) < 0:
        parser.error("invalid worker count, context or sample size")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        return run(args)
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
