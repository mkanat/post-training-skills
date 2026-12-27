#!/usr/bin/env python3
"""Inspect original test plans before an SFT builder can execute or discard them."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import project_inputs
import sft_checks


def read_suites(entry, fields):
    """Avoid reading solutions, labels or other columns for large Parquet inputs."""
    if entry.path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(entry.path) as file:
            columns = sorted(fields.intersection(file.schema_arrow.names))
            if not columns:
                raise ValueError(f"No test columns in {entry.path}")
            for batch in file.iter_batches(columns=columns, batch_size=4096):
                yield from batch.to_pylist()
    else:
        for raw in project_inputs.records(entry):
            row = sft_checks.parse(raw)
            yield {k: row[k] for k in fields.intersection(row)}


def scan(entries, fields, out, max_expansion):
    tally = Counter()
    roster = []
    with (out / "findings.jsonl").open("xb") as stream:
        for shard, entry in enumerate(entries, 1):
            path = entry.path
            original = project_inputs.sha(path)
            n = 0
            for n, row in enumerate(read_suites(entry, fields), 1):
                flags = set()
                supplied = False
                for value in row.values():
                    suite = sft_checks.test_suite(value)
                    if suite:
                        supplied = True
                        sft_checks.inspect_suite(suite, flags, max_expansion)
                if not supplied:
                    flags.add("missing_test_suite")
                if flags:
                    tally.update(flags)
                    item = {
                        "ref": f"{shard}:{n}",
                        "issues": sorted(flags),
                        "test_fields_sha256": sft_checks.digest(row).hex(),
                    }
                    stream.write(sft_checks.canonical(item) + b"\n")
            if not n or original != project_inputs.sha(path):
                raise ValueError(f"Empty or changed test input {path}")
            roster.append({"path": str(path), "rows": n, "sha256": original})
    return {
        "inputs": roster,
        "fields": sorted(fields),
        "max_expansion": max_expansion,
        "issues": dict(tally),
        "findings_sha256": project_inputs.sha(out / "findings.jsonl"),
        "scripts": {
            p.name: project_inputs.sha(p)
            for p in (
                Path(__file__),
                Path(sft_checks.__file__),
                Path(sft_checks.signals.__file__),
                Path(project_inputs.__file__),
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "train", type=Path, nargs="+", help="raw test-bearing files or directories in reader order"
    )
    parser.add_argument("--field", action="append", help="test column (repeatable)")
    parser.add_argument(
        "--max-expansion",
        type=int,
        default=sft_checks.signals.DEFAULT_EXPANSION_LIMIT,
        help="flag literal repetitions exceeding this many characters or items",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.max_expansion < 0:
        parser.error("--max-expansion must be nonnegative")
    try:
        entries, _ = project_inputs.discover(Path.cwd(), [p.resolve() for p in args.train], [])
        if args.out:
            out = args.out.absolute()
            out.mkdir(mode=0o700)
        else:
            out = Path(tempfile.mkdtemp(prefix="sft-suites-"))
        print(f"Private suite audit {out}", flush=True)
        report = scan(entries, set(args.field or sft_checks.TEST_FIELDS), out, args.max_expansion)
        (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(sum(i["rows"] for i in report["inputs"]), "inputs.", report["issues"])
        return int(bool(report["issues"]))
    except (OSError, EOFError, ValueError, TypeError, ImportError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
