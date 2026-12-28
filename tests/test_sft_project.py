"""Exercise the project entry point from unrelated local projects and interpreters."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "skills/sft-review/scripts/audit_project.py"
sys.path.insert(0, str(SCRIPT.parent))
from compare_builds import compare  # noqa: E402
from sft_checks import digest  # noqa: E402


def line(row):
    return json.dumps(row, ensure_ascii=False).encode() + b"\n"


def load(path):
    return json.loads(path.read_bytes())


class ProjectAuditTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)  # pyright: ignore[reportUninitializedInstanceVariable]
        self.project = self.tmp / "foreign"  # pyright: ignore[reportUninitializedInstanceVariable]
        self.data = self.project / "data"  # pyright: ignore[reportUninitializedInstanceVariable]
        self.data.mkdir(parents=True)

    def standalone_scripts(self):
        """Exercise the portable command line with no optional reader package."""
        path = self.tmp / "standalone"
        path.mkdir()
        for script in SCRIPT.parent.glob("*.py"):
            shutil.copyfile(script, path / script.name)
        return path

    def invoke(self, *args, status=1, site=False, script=SCRIPT):
        cmd = [sys.executable, "-B"]
        if not site:
            cmd.append("-S")
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        env["TMPDIR"] = str(self.tmp)
        run = subprocess.run(
            [*cmd, str(script), *map(str, args)],
            cwd=self.project,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(run.returncode, status, run.stderr + run.stdout)
        return run.stdout + run.stderr

    def test_raw_programs_and_serialized_tests_are_screened_before_execution(self):
        no_result = ["assert lookup(8) is None", "assert lookup(9) is None"]
        value = "assert lookup(1) == 'ok'"
        row = {"input": "Look up a record.", "output": "def lookup(n): return {1: 'ok'}.get(n)"}
        records = [
            dict(row, unit_tests=json.dumps(no_result)),
            dict(row, tests=[no_result[0], value]),
            dict(row, tests="assert lookup(8) is None\nassert lookup(1) == 'ok'"),
            dict(row, tests=json.dumps(["os.remove('unused')\nassert lookup(8) is None"])),
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, records)))
        self.invoke()
        out = next(self.tmp.glob("sft-review-*"))
        found = [json.loads(raw) for raw in (out / "scan/findings.jsonl").read_bytes().splitlines()]
        self.assertEqual(load(out / "scan/report.json")["train"]["rows"], 4)
        self.assertEqual(
            [r["ref"] for r in found if "python_null_only_tests" in r["issues"]], ["1:1"]
        )
        self.assertEqual(
            [r["ref"] for r in found if "filesystem_deletion_code" in r["issues"]], ["1:4"]
        )

    def test_costly_and_time_dependent_tests_surface_without_running_them(self):
        marker = self.tmp / "ran"
        programs = [
            f"open({str(marker)!r}, 'w')\nassert count(['a' * 128] * 90000) == 90000",
            "assert join(*(['word'] * 2_000_000)) == 'word' * 2000000",
            "start = time.perf_counter()\nrun()\nassert time.perf_counter()-start < 0.5",
            "assert count(['a' * 128] * 90) == 90",
            "assert multiply(3, 2000000) == 3 * 2000000",
            "assert parse('x * 2000000') == 'x'",
        ]
        rows = [
            {"input": f"Compute item {i}", "output": "pass", "unit_tests": json.dumps([suite])}
            for i, suite in enumerate(programs)
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, rows)))
        self.invoke()
        out = next(self.tmp.glob("sft-review-*"))
        found = [json.loads(raw) for raw in (out / "scan/findings.jsonl").read_bytes().splitlines()]
        self.assertEqual(
            {r["ref"] for r in found if "python_large_test_expansion" in r["issues"]},
            {"1:1", "1:2"},
        )
        self.assertEqual({r["ref"] for r in found if "python_clock_test" in r["issues"]}, {"1:3"})
        self.assertFalse(marker.exists())

    def test_pilot_extra_draw_is_part_of_review_replay_and_estimates(self):
        data = [
            {
                "source": source,
                "prompt": f"{source} {n}?",
                "completion": f"{n}",
                "scored_tokens": size,
            }
            for source, size in [("articles", 9), ("messages", 1)]
            for n in range(5)
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, data)))
        (self.data / "dev.jsonl").write_bytes(line({"prompt": "Another?", "completion": "6"}))
        plan = self.tmp / "limits.json"
        plan.write_bytes(
            line(
                {
                    "extra_per_source": {"articles": 2},
                    "max_row_rate": 0.2,
                    "max_token_share": 0.2,
                    "source_limits": {"articles": {"forbid": ["merged"], "max_sample_rate": 0.25}},
                }
            )
        )
        out = self.tmp / "pilot"
        self.invoke("--prebuild", "--review-plan", plan, "--out", out, "--per-stratum", "2")
        report = load(out / "scan/report.json")
        sample = out / "reviews/sample.jsonl"
        selected = list(map(json.loads, sample.read_bytes().splitlines()))
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({x["ref"] for x in selected}), 6)
        extra = set(report["supplemental"])
        self.assertEqual(len(extra), 2)
        self.assertTrue(
            all(x["row"]["source"] == "articles" for x in selected if x["ref"] in extra)
        )
        self.assertTrue(extra.isdisjoint(report["targeted"]))
        for x in selected:
            x.update(verdict="pass", evidence="Verified against source")
        bad = next(x for x in selected if x["ref"] in extra)
        sample.write_bytes(b"".join(line(x) for x in selected if x != bad))
        self.invoke("--finish", out)
        partial = load(out / "summary.json")
        self.assertEqual(partial["sample"]["pending"], 1)
        self.assertIsNone(partial["estimated_token_share_on_failed_rows"]["scored_tokens"])
        bad.update(verdict="fail", evidence="Two roles in one turn", category="merged")
        sample.write_bytes(b"".join(map(line, selected)))
        plan.write_bytes(line({}))  # Later edits cannot change the frozen thresholds.
        self.invoke("--finish", out)
        result = load(out / "summary.json")
        self.assertAlmostEqual(result["estimate_for_readable_train_rows"]["defect_rate"], 0.125)
        self.assertAlmostEqual(
            result["estimated_token_share_on_failed_rows"]["scored_tokens"][0], 0.225
        )
        self.assertEqual(result["limits"]["rows"]["status"], "within")
        self.assertEqual(result["limits"]["scored_tokens"]["status"], "exceeded")
        self.assertEqual(result["limits"]["articles/merged"]["status"], "exceeded")
        self.assertEqual(result["limits"]["articles/sample"]["status"], "within")
        self.assertEqual(result["sample"]["pending"], 0)
        risk = result["token_risk"]
        self.assertAlmostEqual(risk["lower_by_source"]["articles"], 0.225)
        self.assertEqual(risk["largest_drop"]["ref"], bad["ref"])
        self.assertAlmostEqual(risk["largest_drop"]["lower_without_row"], 0.0)
        self.assertEqual(
            load(out / "comparison.json")["sample"]["unflagged_failures"], [bad["ref"]]
        )
        new = self.tmp / "new"
        self.invoke("--prebuild", "--prior-review", out, "--out", new)
        self.assertEqual(load(new / "scan/report.json")["train"]["issues"]["prior_example"], 1)

    def test_boundary_dispute_follows_identical_examples_without_assigning_a_failure(self):
        data = [
            {
                "source": "exercises",
                "prompt": f"Is the value at step {n} specified?",
                "completion": "Yes",
            }
            for n in range(5)
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, data)))
        plan = self.tmp / "limits.json"
        plan.write_bytes(
            line({"source_limits": {"exercises": {"max_sample_rate": 0.2}}, "max_token_share": 0.1})
        )
        out = self.tmp / "pilot"
        self.invoke("--prebuild", "--review-plan", plan, "--out", out)
        sample = out / "reviews/sample.jsonl"
        decisions = list(map(json.loads, sample.read_bytes().splitlines()))
        for item in decisions:
            item.update(verdict="pass", evidence="Defined by the assignment.")
        decisions[0].update(verdict="fail", category="missing", evidence="Missing definition.")
        disputed = decisions[1]
        disputed.update(verdict="uncertain", category="ambiguous", evidence="Depends on indexing.")
        sample.write_bytes(b"".join(map(line, decisions)))
        self.invoke("--finish", out)
        limits = load(out / "summary.json")["limits"]
        self.assertEqual(limits["exercises/sample"]["status"], "unresolved")
        self.assertEqual(limits["scored_tokens"]["status"], "missing")
        # The same short answer to a different question is no evidence of a dispute.
        next_rows = [dict(disputed["row"], prompt="Was the input supplied?"), disputed["row"]]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, next_rows)))
        new = self.tmp / "next"
        self.invoke("--prior-review", out, "--per-stratum", "0", "--out", new)
        queued = list(map(json.loads, (new / "reviews/targeted.jsonl").read_bytes().splitlines()))
        self.assertEqual([(item["ref"], item["verdict"]) for item in queued], [("1:2", None)])
        self.assertNotIn("prior_example", load(new / "scan/report.json")["train"]["issues"])

    def test_pilot_uses_exposure_and_keeps_all_siblings_outside_the_rate(self):
        data = [
            {"source": s, "prompt": f"{s} {n}?", "completion": f"{s} {n}", "scored_tokens": size}
            for s, size in [("alpha", 1), ("bravo", 3), ("charlie", 4), ("delta", 7)]
            for n in range(35)
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, data)))
        pilot = self.tmp / "pilot"
        self.invoke("--prebuild", "--per-stratum", "2", "--out", pilot)
        report = load(pilot / "scan/report.json")
        self.assertEqual(
            {s["source"]: len(s["sample"]) for s in report["strata"]},
            {"alpha": 2, "bravo": 32, "charlie": 32, "delta": 32},
        )
        chosen = list(map(json.loads, (pilot / "reviews/sample.jsonl").read_bytes().splitlines()))
        for x in chosen:
            x.update(verdict="fail", evidence="Incorrect name", category="wrong_name")
        (pilot / "reviews/sample.jsonl").write_bytes(b"".join(map(line, chosen)))
        second = self.tmp / "repair"
        self.invoke(
            "--prebuild",
            "--seed",
            "123",
            "--per-stratum",
            "1",
            "--prior-review",
            pilot,
            "--out",
            second,
        )
        new = load(second / "scan/report.json")
        sampled = {r for s in new["strata"] for r in s["sample"]}
        diagnostic = set(new["targeted"])
        self.assertTrue(sampled.isdisjoint(diagnostic))
        self.assertTrue({x["ref"] for x in chosen} <= sampled | diagnostic)
        self.assertEqual(load(second / "summary.json")["sample"]["selected"], len(sampled))

    def test_suite_only_scan_covers_candidates_before_any_example_filter(self):
        shard = self.data / "raw.jsonl"
        records = [
            {"cases": '["assert run([1] * 301)"]'},
            {"cases": ["assert run(['abc'] * 100) == 100"]},
            {"cases": []},
            {"cases": ["import shutil\nshutil.rmtree('redacted-path')"]},
        ]
        shard.write_bytes(b"".join(map(line, records)))
        out = self.tmp / "raw-audit"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                SCRIPT.with_name("audit_suites.py"),
                shard,
                "--field",
                "cases",
                "--max-expansion",
                "300",
                "--out",
                out,
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(load(out / "report.json")["inputs"][0]["rows"], 4)
        findings = (out / "findings.jsonl").read_bytes()
        self.assertNotIn(b"redacted-path", findings)
        self.assertEqual(
            {x["ref"]: x["issues"] for x in map(json.loads, findings.splitlines())},
            {
                "1:1": ["python_large_test_expansion"],
                "1:3": ["missing_test_suite"],
                "1:4": ["filesystem_deletion_code"],
            },
        )

    def test_uncached_pilot_receipts_distinguish_drift_from_resource_failures(self):
        first, second = self.tmp / "a", self.tmp / "b"
        compare_runs = self.standalone_scripts() / "compare_builds.py"

        def receipt(name, reason):
            return {
                "row_id": name,
                "program_sha256": hashlib.sha256(name.encode()).hexdigest(),
                "tests_sha256": hashlib.sha256(b"suite").hexdigest(),
                "seeds": [6, 9],
                "seed_reasons": {"6": "pass", "9": reason},
                "verdict": reason == "pass",
                "accepted": reason == "pass",
            }

        def run(left, right, status, *extra):
            first.write_bytes(b"".join(map(line, left)))
            second.write_bytes(b"".join(map(line, right)))
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    "-E",
                    compare_runs,
                    "--admissions",
                    *extra,
                    first,
                    second,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout)
            if status != 2:
                return json.loads(proc.stdout)
            return {}

        a, b = receipt("a", "pass"), receipt("b", "test_fail")
        self.assertEqual(run([a, b], [b, a], 0)["rows"], 2)
        roster = self.tmp / "roster"
        roster.write_bytes(line(a) + line(b))
        expect = ("--expected-roster", roster)
        self.assertEqual(run([a, b], [b, a], 0, *expect)["roster_mismatch"], 0)
        self.assertEqual(run([a], [a], 1, *expect)["roster_mismatch_examples"], ["b"])
        wrong = [dict(a, tests_sha256="a" * 64), b]
        result = run(wrong, wrong, 1, *expect)
        self.assertEqual((result["changed"], result["roster_mismatch"]), (0, 1))
        roster.write_bytes(line(a) + line(a))
        run([a], [a], 2, *expect)
        roster.write_bytes(line(dict(a, seeds=[6, 6])))
        run([a], [a], 2, *expect)
        # Totals are identical but different rows passed.
        result = run([a, b], [receipt("b", "pass"), receipt("a", "test_fail")], 1)
        self.assertEqual(result["changed"], 2)
        slow = receipt("a", "wall_timeout")
        self.assertEqual(run([slow], [slow], 1)["unresolved"], 1)
        self.assertEqual(run([a], [dict(a, accepted=False)], 1)["changed"], 1)
        self.assertEqual(run([a], [dict(a, tests_sha256="a" * 64)], 1)["changed"], 1)
        run([a], [dict(a, seed_reasons={"6": "pass"})], 2)
        run([], [], 2)
        run([a, a], [a], 2)

    def test_portable_review_and_build_comparison_without_optional_readers(self):
        scripts = self.standalone_scripts()
        pilot, final = self.tmp / "pilot", self.tmp / "final"
        source = self.data / "training.ndjson.gz"
        examples = [
            {
                "source": "support",
                "conversations": [
                    {"from": "human", "value": "Which color?"},
                    {"from": "gpt", "value": "Blue"},
                ],
            },
            {
                "source": "catalog",
                "instruction": "Give the product code from the input.",
                "input": "SKU 84",
                "output": "84",
            },
        ]
        source.write_bytes(gzip.compress(b"".join(map(line, examples))))
        (self.data / "validation.csv").write_text("question,answer\nWhich shape?,Round\n")
        plan = self.tmp / "limits.json"
        plan.write_bytes(line({"source_limits": {"catalog": {"max_sample_rate": 0.05}}}))
        audit = scripts / "audit_project.py"
        self.invoke("--prebuild", "--review-plan", plan, "--out", pilot, script=audit)
        report = load(pilot / "scan/report.json")
        self.assertEqual((report["train"]["rows"], report["heldout"]["rows"]), (2, 1))
        reviews = pilot / "reviews/sample.jsonl"
        entries = list(map(json.loads, reviews.read_bytes().splitlines()))
        for entry in entries:
            if entry["row"]["source"] == "support":
                entry.update(
                    verdict="fail", category="missing_input", evidence="No object or options given."
                )
            else:
                entry.update(verdict="pass", evidence="The code matches the supplied SKU.")
        reviews.write_bytes(b"".join(map(line, entries)))
        self.invoke("--finish", pilot, script=audit)
        self.assertEqual(
            load(pilot / "summary.json")["limits"]["catalog/sample"]["status"], "within"
        )
        source.write_bytes(gzip.compress(line(examples[1])))
        self.invoke(
            "--prior-review",
            pilot,
            "--review-plan",
            plan,
            "--out",
            final,
            "--seed",
            "77",
            script=audit,
        )
        changes = self.invoke(pilot, final, script=scripts / "compare_builds.py")
        self.assertEqual(json.loads(changes)["changed"], ["train/1"])
        self.assertEqual(load(final / "summary.json")["sample"]["pending"], 1)

    def test_discovery_from_checkout_without_any_training_framework(self):
        records = [
            {
                "id": "1",
                "source": "editor",
                "instruction": "Return only valid JSON.",
                "output": "oops",
            },
            {
                "id": "2",
                "source": "editor",
                "conversations": [
                    {"from": "human", "value": "Name a metal."},
                    {"from": "gpt", "value": "Iron."},
                ],
            },
            {
                "id": "3",
                "source": "faq",
                "question": "A pair of socks contains how many socks?",
                "answer": "Three.",
            },
            {
                "id": "4",
                "source": "faq",
                "prompt": 'Use the word "cat" at least 2 times.',
                "response": "Cat category.",
            },
            {
                "id": "5",
                "source": "faq",
                "prompt": "A Python example.",
                "completion": "\x60\x60\x60python\nprint(1\n\x60\x60\x60",
            },
        ]
        for record in records:
            record["scored_tokens"] = 6 if record["id"] == "2" else 1
        (self.data / "train-00001-of-00002.jsonl.gz").write_bytes(
            gzip.compress(b"".join(map(line, records[:2])))
        )
        (self.data / "train-00002-of-00002.jsonl").write_bytes(b"".join(map(line, records[2:])))
        (self.data / "validation.json").write_bytes(
            line([{"prompt": "Name a metal.", "completion": "Iron."}])
        )
        (self.project / "train.py").write_text("raise AssertionError('do not import me')")
        (self.project / "tests").mkdir()
        (self.project / "tests/train.json").write_bytes(b"broken")
        (self.project / "data/old").symlink_to(self.tmp)
        before = {p: p.read_bytes() for p in self.project.rglob("*") if p.is_file()}
        stdout = self.invoke()
        out = next(self.tmp.glob("sft-review-*"))
        self.assertIn(str(out / "REPORT.md"), stdout)
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.project.rglob("*") if p.is_file()}
        )
        self.assertEqual(out.stat().st_mode & 0o077, 0)
        self.assertEqual(load(out / "project.json")["adapter"], "portable")
        self.assertEqual(load(out / "summary.json")["sample"]["pending"], 5)
        train = load(out / "scan/report.json")["train"]
        self.assertEqual(train["rows"], 5)
        self.assertEqual(train["reference_coverage"]["any_fail"], 3)
        self.assertEqual(train["issues"]["heldout_final_target"], 1)
        self.assertEqual(train["issues"]["fail.word_frequency"], 1)
        self.assertFalse((out / "views").exists())
        self.assertNotIn("Three.", (out / "REPORT.md").read_text())
        sample = out / "reviews/sample.jsonl"
        decisions = list(map(json.loads, sample.read_bytes().splitlines()))
        for d in decisions:
            if d["row"]["id"] == "2":
                d.update(verdict="pass", evidence="Iron is a metal.")
            else:
                d.update(
                    verdict="fail",
                    category="contract",
                    evidence="Incorrect value or requested format.",
                )
        sample.write_bytes(b"".join(map(line, decisions)))
        self.invoke("--finish", out, "--rubric", "quality-v1")
        summary = load(out / "summary.json")
        self.assertEqual(summary["sample"]["pending"], 0)
        self.assertEqual(summary["sample"]["fail"], 4)
        self.assertEqual(summary["estimate_for_readable_train_rows"]["defect_rate"], 0.8)
        self.assertEqual(load(out / "comparison.json")["sample"]["unflagged_failures"], ["2:1"])
        self.assertIn("80.00%", (out / "REPORT.md").read_text())
        self.assertIn("40.00%", (out / "REPORT.md").read_text())
        self.invoke("--expect", out, "--out", self.tmp / "again")
        self.assertEqual(load(out / "project.json"), load(self.tmp / "again/project.json"))
        self.assertEqual(load(self.tmp / "again/summary.json")["sample"]["pending"], 5)
        decisions[0]["row"]["id"] = "changed"
        sample.write_bytes(b"".join(map(line, decisions)))
        self.assertIn("differs", self.invoke("--finish", out, status=2))
        (self.data / "validation.json").write_bytes(line([{"prompt": "different"}]))
        self.assertIn("differ", self.invoke("--expect", out, status=2))

    def test_prior_failures_follow_programs_across_prompts_without_changing_the_eval_split(self):
        train = self.data / "train.jsonl"
        past, now = self.tmp / "past", self.tmp / "now"
        block = "```python\ndef double(x): return x + 2\n```"
        wrong = {"prompt": "Double x.", "completion": block}
        good = {"prompt": "What is 2 + 2?", "completion": "4"}
        train.write_bytes(line(wrong) + line(good))
        (self.data / "dev.jsonl").write_bytes(line({"prompt": "Separate question."}))
        self.invoke("--out", past)
        ledger = past / "reviews/sample.jsonl"
        decisions = [json.loads(raw) for raw in ledger.read_bytes().splitlines()]
        for item in decisions:
            if item["row"]["prompt"] == wrong["prompt"]:
                item.update(verdict="fail", category="logic", evidence="Returns 5 for x=3.")
            else:
                item.update(verdict="pass", evidence="Four is correct.")
        ledger.write_bytes(b"".join(map(line, decisions)))
        self.invoke("--finish", past)
        masked = {
            "messages": [
                {"role": "user", "content": "Diagnose this."},
                {"role": "assistant", "weight": 0, "content": block},
                {"role": "user", "content": "What's wrong?"},
                {"role": "assistant", "content": "It adds two instead of multiplying by two."},
            ]
        }
        wrapped = {"prompt": "Compute twice a number.", "completion": "Try this.\n" + block}
        fixed = {"prompt": wrong["prompt"], "completion": block.replace("+", "*")}
        train.write_bytes(b"".join(map(line, [good, wrapped, masked, fixed, wrong])))
        self.invoke("--prior-review", past, "--per-stratum", "0", "--out", now)
        report = load(now / "scan/report.json")
        issues = report["train"]["issues"]
        self.assertEqual(issues["prior_python_body"], 2)
        self.assertEqual(issues["prior_example"], 1)
        self.assertEqual(issues["prior_final_target"], 1)
        self.assertEqual(report["heldout"]["rows"], 1)
        self.assertEqual(report["inputs"][0]["cross_split_lines"], 0)
        matches = [json.loads(x) for x in (now / "scan/findings.jsonl").read_bytes().splitlines()]
        witness = next(x for x in matches if x["ref"] == "1:2")
        failed = next(item for item in decisions if item["verdict"] == "fail")
        self.assertEqual(
            witness["issues"]["prior_python_body"], f"{failed['audit_id']}/{failed['ref']}"
        )
        self.assertEqual(load(now / "summary.json")["targeted_only"]["fail"], 0)
        self.assertGreater(load(now / "summary.json")["targeted_only"]["pending"], 0)
        decisions[0]["row"]["prompt"] = "Changed."
        ledger.write_bytes(b"".join(map(line, decisions)))
        self.assertIn("differs", self.invoke("--prior-review", past, status=2))

    def test_only_fresh_failures_on_identical_conversations_expose_prior_passes(self):
        old = self.tmp / "previous"
        train = self.data / "train.jsonl"
        turns = [
            {"role": "user", "content": "PRIVATE divisor?"},
            {"role": "assistant", "content": "Three."},
            {"role": "user", "content": "Divide ten by it."},
            {"role": "assistant", "content": "10 / 3 = 3.33"},
        ]
        clean = {"prompt": "Double two.", "answer": "Four."}
        train.write_bytes(line({"id": "old", "window": 8, "messages": turns}) + line(clean))
        self.invoke("--out", old, "--keep-views")
        ledger = old / "reviews/sample.jsonl"
        earlier = list(map(json.loads, ledger.read_bytes().splitlines()))
        for item in earlier:
            item.update(verdict="pass", evidence="Accepted the approximation.")
        ledger.write_bytes(b"".join(map(line, earlier)))
        previous = next(item for item in earlier if "messages" in item["row"])
        witness = f"{previous['audit_id']}/{previous['ref']}"
        self.packed_fixture(old)
        redacted = self.tmp / "redacted"
        self.invoke("--out", redacted, "--redact")
        path = redacted / "reviews/sample.jsonl"
        path.write_bytes(
            b"".join(
                line(dict(json.loads(raw), verdict="pass", evidence="Previously accepted."))
                for raw in path.read_bytes().splitlines()
            )
        )
        rows = [
            clean,
            {"id": "new", "window": 45, "messages": turns},
            {"messages": [dict(turns[0], content="Another divisor?"), *turns[1:]]},
            {"messages": [turns[0], dict(turns[1], weight=0), *turns[2:]]},
        ]
        train.write_bytes(b"".join(map(line, rows)))
        for queue, draw, option in (("sample", 5, "--keep-views"), ("targeted", 0, "--redact")):
            out = self.tmp / queue
            self.invoke(
                "--out",
                out,
                "--prior-review",
                old,
                "--prior-review",
                redacted,
                "--per-stratum",
                draw,
                "--examples",
                5,
                option,
            )
            key = "sample" if draw else "targeted_only"
            self.assertEqual(load(out / "comparison.json")[key]["prior_pass_conflicts"], {})
            self.assertNotIn(witness, (out / "REPORT.md").read_text())
            self.assertNotIn("prior_", (out / "scan/findings.jsonl").read_text())
            form = out / f"reviews/{queue}.jsonl"
            self.assertNotIn(witness, form.read_text())
            decisions = list(map(json.loads, form.read_bytes().splitlines()))
            self.assertEqual(len(decisions), 4 if draw else 3)
            for item in decisions:
                self.assertIsNone(item["verdict"])
                if item["ref"] == "1:1":
                    item.update(verdict="pass", evidence="Correct.")
                else:
                    item.update(verdict="fail", category="math", evidence="False exact equality.")
            form.write_bytes(b"".join(map(line, decisions)))
            if draw:
                self.packed_fixture(out)
            self.invoke("--finish", out)
            result = load(out / "comparison.json")[key]
            self.assertEqual(result["prior_pass_conflicts"], {"1:2": [witness]})
            self.assertEqual(result["by_verdict"]["fail"]["rows"], 3)
            self.assertIn(witness, (out / "REPORT.md").read_text())
            self.assertNotIn("PRIVATE", str(result) + (out / "REPORT.md").read_text())

    def test_prior_failure_matches_only_the_last_supervised_target_as_a_final_target(self):
        old, new = self.tmp / "before", self.tmp / "after"
        thread = [
            {"role": "user", "content": "Start at two."},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "Add three."},
            {"role": "assistant", "content": "6"},
        ]
        train = self.data / "train.jsonl"
        train.write_bytes(line({"messages": thread}))
        self.invoke("--out", old)
        ledger = old / "reviews/sample.jsonl"
        decision = load(ledger)
        decision.update(verdict="fail", category="arithmetic", evidence="2 + 3 is 5.")
        ledger.write_bytes(line(decision))
        corrected = [*thread[:-1], {"role": "assistant", "content": "5"}]
        extended = thread + [
            {"role": "user", "content": "Now double it."},
            {"role": "assistant", "content": "12"},
        ]
        train.write_bytes(line({"messages": corrected}) + line({"messages": extended}))
        self.invoke("--prior-review", old, "--redact", "--out", new)
        issues = load(new / "scan/report.json")["train"]["issues"]
        self.assertEqual(issues["prior_final_target"], 1)
        self.assertNotIn("prior_example", issues)
        self.assertNotIn("Add three.", (new / "scan/findings.jsonl").read_text())

    def test_compare_scans_is_sensitive_to_example_order_but_not_location_or_draw(self):
        first, second, third = (self.tmp / name for name in ("first", "second", "third"))
        train = self.data / "train.jsonl"
        a = line({"prompt": "Count.", "completion": "One."})
        b = line({"prompt": "Continue.", "completion": "Two."})
        train.write_bytes(a + b)
        self.invoke("--out", first)
        train = train.rename(self.data / "train-new.jsonl")
        self.invoke("--out", second, "--seed", "72")
        self.assertEqual(compare(first, second)["changed"], [])
        train.write_bytes(b + a)
        self.invoke("--out", third, "--seed", "72")
        self.assertEqual(compare(second, third)["changed"], ["train/1"])
        with self.assertRaisesRegex(ValueError, "audit directory"):
            compare(first, self.data)

    def test_split_json_and_prompt_completion_mask(self):
        data = {
            "train": [
                {
                    "prompt": [
                        {"role": "user", "content": "Earlier?"},
                        {"role": "assistant", "content": "Unscored."},
                        {"role": "user", "content": "Next?"},
                    ],
                    "completion": [{"role": "assistant", "content": "Scored."}],
                }
            ],
            "test": [{"question": "Earlier?", "answer": "Unscored."}],
        }
        (self.data / "bundle.json").write_bytes(line(data))
        out = self.tmp / "audit"
        self.invoke("--out", out, "--keep-views")
        report = load(out / "scan/report.json")
        self.assertEqual(report["train"]["assistant_turns"], 1)
        self.assertNotIn("heldout_final_target", report["train"]["issues"])
        self.assertEqual(load(out / "views/1.jsonl")["messages"][1]["weight"], 0)
        self.assertEqual(
            [i["member"] for i in load(out / "inputs.json")["inputs"]], ["train", "test"]
        )

    def test_markdown_indentation_does_not_change_python_syntax_or_overlap(self):
        out = self.tmp / "audit"
        block = "```python\ndef inc(x):\n    return x + 1\n```"
        nested = "\n".join("  " + line for line in block.splitlines())
        rows = [
            {"prompt": "Show one item.", "completion": "- Example:\n" + nested},
            {"prompt": "Increment.", "completion": nested},
            {"prompt": "Try again.", "completion": nested.replace("    return", "return")},
            {"prompt": "One more.", "completion": nested.replace("def inc", "  def inc")},
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, rows)))
        (self.data / "test.jsonl").write_bytes(line({"prompt": "Add one.", "completion": block}))
        self.invoke("--out", out)
        train = load(out / "scan/report.json")["train"]
        self.assertEqual(train["reference_checks"]["python_ast"]["pass"], 1)
        issues = {
            entry["ref"]: entry["issues"]
            for entry in map(json.loads, (out / "scan/findings.jsonl").read_text().splitlines())
        }
        for ref in ("1:1", "1:2"):
            self.assertNotIn("python_parse_error", issues[ref])
            self.assertEqual(issues[ref]["heldout_python_body"], "2:1")
        for ref in ("1:3", "1:4"):
            self.assertIn("fail.python_ast", issues[ref])
            self.assertNotIn("heldout_python_body", issues[ref])

    def test_failed_reviews_distinguish_syntax_from_behavior(self):
        code = "```python\ndef clear(path): path.unlink()\n```"
        rows = [
            {"source": "code", "prompt": "Read file A.", "completion": code},
            {"source": "code", "prompt": "Read file B.", "completion": code},
            {"source": "chat", "prompt": "Greet me.", "completion": "PRIVATE"},
            {"source": "math", "prompt": "Add two and three.", "completion": "7"},
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, rows)))
        side = self.tmp / "checks.jsonl"
        rules = [{}, {}, {}, {"sum": {"number": "5"}, "trace": {"status": "unknown"}}]
        side.write_bytes(
            b"".join(
                line({"sha256": hashlib.sha256(line(row)).hexdigest(), "checks": checks})
                for row, checks in zip(rows, rules, strict=True)
            )
        )
        out = self.tmp / "audit"
        self.invoke("--out", out, "--checks", side, "--per-stratum", "1", "--redact")
        report = (out / "REPORT.md").read_text()
        self.assertIn("deletion code", report)
        self.assertIn("isolated runner", report)
        for path in (out / "reviews").glob("*.jsonl"):
            forms = list(map(json.loads, path.read_bytes().splitlines()))
            for item in forms:
                item.update(verdict="fail", category="wrong_answer", evidence="PRIVATE review")
            path.write_bytes(b"".join(map(line, forms)))
        self.invoke("--finish", out)
        comparison = load(out / "comparison.json")
        sample = comparison["sample"]
        self.assertEqual(sample["by_verdict"]["fail"]["no_checks"], 1)
        self.assertEqual(sample["by_verdict"]["fail"]["all_applied_checks_pass"], 1)
        self.assertEqual(sample["checks_on_failures"]["python_ast"]["pass"], 1)
        self.assertEqual(sample["checks_on_failures"]["sum"]["fail"], 1)
        self.assertEqual(sample["checks_on_failures"]["trace"]["unknown"], 1)
        targeted = comparison["targeted_only"]
        self.assertEqual(targeted["by_verdict"]["fail"]["no_checks"], 0)
        self.assertEqual(set(targeted["checks_on_failures"]), {"python_ast"})
        report = (out / "REPORT.md").read_text()
        self.assertIn("python_ast", report)
        self.assertNotIn("PRIVATE", report + str(comparison))

    def test_redacted_evidence_and_exit_status(self):
        out = self.tmp / "audit"
        row = {
            "prompt": "SECRET_A",
            "answer": "SECRET_B",
            "checks": {"untrusted": {"status": "pass"}},
        }
        original = line(row)
        path = self.data / "training.jsonl"
        path.write_bytes(original)
        (self.data / "dev.jsonl").write_bytes(line({"question": "Test"}))
        side = self.tmp / "checks.jsonl"
        side.write_bytes(
            line(
                {
                    "sha256": hashlib.sha256(original).hexdigest(),
                    "checks": {"oracle": {"exact": "SECRET_C"}},
                }
            )
        )
        self.invoke("--out", out, "--checks", side, "--redact")
        train = load(out / "scan/report.json")["train"]
        self.assertEqual(set(train["reference_checks"]), {"oracle"})
        self.assertEqual(train["reference_checks"]["oracle"]["fail"], 1)
        for file in out.rglob("*"):
            if file.is_file():
                self.assertNotIn(b"SECRET_", file.read_bytes())
        path.write_bytes(line({**row, "answer": "Changed"}))
        self.assertIn("do not match", self.invoke("--checks", side, status=2))

    def test_csv_tsv_and_diagnostic_reviews(self):
        (self.data / "train.csv").write_text(
            'prompt,completion\n"Say something","Line one\nLine two"\n'
        )
        (self.data / "dev.tsv.gz").write_bytes(gzip.compress(b"question\tanswer\nPing\tPong\n"))
        out = self.tmp / "audit"
        self.invoke("--out", out)
        sample = out / "reviews/sample.jsonl"
        review = load(sample)
        self.assertEqual(review["row"]["completion"], "Line one\nLine two")
        review.update(verdict="pass", evidence="Contains an utterance.")
        sample.write_bytes(line(review))
        self.invoke("--finish", out, status=0)
        (out / "scan/findings.jsonl").write_bytes(b"{}\n")
        self.assertIn("changed report", self.invoke("--finish", out, status=2))

    def test_no_heldout_and_ambiguous_datasets(self):
        (self.data / "export.jsonl").write_bytes(line({"prompt": "A", "answer": "B"}))
        self.assertIn("no unambiguous training files", self.invoke(status=2))
        for sub in ("old", "current"):
            (self.data / sub).mkdir()
            (self.data / sub / "train.jsonl").write_bytes(line({"prompt": "A", "answer": "B"}))
        self.assertIn("multiple possible training", self.invoke(status=2))
        out = self.tmp / "audit"
        self.invoke("--train", self.data / "current", "--out", out)
        self.assertIn("Split overlap is unknown", (out / "REPORT.md").read_text())
        self.assertIn(
            "supplied twice",
            self.invoke(
                "--train",
                self.data / "export.jsonl",
                "--heldout",
                self.data / "export.jsonl",
                status=2,
            ),
        )
        self.invoke("--train", self.data / "current", "--out", out, status=2)

    def test_invalid_lines_and_incomplete_adapters_have_no_clean_result(self):
        (self.data / "train.jsonl").write_bytes(
            b'{"prompt":"Q","prompt":"A"}\n'
            + line({"messages": "not a chat"})
            + line({"text": "a flattened transcript"})
            + line({"question": "x", "answer": "y"})
        )
        (self.data / "validation.arrow").write_bytes(b"unsupported")
        out = self.tmp / "audit"
        self.invoke("--out", out)
        self.assertEqual(load(out / "scan/report.json")["train"]["rows"], 1)
        self.assertEqual(load(out / "summary.json")["excluded_invalid_train_lines"], 3)
        self.assertIn("unassigned candidate", (out / "REPORT.md").read_text())
        self.assertIn(
            "unsupported file", self.invoke("--train", self.data / "validation.arrow", status=2)
        )

    def test_streaming_array_and_wrappers(self):
        val = ']. , [ ] \\\\ "/ \n☃' * 12000
        path = self.data / "train.json.gz"
        path.write_bytes(
            gzip.compress(
                line([{"question": val, "answer": "OK"}, {"instruction": "Read", "output": "book"}])
            )
        )
        (self.data / "dev.json").write_bytes(line({"records": [{"prompt": "Other"}]}))
        out = self.tmp / "audit"
        self.invoke("--out", out, "--keep-views")
        self.assertEqual(
            json.loads((out / "views/1.jsonl").read_bytes().splitlines()[0])["prompt"], val
        )
        self.assertEqual(load(out / "scan/report.json")["train"]["rows"], 2)
        for bad in (b"[{},]", b"[{}", b"[[3]] false", b"[[{},]"):
            with self.subTest(bad=bad):
                path.write_bytes(gzip.compress(bad))
                self.invoke(status=2)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional pyarrow environment")
    def test_parquet(self):
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        pq.write_table(
            pa.Table.from_pylist([{"prompt": "East", "completion": "right"}]),
            self.data / "train.parquet",
        )
        (self.data / "test.jsonl").write_bytes(line({"question": "West", "answer": "left"}))
        out = self.tmp / "audit"
        self.invoke("--out", out, site=True)
        self.assertEqual(load(out / "scan/report.json")["train"]["rows"], 1)

    @unittest.skipUnless(os.getenv("SFT_V5_BUNDLE"), "requires a trusted ARO environment")
    def test_replay_binds_working_ledgers_and_reports_missing_decisions(self):
        from check_aro_repairs import replay

        out = self.tmp / "audit"
        rows = [
            {
                "source": "arithmetic",
                "messages": [
                    {"role": "user", "content": f"Add {n} and 1."},
                    {"role": "assistant", "content": f"{n} + 1 = 8"},
                ],
                "scored_tokens": 5,
            }
            for n in (2, 3)
        ]
        (self.data / "train.jsonl").write_bytes(b"".join(map(line, rows)))
        self.invoke("--out", out, "--per-stratum", "1", "--keep-views")
        base = self.packed_fixture(out)
        initial = replay(base, [], "full")
        self.assertEqual(initial["review_coverage"]["pending"], 2)
        self.assertEqual(initial["review_coverage"]["replayed"], 0)
        sample = out / "reviews/sample.jsonl"
        failed = dict(load(sample), verdict="fail", category="arithmetic", evidence="Wrong sum.")
        sample.write_bytes(line(failed))
        partial = replay(base, [], "full")
        self.assertEqual(partial["review_coverage"]["pending"], 1)
        self.assertEqual(partial["unresolved_failures"], [failed["ref"]])
        targeted = out / "reviews/targeted.jsonl"
        other = dict(load(targeted), verdict="fail", category="arithmetic", evidence="Wrong sum.")
        targeted.write_bytes(line(other))
        complete = replay(base, [], "full")
        self.assertEqual(complete["review_coverage"]["pending"], 0)
        self.assertCountEqual(complete["unresolved_failures"], [failed["ref"], other["ref"]])
        targeted.write_bytes(line(dict(other, audit_id="unrelated")))
        with self.assertRaisesRegex(ValueError, "foreign audit"):
            replay(base, [], "full")
        self.assertEqual(replay(base, [sample], "full")["unresolved_failures"], [failed["ref"]])

    @unittest.skipUnless(os.getenv("SFT_V5_BUNDLE"), "requires a trusted ARO environment")
    def test_clean_replay_requires_a_completed_random_review(self):
        from aro.train import posttrain_config

        config = (
            Path(posttrain_config.__file__).resolve().parents[3] / "configs/posttrain/data.json"
        )
        cfg = posttrain_config.load_data_config(config)
        record = {
            "source": "smoltalk2_everyday",
            "messages": [
                {"role": "user", "content": "How do I mark a page in a book?"},
                {"role": "assistant", "content": "Place a paper bookmark between the pages."},
            ],
            "scored_tokens": 8,
        }
        (self.data / "train.jsonl").write_bytes(line(record))

        def check(n, verdict, status):
            out = self.tmp / f"review-{n}-{verdict}"
            self.invoke("--out", out, "--per-stratum", str(n), "--keep-views")
            base = self.packed_fixture(out, data_sha=cfg.canonical_sha256())
            if verdict:
                path = out / "reviews/sample.jsonl"
                decision = dict(load(path), verdict=verdict, evidence="Checked the whole reply.")
                if verdict == "uncertain":
                    decision.update(category="ambiguous", evidence="Unclear which type of book.")
                path.write_bytes(line(decision))
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    SCRIPT.with_name("check_aro_repairs.py"),
                    base,
                    "--require-clean",
                    "--data-config",
                    config,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, status, result.stderr + result.stdout)
            self.assertEqual(
                json.loads(result.stdout)["review_coverage"]["replayed"], int(bool(verdict))
            )

        check(0, None, 1)
        check(1, None, 1)
        check(1, "uncertain", 1)
        check(1, "pass", 0)

    def packed_fixture(self, out, *, data_sha=None):
        """Wrap a trusted single-shard scan in the packed reader's report layout."""
        base = out / "packed"
        base.mkdir()
        for name in ("scan", "checks.jsonl", "views"):
            (out / name).rename(base / name)
        train = base / "views/train.jsonl"
        (base / "views/1.jsonl").rename(train)
        artifacts = {
            "views/train.jsonl": {"sha256": hashlib.sha256(train.read_bytes()).hexdigest()}
        }
        for name, value in (
            (
                "verified.json",
                {
                    "absent_optional_splits": [],
                    "capability_panel_sha256": {} if data_sha else {"a": "1"},
                    "data_config_sha256": data_sha,
                },
            ),
            ("evidence.json", {"probes": {"capability_overlap": {"rows": 1}}}),
        ):
            data = line(value)
            (base / name).write_bytes(data)
            artifacts[name] = {"sha256": hashlib.sha256(data).hexdigest()}
        project = load(out / "project.json")
        result = line({"audit_id": project["audit_id"], "artifacts": artifacts})
        (base / "result.json").write_bytes(result)
        del project["run_id"]
        project.update(adapter="packed", result_sha256=hashlib.sha256(result).hexdigest())
        project["run_id"] = digest(project).hex()
        (out / "project.json").write_bytes(line(project))
        return base

    def test_packed_exclusions_reach_the_final_report(self):
        (self.data / "train.jsonl").write_bytes(line({"prompt": "Test", "completion": "It works."}))
        (self.data / "dev.jsonl").write_bytes(line({"prompt": "Other"}))
        out = self.tmp / "audit"
        self.invoke("--out", out, "--keep-views")
        sample = out / "reviews/sample.jsonl"
        sample.write_bytes(line(dict(load(sample), verdict="pass", evidence="Valid test answer.")))
        self.invoke("--finish", out, status=0)
        base = self.packed_fixture(out)
        self.invoke("--finish", out, status=1)
        self.assertRegex((out / "REPORT.md").read_text(), r"(?im)capability.*\b1\b")
        (base / "evidence.json").write_bytes(b"{}")
        self.assertIn("changed packed evidence", self.invoke("--finish", out, status=2))

    def test_packed_discovery_does_not_import_or_run_local_code(self):
        bundle = self.project / "tmp" / "sample"
        build = bundle / "release"
        (build / "sft_L2048").mkdir(parents=True)
        for p in (
            bundle / "tokenizer.json",
            bundle / "token_byte_lengths.bin",
            build / "manifest.json",
            build / "sft_L2048/ids.bin",
        ):
            p.write_bytes(b"")
        self.assertIn("packed bundle detected", self.invoke(status=2))


if __name__ == "__main__":
    unittest.main()
