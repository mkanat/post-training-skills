"""Run with python3 -B -m unittest discover -s tests -p test_preference_audit.py."""

import gzip
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills/preference-review/scripts/audit_preferences.py"
)


def case(key="one", group="g", **extra):
    return (
        dict(id=key, panel="fixed", group_id=group, chosen_tokens=4, rejected_tokens=2)
        | extra
    )


def obs(key="one", policy="parent", **extra):
    return (
        case(key)
        | dict(
            checkpoint=policy,
            protocol="frozen",
            chosen_sum=-4.0,
            rejected_sum=-3.0,
            passed=True,
            valid_stop=True,
            output_tokens=10,
        )
        | extra
    )


class AuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.attempt = 0

    def write(self, name, *rows):
        path = self.work / name
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row) if isinstance(row, dict) else row, file=stream)
        return path

    def cli(self, *args, error=None, aro=False):
        self.attempt += 1
        self.out = self.work / str(self.attempt)
        script = SCRIPT.with_name("export_aro_preferences.py") if aro else SCRIPT
        target = "receipt.json" if aro else "report.json"
        proc = subprocess.run(
            [sys.executable, "-B", script, *args, "--out", self.out],
            cwd=self.work,
            text=True,
            capture_output=True,
            check=False,
        )
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse((self.out / target).exists())
            self.error_text = proc.stderr
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads((self.out / target).read_text())
        return data if aro else data["analysis"]

    def test_documented_examples_are_jsonl(self):
        doc = (SCRIPT.parents[1] / "references/quality-audit.md").read_text()
        blocks = re.findall(r"\x60{3}jsonl\n(.*?)\n\x60{3}", doc, re.S)
        pairs, updates, roster, obs = [
            self.write("example" + str(i), *block.splitlines())
            for i, block in enumerate(blocks)
        ]
        self.assertEqual(self.cli("pairs", pairs)["train"]["slices"]["all"]["pairs"], 1)
        self.assertEqual(self.cli("updates", updates)["skipped"], 1)
        result = self.cli("compare", roster, obs, "--measure", "both")
        self.assertEqual(
            result["checkpoints"][0]["slices"]["all"]["means"]["rank_only"], 1
        )

    def test_independent_review_reconciles_sides_and_rejects_stale_material(self):
        rows = [
            dict(
                id=str(i),
                source="internal",
                prompt=f"Private {i}",
                chosen="gold",
                rejected="other",
            )
            for i in range(8)
        ]
        path = self.write("paired", *rows)
        self.cli("pairs", path, "--review-form")
        form = [
            json.loads(s)
            for s in (self.out / "review_form.jsonl").read_text().splitlines()
        ]
        self.assertEqual({r["A"] for r in form}, {"gold", "other"})
        self.assertTrue(
            all(set(r) == {"item", "prompt", "A", "B", "verdict"} for r in form)
        )
        yes = [r | dict(verdict="A" if r["A"] == "gold" else "B") for r in form]
        no = [
            dict(item=r["item"], verdict="B" if r["A"] == "gold" else "A") for r in form
        ]
        no[0]["verdict"] = "both_bad"
        first = self.write("one", *reversed(yes))
        second = self.write("two", *no)
        result = self.cli("pairs", path, "--decisions", first, "--decisions", second)
        summary = result["independent_review"]["slices"]["all"]
        self.assertEqual(summary["chosen"], 8)
        self.assertEqual(summary["both_sides_supported"], 7)
        self.assertEqual(summary["both_bad"], 1)
        self.assertIsNone(result["train"]["slices"]["all"]["votes"])
        for f in self.out.iterdir():
            self.assertNotIn("Private", f.read_text())
        self.cli(
            "pairs",
            path,
            "--decisions",
            first,
            "--decisions",
            first,
            error="repeated review",
        )
        self.cli(
            "pairs",
            path,
            "--decisions",
            self.write("part", *no[1:]),
            error="missing ballots",
        )
        self.cli(
            "pairs",
            path,
            "--decisions",
            self.write("mutated", yes[0] | dict(A="wrong")),
            error="changed content",
        )
        self.cli(
            "pairs",
            path,
            "--decisions",
            first,
            "--seed",
            "0",
            error="unknown or duplicate",
        )

    def test_rating_gap_coverage(self):
        base = dict(
            id="one",
            source="A",
            prompt="p",
            chosen="x",
            rejected="y",
            chosen_score=2,
            rejected_score=1,
        )
        train = self.write(
            "pairs",
            base,
            base | dict(id="two", chosen_score=0),
            base | dict(id="three", source="B", chosen_score=1),
            dict(id="four", prompt="other", chosen="y", rejected="z"),
        )
        result = self.cli("pairs", train)["train"]["slices"]["all"]
        gaps = result["rating_gaps_by_source"]
        self.assertEqual(
            gaps["A"], dict(available=2, mean=0, min=-1, max=1, ties=0, reversed=1)
        )
        self.assertEqual(gaps["B"]["ties"], 1)
        self.assertIsNone(result["votes"])
        self.cli(
            "pairs",
            self.write(
                "overflow", base | dict(chosen_score=1e308, rejected_score=-1e308)
            ),
            error="nonfinite",
        )

    def test_first_divergence_can_disagree_with_overall_rank(self):
        roster = self.write("r", case())
        row = obs(chosen_next_logp=math.log(0.25), rejected_next_logp=math.log(0.7))
        results = self.cli("compare", roster, self.write("o", row), "--measure", "rank")
        means = results["checkpoints"][0]["slices"]["all"]["means"]
        self.assertEqual(means["win"], 1)
        self.assertEqual(means["first_divergence_win"], 0)
        self.assertAlmostEqual(means["first_divergence_gap"], math.log(0.25 / 0.7))
        self.cli(
            "compare",
            roster,
            self.write("invalid", row | dict(chosen_next_logp=0)),
            "--measure",
            "rank",
            error="distinct next-token",
        )

    def test_generation_text_without_candidates(self):
        roster = self.write("roster", case(), case("x"))
        answer = "A hidden phrase\nA hidden phrase"
        result = self.cli(
            "compare",
            roster,
            self.write("gens", obs(generated=answer), obs("x", generated=answer)),
            "--measure",
            "generation",
        )
        stats = result["checkpoints"][0]["slices"]["all"]
        self.assertEqual(stats["means"]["repeated_line"], 1)
        self.assertEqual(
            stats["visible_answers"], dict(distinct=1, most_common_count=2)
        )
        self.assertNotIn("matches_chosen", stats["means"])
        for path in self.out.iterdir():
            self.assertNotIn("hidden phrase", path.read_text())

    def test_secondary_grader_derives_controls_from_public_instructions(self):
        spec = importlib.util.spec_from_file_location(
            "aro_regrade", SCRIPT.with_name("aro_regrade.py")
        )
        grade = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grade)
        p = "Use at least 9 whitespace-separated words.\nDoor opens."
        a = "Door opens. Registration is now open for all visitors."
        self.assertTrue(grade.check_text("minimum", p, a))
        self.assertFalse(grade.check_text("minimum", p, a.replace("opens.", "shuts.")))
        self.assertFalse(grade.check_text("minimum", p, a.replace("now ", "")))
        prompt = "Start with ID alone on line one. Give exactly 2 bullets.\nRed; Blue"
        self.assertTrue(grade.check_text("stars", prompt, "ID\n* Red\n* Blue"))
        self.assertFalse(grade.check_text("stars", prompt, "ID\n* Blue\n* Blue"))
        prompt = "Return the sum of list entries x where x <= 3.\n" + "\n".join(
            [
                "assert fn([1, 2], 2) == 3",
                "assert fn([3], 1) == 3",
                "assert fn([-4], 1) == -4",
            ]
        )
        name, args, expected = grade.python_calls(prompt)
        self.assertEqual(name, "fn")
        self.assertEqual(len(args), 11)
        self.assertTrue(all(len(xs) == size for xs, size in args))
        self.assertEqual(expected[:7], (3, 3, -4, 0, 3, -7, 9))
        self.assertEqual(expected[-1], 3)
        with self.assertRaisesRegex(ValueError, "disagree"):
            grade.python_calls(prompt.replace("sum", "count"))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            grade.python_calls(prompt.replace("fn([3], 1)", "fn([3], 3)"))

    def test_simpo_readout_counts_ties_and_ranking_reversals(self):
        spec = importlib.util.spec_from_file_location(
            "export_aro_preferences", SCRIPT.with_name("export_aro_preferences.py")
        )
        exporter = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            spec.loader.exec_module(exporter)
        finally:
            sys.path.pop(0)
        rows = [
            dict(simpo_gap=a, packed_gap=b, simpo_max_token_abs_difference=err)
            for a, b, err in [(0, -1, 1.0), (1, -1, 2.5), (0, 0, 0), (1, 0.5, 0.5)]
        ]
        self.assertEqual(
            exporter.summarize_readout(rows),
            dict(
                checked=4,
                max_token_abs_difference=2.5,
                max_mean_gap_abs_difference=2,
                rank_disagreements=2,
            ),
        )

    def test_scoring_needs_a_pinned_checkpoint_before_importing_the_project(self):
        for mode, args in [
            ("pairs", ["--build", "data"]),
            (
                "preview",
                ["--config", "cfg", "--public-cache", "public", "--sft-build", "prior"],
            ),
        ]:
            self.cli(
                mode,
                *args,
                "--tokenizer",
                "tok",
                "--sample",
                "1",
                "--checkpoint",
                "model",
                aro=True,
                error="rescore requires",
            )

    def test_aro_history_excludes_ranking_cases_and_refuses_partial_reports(self):
        case = dict(
            case_id="one",
            domain="visible",
            group_id="task",
            passed=True,
            valid_stop=False,
            output_tokens=7,
        )
        summary = dict(eligible=1, passed=1, valid_stop_rate=0.0)
        report = dict(
            checkpoint_sha256="abc",
            panel_kind="dev",
            panel_sha256="test",
            truncated_by_deadline=False,
            cases=[case, case | dict(case_id="two", domain="preference")],
            domains={"visible": summary, "preference": summary},
        )
        path = self.write("archive", dict(report=report))
        self.cli("history", path, "--protocol", "original", aro=True)
        folder = self.out
        result = self.cli(
            "compare",
            folder / "observed.jsonl",
            folder / "observations_0.jsonl",
            "--measure",
            "generation",
            "--observed-roster",
        )
        self.assertEqual(result["checkpoints"][0]["slices"]["all"]["cases"], 1)
        for override in (dict(truncated_by_deadline=True), dict(panel_kind="locked")):
            self.cli(
                "history",
                self.write("bad", report | override),
                "--protocol",
                "old",
                aro=True,
                error="complete development",
            )
        self.cli(
            "history",
            self.write("bad", report | dict(cases=[case])),
            "--protocol",
            "old",
            aro=True,
            error="reconcile",
        )
        summary["passed"] = 0
        self.cli(
            "history",
            self.write("bad", report),
            "--protocol",
            "old",
            aro=True,
            error="verdict",
        )

    def test_aro_updates_separate_deltas_and_running_counters(self):
        attempt = dict(
            stage="pref",
            step=1,
            stepped=True,
            skipped_reason=None,
            consumed_tokens=20,
            scored_tokens=13,
            global_count=3.0,
            loss=1.0,
            grad_norm=1.0,
            lr=0.01,
            metrics=dict(
                pair_count=3.0,
                consumed_tokens=20.0,
                scored_tokens=13.0,
                chosen_nll=0.2,
                rejected_nll=0.3,
                margin=0.1,
                win_rate=1.0,
            ),
        )
        second = attempt | dict(step=2, scored_tokens=26, consumed_tokens=40)
        snapshot = dict(
            step=2,
            stage="pref",
            consumed_tokens=40,
            scored_tokens=26,
            parent_sha256="parent",
            input_sha256="build",
            tokenizer_sha256="tok",
        )
        boundary = dict(infer_sha256="final", snapshot=snapshot)
        log = self.write("log", attempt, second)
        receipt = self.cli(
            "updates", log, "--boundary", self.write("boundary", boundary), aro=True
        )
        self.assertEqual(receipt["totals"]["scored_tokens"], 26)
        result = self.cli("updates", self.out / "updates.jsonl")
        self.assertEqual(result["committed"]["consumed_tokens"], 40)
        snapshot["step"] = 3
        self.cli(
            "updates",
            log,
            "--boundary",
            self.write("wrong", boundary),
            aro=True,
            error="final boundary",
        )
        self.cli(
            "updates",
            self.write("bad", attempt, second | dict(scored_tokens=13)),
            aro=True,
            error="cumulative",
        )
        self.cli(
            "updates",
            self.write("bad", attempt | dict(global_count=2)),
            aro=True,
            error="denominator",
        )

    def test_pairs_and_overlap(self):
        base = dict(
            prompt="P Secret",
            chosen="Yes",
            rejected="yes",
            source="manual",
            group_id="a",
            family="caps",
            chosen_tokens=2,
            rejected_tokens=2,
        )
        lines = [
            base | dict(id="a", votes={"chosen": 1, "rejected": 2}),
            base | dict(id="b", chosen="yes", rejected="Yes"),
            base
            | dict(
                id="c",
                prompt="Q",
                chosen="a\nb",
                rejected="a\n\nb",
                rejected_tokens=3,
                features={"tag": [1, 0]},
            ),
        ]
        train = self.write("pairs.jsonl.gz", *lines)
        heldout = self.write("held.jsonl", base | dict(id="d", prompt="p    secret"))
        args = [
            "pairs",
            train,
            "--sample",
            "2",
            "--heldout",
            heldout,
            "--expected-pairs",
            "3",
        ]
        data = self.cli(*args)
        overall = data["train"]["slices"]["all"]
        self.assertEqual(
            overall["features"]["shorter_tokens"]["half_tie_accuracy"], 2 / 3
        )
        self.assertEqual(overall["features"]["custom.tag"]["available"], 1)
        self.assertEqual(overall["features"]["blank_line"]["losses"], 1)
        self.assertEqual(overall["votes"]["rejected_leads"], 1)
        self.assertEqual(data["train"]["issue_counts"]["reversed_label"], 1)
        self.assertEqual(data["overlap"]["prompt"]["distinct_shared"], 0)
        self.assertEqual(data["overlap"]["folded_prompt"]["distinct_shared"], 1)
        self.assertEqual(data["overlap"]["group_id"]["distinct_shared"], 1)
        sample = (self.out / "sample.jsonl").read_bytes()
        self.assertEqual(len(sample.splitlines()), 2)
        for path in self.out.iterdir():
            self.assertNotIn("Secret", path.read_text())
        self.cli(*args)
        self.assertEqual(sample, (self.out / "sample.jsonl").read_bytes())
        self.cli("pairs", train, "--expected-pairs", "4", error="count differs")

    def test_input_validation(self):
        for line, error in [
            ('{"id":"once","id":"twice"}', "duplicate JSON"),
            ('{"extra":NaN}', "nonfinite JSON"),
            ({"id": "a", "prompt": "", "chosen": "x", "rejected": "y"}, "prompt"),
            (
                {
                    "id": "a",
                    "prompt": "p",
                    "chosen": "x",
                    "rejected": "y",
                    "votes": {"tie": -1},
                },
                "tie",
            ),
        ]:
            self.cli("pairs", self.write("p", line), error=error)

    def test_one_parent_and_objective(self):
        r = self.write("roster", case())
        parent = self.write("parent", obs())
        args = [
            "compare",
            r,
            parent,
            "--measure",
            "rank",
            "--objective",
            "simpo",
            "--beta",
            "2",
            "--gamma",
            "0.5",
            "--anchor",
            "0.1",
        ]
        result = self.cli(*args)
        stats = result["checkpoints"][0]["slices"]["all"]
        self.assertEqual(stats["ranking"]["max_additional_strict_wins"], 0)
        means = stats["means"]
        self.assertEqual(means["mean_gap"], 0.5)
        self.assertEqual(means["sum_gap"], -1)
        self.assertEqual(means["logit"], 0.5)
        self.assertAlmostEqual(means["loss"], math.log1p(math.exp(-0.5)) + 0.1)
        self.assertAlmostEqual(means["gap_sensitivity"], 2 / (1 + math.exp(0.5)))
        self.assertNotIn("pass_and_stop", means)
        gate = self.cli(*args, "--required-gain", "1")["raw_win_requirement"]
        self.assertFalse(gate["possible"])
        self.assertEqual(gate["target_wins"], 2)
        self.cli(*args[:-4], error="gamma")

    def test_template_clustering_cannot_split_roster_groups(self):
        r = self.write("roster", case(family="copy"), case("two", "h", family="copy"))
        p = self.write("p", obs(), obs("two", group_id="h"))
        q = self.write(
            "q", obs(policy="q"), obs("two", "q", group_id="h", passed=False)
        )
        args = ["compare", r, p, q, "--measure", "both", "--cluster-by", "family"]
        stats = self.cli(*args)["checkpoints"][1]["slices"]["all"]
        self.assertEqual(stats["groups"], 1)
        self.assertIsNone(stats["vs_parent"]["outcomes"]["passed"]["delta_ci95"])
        self.write("roster", case(family="copy"), case("two", family="sort"))
        self.cli(*args, error="splits a roster group")

    def test_dpo_variants_and_shifted_margin(self):
        r = self.write("roster", case())
        ref = self.write("ref", obs(policy="reference", chosen_sum=-6, rejected_sum=-4))
        p = self.write("parent", obs())
        for objective, expected in [("dpo", 2.0), ("dpo-mean", 0.0)]:
            result = self.cli(
                "compare",
                r,
                p,
                "--measure",
                "rank",
                "--objective",
                objective,
                "--beta",
                "2",
                "--reference",
                ref,
            )
            means = result["checkpoints"][0]["slices"]["all"]["means"]
            self.assertEqual(means["win"], 1)
            self.assertEqual(means["logit"], expected)
            self.assertEqual(means["clears_margin"], int(expected > 0))
        self.cli(
            "compare",
            r,
            p,
            "--measure",
            "rank",
            "--objective",
            "dpo",
            "--beta",
            "2",
            error="reference",
        )

    def test_transfer_shuffled_deltas_and_rejection_suppression(self):
        r = self.write("roster", case(), case("two"), case("three", "h"))
        p = self.write(
            "parent",
            obs(chosen_sum=-6),
            obs("two"),
            obs("three", group_id="h", passed=False),
        )
        c = self.write(
            "candidate",
            obs("three", "new", group_id="h"),
            obs("two", "new", chosen_sum=-8),
            obs(policy="new", chosen_sum=-7, rejected_sum=-5, valid_stop=False),
        )
        args = ["compare", r, p, c, "--measure", "both", "--resamples", "500"]
        result = self.cli(*args)
        self.assertEqual(
            result["checkpoints"][0]["slices"]["all"]["ranking"]["ties"], 1
        )
        stats = result["checkpoints"][1]["slices"]["all"]
        self.assertEqual(stats["groups"], 2)
        changes = stats["vs_parent"]
        self.assertEqual(changes["outcomes"]["win"]["gains"], 1)
        self.assertEqual(changes["outcomes"]["pass_and_stop"]["losses"], 1)
        self.assertEqual(changes["mean_gap_increases"]["chosen_unchanged_or_worse"], 1)
        self.assertIn(
            {"win_change": 1, "pass_and_stop_change": -1, "cases": 1},
            changes["joint_changes"],
        )
        ci = changes["outcomes"]["pass_and_stop"]["delta_ci95"]
        self.assertEqual((ci["low"], ci["high"]), (-0.5, 1))
        self.assertEqual(result, self.cli(*args))
        gate = self.cli(*args, "--required-gain", "1")["raw_win_requirement"]
        self.assertTrue(gate["possible"])
        self.assertEqual(gate["candidates"][0]["net_wins"], 0)
        self.assertFalse(gate["candidates"][0]["meets_count"])

    def test_do_not_compare_incompatible_or_incomplete_exports(self):
        r = self.write("roster", case(), case("two"))
        parent = self.write("p", obs(), obs("two"))
        first, second = obs(policy="other"), obs("two", "other")
        for rows, error in [
            ([first, first], "duplicate id"),
            ([first], "missing"),
            ([first, second | {"group_id": "different"}], "group_id mismatch"),
            ([first, second | {"chosen_tokens": 2}], "chosen_tokens"),
            ([first, second | {"valid_stop": "false"}], "valid_stop"),
            ([first, second | {"chosen_sum": 1.0}], "nonpositive"),
            ([first, second | {"stop_at_end": 1.5}], "stop_at_end"),
            ([first, second | {"entropy": 0}], "coverage"),
            ([first, second | {"protocol": "broader"}], "protocol"),
            ([first, second | {"id": "three"}], "unexpected"),
            ([first, second | {"panel": "old"}], "panel"),
            ([first, obs("two")], "checkpoint"),
            ([obs(), obs("two")], "repeated checkpoint"),
        ]:
            c = self.write("c", *rows)
            self.cli("compare", r, parent, c, "--measure", "both", error=error)
        truncated = self.write("only", obs())
        self.cli(
            "compare",
            r,
            truncated,
            self.write("child", first),
            "--measure",
            "rank",
            error="missing",
        )

        self.assertIn(
            "parent: roster mismatch: 1 missing (roster lines [2])", self.error_text
        )
        self.assertIn(
            "candidate_1: roster mismatch: 1 missing (roster lines [2])",
            self.error_text,
        )

    def test_generated_answer_can_be_neither_branch(self):
        r = self.write(
            "r",
            case(
                chosen="First. Second.",
                rejected="First. Second. Second.",
                case_hash="x",
            ),
        )
        p = self.write("p", obs(generated="First.", passed=False, case_hash="x"))
        result = self.cli("compare", r, p, "--measure", "both")
        means = result["checkpoints"][0]["slices"]["all"]["means"]
        self.assertEqual(means["rank_only"], 1)
        self.assertEqual(means["matches_neither"], 1)
        self.assertEqual(means["partial_chosen"], 1)
        self.assertNotIn("First.", (self.out / "cases.jsonl").read_text())
        stale = self.write("old", obs(case_hash="y"))
        self.cli("compare", r, stale, "--measure", "rank", error="case_hash mismatch")

    def test_generation_alone(self):
        r = self.write("roster", {"id": "x", "panel": "dev", "group_id": "g"})
        p = self.write(
            "p",
            dict(
                id="x",
                checkpoint="p",
                panel="dev",
                protocol="decoder",
                passed=False,
                valid_stop=False,
                output_tokens=0,
            ),
        )
        result = self.cli(
            "compare", r, p, "--measure", "generation", "--observed-roster"
        )
        self.assertEqual(result["roster_basis"], "observed only")
        means = result["checkpoints"][0]["slices"]["all"]["means"]
        self.assertEqual(means["pass_and_stop"], 0)
        self.assertNotIn("win", means)

    def test_simpo_update_bound_and_margin(self):
        # Mean logit is zero. Averaging the losses at logits +1 and -1 exceeds loss at 0.
        row = dict(
            step=1,
            stepped=True,
            pair_count=2,
            chosen_nll=0.5,
            rejected_nll=0.75,
            margin=0,
            loss=math.log1p(math.exp(-1)) + 0.5 + 0.05,
        )
        opts = [
            "--objective",
            "simpo",
            "--beta",
            "2",
            "--gamma",
            "0.5",
            "--anchor",
            "0.1",
        ]
        result = self.cli("updates", self.write("log", row), *opts)["metrics"]
        self.assertEqual(result["absolute_margin_error"]["max"], 0)
        self.assertAlmostEqual(
            result["loss_minus_lower_bound"]["min"], row["loss"] - 0.05 - math.log(2)
        )
        invalid = self.cli(
            "updates", self.write("log", row | dict(margin=0.25, loss=0.05)), *opts
        )["metrics"]
        self.assertEqual(invalid["absolute_margin_error"]["max"], 0.25)
        self.assertLess(invalid["loss_minus_lower_bound"]["min"], 0)
        self.cli("updates", self.write("log", row), *opts[:2], error="beta")

    def test_scheduled_tokens_by_step_not_just_total(self):
        log = self.write(
            "log",
            dict(step=1, stepped=True, pair_count=2, scored_tokens=10),
            dict(step=2, stepped=False, skipped_reason="overflow"),
            dict(step=3, stepped=True, pair_count=1, scored_tokens=2),
        )
        a = dict(id="a", source="math", chosen_tokens=1, rejected_tokens=1)
        b = dict(id="b", source="code", chosen_tokens=2, rejected_tokens=6)

        def check(*rows, error=None):
            return self.cli(
                "updates", log, "--schedule", self.write("order", *rows), error=error
            )

        r = check(a, b, a | dict(step=3))["schedule"]
        self.assertEqual(
            r,
            dict(
                steps_checked=2,
                distinct_ids=2,
                repeated_exposures=1,
                exposures_by_source=dict(math=2, code=1),
            ),
        )
        check(a, a, b, error="schedule lines 1-2")
        check(a, b, error="runs out")
        check(a, b, a, b, error="unused rows")
        check(a, b, a | dict(step=2), error="schedule step mismatch")

    def test_updates_weight_and_skips(self):
        step = dict(step=1, stepped=True, loss=2, pair_count=3, scored_tokens=22)
        skip = dict(
            step=2, stepped=False, skipped_reason="overflow", loss=1, pair_count=100
        )
        last = dict(step=3, stepped=True, loss=6, pair_count=1, scored_tokens=8)
        path = self.write("updates", step, skip, last)
        result = self.cli(
            "updates", path, "--expected-pairs", "4", "--expected-steps", "3"
        )
        self.assertEqual(result["metrics"]["loss"]["mean"], 3)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["committed"]["scored_tokens"], 30)
        self.cli("updates", path, "--expected-steps", "4", error="count differs")
        self.cli("updates", self.write("missing", step, last), error="missing 2")
        self.cli(
            "updates", self.write("lie", step | {"stepped": "true"}), error="stepped"
        )


if __name__ == "__main__":
    unittest.main()
