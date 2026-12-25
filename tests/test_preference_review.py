"""Exercise the same entry point an agent runs from an unfamiliar project."""

import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills/preference-review/scripts/review_preferences.py"
)


def messages(answer, prompt="UNIQUE_SECRET_72183 question"):
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]


def pair(key="a"):
    return dict(
        pair_id=key,
        chosen=messages("UNIQUE_SECRET_72183 answer"),
        rejected=messages("No."),
        source="review",
    )


def result(key, policy, **extra):
    return (
        dict(
            case_id=key,
            panel_id="d",
            protocol_id="frozen",
            checkpoint_id=policy,
            chosen_logp_sum=-1,
            rejected_logp_sum=-3,
            chosen_token_count=1,
            rejected_token_count=2,
            passed=True,
            valid_stop=True,
            num_generated_tokens=4,
            generated_text="UNIQUE_SECRET_72183 text",
        )
        | extra
    )


class AutomaticReviewTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.home = Path(workspace.name)
        self.project = self.home / "unfamiliar project"
        self.project.mkdir()

    def write(self, name, *rows):
        path = self.project / name
        path.parent.mkdir(exist_ok=True, parents=True)
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as stream:
            for r in rows:
                print(r if isinstance(r, str) else json.dumps(r), file=stream)
        return path

    def run_skill(self, *args, error=None):
        cmd = [sys.executable, "-B", "-S", SCRIPT, *args]
        env = os.environ.copy()
        env.update(
            TMPDIR=str(self.home),
            XDG_STATE_HOME=str(self.home / "state"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        before = {
            f.relative_to(self.project): f.read_bytes()
            for f in self.project.rglob("*")
            if f.is_file()
        }
        proc = subprocess.run(
            cmd, cwd=self.project, env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(
            before,
            {
                f.relative_to(self.project): f.read_bytes()
                for f in self.project.rglob("*")
                if f.is_file()
            },
        )
        self.assertNotIn("Traceback", proc.stderr)
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("UNIQUE_SECRET_72183", proc.stdout)
        self.out = Path(proc.stdout.splitlines()[-1]).parent
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        for file in self.out.rglob("*"):
            if file.is_file():
                self.assertNotIn("UNIQUE_SECRET_72183", file.read_text())
        self.report = json.loads((self.out / "review.json").read_text())
        return self.report["stages"]

    def data(self, stage):
        return json.loads((self.out / stage / "report.json").read_text())["analysis"]

    def test_no_options_handles_chat_shards_logs_and_matched_generations(self):
        for i in range(2):
            self.write(f"data/train-{i:05d}-of-00002.jsonl.gz", pair(str(i)))
        self.write("data/validation.json", {"data": [pair("held")]})
        self.write(
            "runs/updates.csv", "step,stepped,num_pairs,scored_tokens", "1,true,2,6"
        )
        self.write(
            "runs/schedule.jsonl",
            *[
                dict(pair_id=str(i), chosen_token_count=1, rejected_token_count=2)
                for i in range(2)
            ],
        )
        self.write(
            "runs/roster.jsonl",
            *[
                dict(
                    case_id=k,
                    panel_id="d",
                    group_id=k,
                    chosen_token_count=1,
                    rejected_token_count=2,
                    chosen="UNIQUE_SECRET_72183 text",
                    rejected="ignored",
                )
                for k in (1, 2)
            ],
        )
        self.write(
            "runs/parent.jsonl",
            result(1, "before", chosen_logp_sum=-4),
            result(2, "before"),
        )
        self.write(
            "runs/final.ndjson", result(2, "after"), result(1, "after", passed=False)
        )
        self.assertTrue(all(v["completed"] for v in self.run_skill().values()))
        self.assertEqual(self.data("pairs")["overlap"]["prompt"]["distinct_shared"], 1)
        self.assertEqual(self.data("updates")["schedule"]["distinct_ids"], 2)
        change = self.data("compare")["checkpoints"][1]["slices"]["all"]["vs_parent"]
        self.assertEqual(change["outcomes"]["win"]["gains"], 1)
        self.assertEqual(change["outcomes"]["pass_and_stop"]["losses"], 1)
        first = self.out
        self.run_skill("--plan", first / "plan.json")
        for role in ("pairs", "updates", "compare"):
            self.assertEqual(
                (first / role / "report.json").read_bytes(),
                (self.out / role / "report.json").read_bytes(),
            )

    def test_private_history_is_discoverable_but_never_silently_reused(self):
        self.write("train.jsonl", pair())
        self.run_skill()
        first = self.out
        self.assertEqual(self.report["storage"], "history")
        self.assertIsNone(self.report["previous_review"])
        self.assertEqual(self.out.parent.stat().st_mode & 0o077, 0)
        self.write("another/train.jsonl", pair("more"))
        state = self.run_skill()
        self.assertFalse(state["pairs"]["completed"])
        self.assertIn("train", self.report["ambiguous"])
        self.assertEqual(self.out.parent, first.parent)
        self.assertEqual(self.report["previous_review"], first.name)
        self.assertNotEqual(self.out, first)
        self.assertTrue((first / "pairs/report.json").is_file())
        self.project = self.home / "unrelated"
        self.project.mkdir()
        self.run_skill()
        self.assertIsNone(self.report["previous_review"])
        self.assertNotEqual(first.parent, self.out.parent)

    def test_unavailable_history_uses_a_private_temporary_directory(self):
        (self.home / "state").write_text("blocked")
        self.run_skill()
        self.assertEqual(self.report["storage"], "temporary")
        self.assertIn("temporary", (self.out / "summary.md").read_text())

    def test_csv_ab_direction_and_opaque_local_ids(self):
        self.write(
            "pairs.csv",
            "prompt,response_a,response_b,winner",
            "a,short,longer,A",
            "b,x,longer,B",
        )
        r = self.run_skill("--scope", "pairs")
        self.assertEqual(list(r), ["pairs"])
        self.assertIn("2 content-based", " ".join(r["pairs"]["checks"]))
        self.assertEqual(
            self.data("pairs")["train"]["slices"]["all"]["features"]["shorter_chars"][
                "wins"
            ],
            1,
        )
        self.write(
            "pairs.csv", "prompt,response_a,response_b,winner", "a,short,longer,0"
        )
        r = self.run_skill("--scope", "pairs")
        self.assertFalse(r["pairs"]["completed"])
        self.assertIn("winner", " ".join(r["pairs"]["gaps"]))

    def test_flat_and_full_chat_exports_match_without_losing_system_context(self):
        row = pair() | dict(
            prompt="UNIQUE_SECRET_72183 question",
            messages=messages("UNIQUE_SECRET_72183 answer"),
            score_chosen=3,
            score_rejected=0,
        )
        row.pop("source")
        system = {"role": "system", "content": "UNIQUE_SECRET_72183 guidance"}
        other = dict(
            id="b",
            prompt="UNIQUE_SECRET_72183 question",
            chosen=[system, *messages("hello")],
            rejected=[system, *messages("other")],
        )
        self.write("train.jsonl", row, other)
        self.write(
            "validation.jsonl",
            dict(
                prompt="UNIQUE_SECRET_72183 question",
                chosen="UNIQUE_SECRET_72183 answer",
                rejected="No.",
            ),
        )
        self.run_skill("--scope", "pairs")
        d = self.data("pairs")
        self.assertEqual(d["overlap"]["pair"]["distinct_shared"], 1)
        self.assertEqual(d["train"]["slices"]["all"]["distinct_prompts"], 2)
        self.assertEqual(
            next(iter(d["train"]["slices"]["all"]["rating_gaps_by_source"].values()))[
                "mean"
            ],
            3,
        )

    def test_legacy_dialogues_and_shortcut_warning(self):
        turns = [
            "\n\nHuman: Convert 2 to binary.\n\nAssistant:",
            "\n\nHuman: Convert 3 to binary.\n\nAssistant:",
        ]
        self.write(
            "train.json",
            [
                dict(chosen=prompt + good, rejected=prompt + "0")
                for prompt, good in zip(turns, ["10", "11"], strict=True)
            ],
        )
        s = self.run_skill("--scope", "pairs")["pairs"]
        self.assertEqual(
            s["answer_diversity"]["train"]["rejected"],
            dict(distinct=1, most_frequent=2),
        )
        self.assertIn(
            "longer answer by character count predicts all 2", str(s["checks"])
        )
        self.write(
            "train.json", [dict(chosen=turns[0] + "10", rejected=turns[1] + "0")]
        )
        self.assertFalse(self.run_skill("--scope", "pairs")["pairs"]["completed"])

    def test_forbids_ambiguous_candidates_and_preserves_numbered_step_order(self):
        self.write(
            "roster.jsonl",
            dict(
                case_id=1,
                panel_id="d",
                group_id=1,
                chosen_token_count=1,
                rejected_token_count=2,
            ),
        )
        self.write("parent.jsonl", result(1, "base"))
        self.write("step_10.jsonl", result(1, "ten"))
        self.write("step_2.jsonl", result(1, "two"))
        self.run_skill("--scope", "compare")
        self.assertEqual(
            [s["checkpoint"] for s in self.data("compare")["checkpoints"]],
            ["base", "two", "ten"],
        )
        self.write("another/final.jsonl", result(1, "alternative"))
        s = self.run_skill("--scope", "compare")["compare"]
        self.assertFalse(s["completed"])
        self.assertIn("competing candidates", str(s["gaps"]))

    def test_do_not_invent_coverage_and_keep_independent_modes(self):
        self.write(
            "roster.jsonl",
            dict(
                case_id=1,
                panel_id="d",
                group_id=1,
                chosen_token_count=1,
                rejected_token_count=2,
            ),
        )
        self.write("parent.jsonl", result(1, "before"))
        child = result(1, "after")
        del child["valid_stop"]
        self.write("final.jsonl", child)
        s = self.run_skill("--scope", "compare")["compare"]
        self.assertTrue(s["completed"])
        self.assertIn("Ranking only", str(s["gaps"]))
        self.assertNotIn(
            "passed", self.data("compare")["checkpoints"][0]["slices"]["all"]["means"]
        )
        plan = self.write(
            "plan.json",
            {
                "roster": "roster.jsonl",
                "parent": "parent.jsonl",
                "candidates": [
                    {"path": "final.jsonl", "constants": {"valid_stop": True}}
                ],
            },
        )
        self.assertIn(
            "verified string identities",
            str(self.run_skill("--plan", plan)["compare"]["gaps"]),
        )

    def test_blank_pairs_cannot_disappear_into_a_complete_report(self):
        self.write(
            "train.jsonl",
            pair("1"),
            pair("2") | dict(chosen=messages(" ")),
            pair("3") | dict(rejected=messages("")),
            pair("4"),
        )
        state = self.run_skill("--scope", "pairs")["pairs"]
        self.assertFalse(state["completed"])
        self.assertEqual(state["report"], "pairs-subset/report.json")
        self.assertEqual(
            self.data("pairs-subset")["train"]["slices"]["all"]["pairs"], 2
        )
        self.assertEqual(
            state["inputs"]["train"][0]["blank_rows"],
            [{"row": 2, "fields": ["chosen"]}, {"row": 3, "fields": ["rejected"]}],
        )
        self.assertIn("2 of 4", str(state["checks"]))
        self.assertFalse((self.out / "pairs/report.json").exists())
        self.write("train.jsonl", pair("2") | dict(chosen=messages(" ")))
        state = self.run_skill("--scope", "pairs")["pairs"]
        self.assertNotIn("report", state)
        self.assertIn("all pairs have blank", str(state["gaps"]))

    def test_aggregate_trainer_state_does_not_create_updates(self):
        self.write(
            "model/trainer_state.json",
            {"log_history": [{"loss": 1.3, "step": 8}, {"loss": 0.8, "step": 16}]},
        )
        self.write("train.jsonl", pair())
        r = self.run_skill()
        self.assertTrue(r["pairs"]["completed"])
        self.assertFalse(r["updates"]["completed"])
        self.assertFalse((self.out / "updates/report.json").exists())
        trend = r["updates"]["inputs"]["updates"][0]["reported_intervals"]["loss"]
        self.assertEqual(trend, dict(first=1.3, last=0.8, records=2))

    def test_default_review_surfaces_label_disagreement_and_checks_whole_families(self):
        self.write(
            "comparisons.json",
            {
                "comparisons": [
                    dict(
                        prompt="go",
                        chosen="good",
                        rejected="x",
                        votes={"rejected": 2, "chosen": 1},
                        score_chosen=0,
                        score_rejected=1,
                    )
                ]
            },
        )
        self.write(
            "roster.jsonl",
            *[
                dict(case_id=i, panel_id="d", group_id=i, family=f"f{i // 2}")
                for i in range(6)
            ],
        )
        self.write("before.jsonl", *[result(i, "a", passed=False) for i in range(6)])
        self.write("after.jsonl", *[result(i, "b", passed=i < 2) for i in range(6)])
        r = self.run_skill()
        self.assertIn("rejected answer led on 1", str(r["pairs"]["checks"]))
        self.assertIn(
            "Ratings favored the rejected answer on 1", str(r["pairs"]["checks"])
        )
        cmp = r["compare"]
        self.assertTrue(cmp["completed"])
        self.assertIn("Generation only", str(cmp["gaps"]))
        self.assertEqual(cmp["family_report"], "compare-family/report.json")
        checks = " ".join(cmp["checks"])
        self.assertIn("resampling 6 groups", checks)
        self.assertIn("resampling 3 families", checks)
        self.assertIn("includes no change", checks)
        self.assertEqual(
            self.data("compare-family")["checkpoints"][1]["slices"]["all"]["groups"], 3
        )
        self.write(
            "roster.jsonl",
            *[
                dict(case_id=i, panel_id="d", group_id=i % 2, family=f"f{i // 2}")
                for i in range(6)
            ],
        )
        cmp = self.run_skill("--scope", "compare")["compare"]
        self.assertTrue(cmp["completed"])
        self.assertNotIn("family_report", cmp)
        self.assertIn("splits a roster group", str(cmp["gaps"]))

    def test_binding_custom_columns_and_parameters(self):
        self.write(
            "exports/side1.json",
            [
                {
                    "screen": "a",
                    "win": "UNIQUE_SECRET_72183 better",
                    "lose": "UNIQUE_SECRET_72183 worse",
                }
            ],
        )
        self.write(
            "exports/state.tsv",
            "i\tok\tbatch\tleft\tright\tm\tl",
            "1\tTrue\t2\t0.5\t0.75\t0\t0.8",
        )
        plan = self.write(
            "config.json",
            {
                "train": {
                    "path": "exports/side1.json",
                    "columns": {
                        "prompt": "screen",
                        "chosen": "win",
                        "rejected": "lose",
                    },
                },
                "updates": {
                    "path": "exports/state.tsv",
                    "columns": {
                        "step": "i",
                        "stepped": "ok",
                        "pair_count": "batch",
                        "chosen_nll": "left",
                        "rejected_nll": "right",
                        "loss": "l",
                        "margin": "m",
                    },
                },
                "options": {
                    "updates": {
                        "objective": "simpo",
                        "beta": 2,
                        "gamma": 0.5,
                        "anchor": 0.1,
                    }
                },
            },
        )
        r = self.run_skill("--plan", plan)
        self.assertTrue(r["pairs"]["completed"])
        self.assertTrue(r["updates"]["completed"])
        self.assertFalse(r["compare"]["completed"])
        self.assertEqual(
            self.data("updates")["metrics"]["absolute_margin_error"]["max"], 0
        )

    def test_missing_and_ambiguous_inputs_are_not_guessed(self):
        self.write("a/train.jsonl", pair())
        self.write("b/train.jsonl", pair("other"))
        self.write("locked/dev.json", pair("protected"))
        self.write("tests/dev.jsonl", pair("test"))
        self.write("unsafe/secrets/train.jsonl", pair("hidden"))
        self.write("unsafe/credentials.json", pair("hidden"))
        (self.project / "linked").symlink_to(
            self.project / "locked", target_is_directory=True
        )
        (self.project / "dev.jsonl").symlink_to(self.project / "locked/dev.json")
        r = self.run_skill("--scope", "pairs")
        self.assertFalse(r["pairs"]["completed"])
        self.assertEqual(
            set(self.report["ambiguous"]["train"]), {"a/train.jsonl", "b/train.jsonl"}
        )
        self.assertEqual(json.loads((self.out / "plan.json").read_text()), {})
        bad = self.write("bad.json", {"train": "dev.jsonl"})
        self.assertIn(
            "symbolic link", str(self.run_skill("--plan", bad)["pairs"]["gaps"])
        )
        self.write("bad.json", {"train": "../outside.jsonl"})
        self.assertIn(
            "project-relative", str(self.run_skill("--plan", bad)["pairs"]["gaps"])
        )

    def test_refuse_partial_shard_set_and_oversize(self):
        self.write("train-00000-of-00002.jsonl", pair("a"))
        r = self.run_skill()
        self.assertIn("shards", str(r["pairs"]["gaps"]))
        self.write("train-00001-of-00002.jsonl", pair("b"))
        self.assertIn(
            "too many rows", str(self.run_skill("--max-rows", "1")["pairs"]["gaps"])
        )

    def test_plan_cannot_enable_raw_exports_or_pass_unvalidated_options(self):
        self.write("train.jsonl", pair())
        plan = self.write(
            "opts.json",
            {"train": "train.jsonl", "options": {"pairs": {"review_form": "true"}}},
        )
        self.run_skill("--plan", plan, error="unknown pairs option")
        self.write("opts.json", {"options": {"compare": ["--out"]}})
        self.run_skill("--plan", plan, error="unknown compare option")

    def test_preserve_chat_prefix_and_avoid_dropped_context(self):
        for record, problem in [
            (pair() | dict(rejected=messages("x", "unrelated")), "same prefix"),
            (pair() | dict(context="another system prompt"), "context"),
            (pair() | dict(prompt="stale"), "disagree"),
            (
                pair()
                | dict(chosen=[dict(role="assistant", content="x", tool_calls=[])]),
                "tools",
            ),
            (dict(preferred="a", dispreferred="b"), "complete prompt"),
            ('{"prompt":"x","prompt":"twice"}', "duplicate JSON"),
        ]:
            self.write("train.jsonl", record)
            self.assertIn(
                problem, str(self.run_skill("--scope", "pairs")["pairs"]["gaps"])
            )

    def test_no_fabricated_likelihoods_or_missing_case_intersection(self):
        self.write(
            "roster.jsonl",
            *[
                dict(
                    case_id=i,
                    panel_id="d",
                    group_id=i,
                    chosen_tokens=1,
                    rejected_tokens=1,
                )
                for i in (1, 2)
            ],
        )
        self.write(
            "parent.jsonl",
            dict(case_id=1, panel="d", chosen_logps=-2, rejected_logps=-4),
        )
        r = self.run_skill("--scope", "compare")
        self.assertIn("sums", str(r["compare"]["gaps"]))
        self.write("parent.jsonl", result(1, "a"))
        self.write("candidate.jsonl", result(1, "b"))
        r = self.run_skill("--scope", "compare")
        self.assertIn("roster lines [2]", str(r["compare"]["gaps"]))
        self.assertFalse(r["compare"]["completed"])


if __name__ == "__main__":
    unittest.main()
