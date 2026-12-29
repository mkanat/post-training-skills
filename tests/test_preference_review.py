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

    def test_prior_exposure_counts_pairs_once_and_scans_each_user_turn(self):
        repeated = "UNIQUE_SECRET_72183 earlier"
        multi = messages("context", repeated) + messages("answer", "later")
        self.write(
            "train.jsonl",
            dict(
                chosen=multi,
                rejected=multi[:-1] + [dict(role="assistant", content="other")],
            ),
            pair("only-assistant"),
        )
        self.write("dev.jsonl", dict(prompt="Café  BAR", chosen="one", rejected="two"))
        self.write(
            "sft-train-0-of-2.jsonl.gz",
            dict(
                messages=messages("UNIQUE_SECRET_72183 question", "first")
                + messages("ok", repeated)
            ),
        )
        self.write(
            "sft-train-1-of-2.jsonl.gz",
            dict(user_turns=["later", repeated, "CAFE\u0301 bar"]),
        )
        state = self.run_skill("--scope", "pairs")["pairs"]
        self.assertTrue(state["completed"])
        data = self.data("pairs")["prior_overlap"]
        self.assertEqual((data["rows"], data["user_turns"]), (2, 5))
        self.assertEqual(data["train"], dict(pairs=2, exact_rows=1, folded_rows=1))
        self.assertEqual(data["heldout"], dict(pairs=1, exact_rows=0, folded_rows=1))
        self.assertEqual(
            [
                json.loads(s)
                for s in (self.out / "pairs/prior_overlap.jsonl")
                .read_text()
                .splitlines()
            ],
            [
                dict(split="train", line=1, prior_line=1, exact=True),
                dict(split="heldout", line=1, prior_line=2, exact=False),
            ],
        )
        summary = (self.out / "summary.md").read_text()
        self.assertIn("1/2 training pairs share an exact turn", summary)
        self.assertIn("Check development independence", summary)

    def test_optional_prior_rejects_incomplete_prompts_without_losing_pairs(self):
        self.write("train.jsonl", pair())
        self.write("parent_prompts.csv", "instruction", "UNIQUE_SECRET_72183 question")
        self.run_skill("--scope", "pairs")
        self.assertEqual(self.data("pairs")["prior_overlap"]["train"]["exact_rows"], 1)
        for header, body, error in [
            ("question,input", "x,y", "full prompt renderer"),
            ("question,prompt", "x,y", "conflicting aliases"),
            ("messages", "[]", "unsupported prior"),
            ("prompt", "  ", "nonempty prior"),
        ]:
            self.write("parent_prompts.csv", header, body)
            state = self.run_skill("--scope", "pairs")["pairs"]
            self.assertTrue(state["completed"])
            self.assertIn(error, str(state["gaps"]))
            self.assertNotIn("prior_overlap", self.data("pairs"))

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

    def test_parent_alone_warns_about_unrepresented_early_endings_by_family(self):
        rows = [
            dict(
                case_id=i,
                panel_id="d",
                group_id=i,
                family="copy" if i < 3 else "other",
                chosen_tokens=2,
                rejected_tokens=3,
                chosen="A\\nB",
                rejected="A\\nB\\nB",
            )
            for i in range(6)
        ]
        self.write("roster.jsonl", *rows)
        self.write(
            "before.jsonl",
            *[
                result(
                    i,
                    "a",
                    chosen_token_count=2,
                    rejected_token_count=3,
                    generated_text="A" if i < 3 else "different but correct",
                    passed=i >= 3,
                )
                for i in range(6)
            ],
        )
        r = self.run_skill("--scope", "compare")["compare"]
        self.assertTrue(r["completed"])
        message = " ".join(r["checks"])
        self.assertIn("3 of 6 ranking wins", message)
        self.assertIn("copy", message)
        self.assertIn("3/3 ranking wins", message)
        self.assertIn("0/3 successful generations", message)
        self.assertIn("early endings", message)
        cp = self.data("compare")["checkpoints"][0]
        self.assertEqual(cp["slices"]["all"]["review_flags"]["unrepresented_prefix"], 3)
        self.assertNotIn("review_flags", cp["slices"]["family/other"])
        detail = [
            json.loads(line)
            for line in (self.out / "compare/findings.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["roster_line"] for r in detail], [1, 2, 3])

    def test_layout_flags_exclude_valid_answers_and_unfinished_turns(self):
        probes = [
            ("TAG ok", "ok", "suffix"),
            ("a\nb", "a, b", "joined_lines"),
            ("* first\n* second", "first; second", "missing_bullets"),
            ("a\nb", "a\n\nb", "extra_blank_lines"),
            ("a\n***\nb", "a\n\n***", "truncated_with_gaps"),
            ("a\n***\nb", "a\nb", "omitted_interior_lines"),
            ("a\n***\nb", "a see more", "continued_first_line"),
            ("abc", "abc def", "extension"),
        ]
        self.write(
            "roster.jsonl",
            *[
                dict(id=i, group_id=i, panel="d", chosen=gold, rejected="different")
                for i, (gold, _, _) in enumerate(probes * 3)
            ],
        )
        self.write(
            "parent.jsonl",
            *[
                result(
                    i,
                    "a",
                    generated_text=out,
                    passed=len(probes) <= i < 2 * len(probes),
                    valid_stop=i < 2 * len(probes),
                )
                for i, (_, out, _) in enumerate(probes * 3)
            ],
        )
        r = self.run_skill("--scope", "compare")["compare"]
        self.assertTrue(r["completed"])
        flags = self.data("compare")["checkpoints"][0]["slices"]["all"]["review_flags"]
        for _, _, pattern in probes:
            self.assertEqual(flags["failed_" + pattern], 1)
            self.assertEqual(flags["unrepresented_" + pattern], 1)
        self.assertEqual(flags["failed_outside_pair"], len(probes))

    def test_training_coverage_is_measured_within_each_family(self):
        self.write(
            "roster.jsonl",
            *[
                dict(
                    case_id=i,
                    panel_id="d",
                    group_id=i,
                    family="copy",
                    chosen_tokens=2,
                    rejected_tokens=3,
                    chosen="Left\nRight",
                    rejected="Left\nRight\nRight",
                )
                for i in (1, 2)
            ],
        )
        self.write(
            "parent.jsonl",
            *[
                result(
                    i,
                    "a",
                    chosen_token_count=2,
                    rejected_token_count=3,
                    generated_text="Left",
                    passed=False,
                )
                for i in (1, 2)
            ],
        )
        train = [
            dict(
                id="p", family="copy", prompt="copy", chosen="A\nB", rejected="A\nB\nB"
            ),
            dict(id="q", family="other", prompt="write", chosen="C\nD", rejected="C"),
        ]
        self.write("train.jsonl", *train)
        cp = self.run_skill()["compare"]
        self.assertIn("0/1 supplied training rejections", " ".join(cp["checks"]))
        self.assertEqual(
            cp["coverage_summary"]["parent"],
            dict(by="family", examined=1, matched=0, missing=1),
        )
        self.assertEqual(
            [(e["slice"], e["training_rejections"]) for e in cp["coverage"]],
            [("all", 1), ("family/copy", 0)],
        )
        train.append(
            dict(id="r", family="copy", prompt="copy more", chosen="E\nF", rejected="E")
        )
        self.write("train.jsonl", *train)
        cp = self.run_skill()["compare"]
        self.assertNotIn("supplied training rejections", " ".join(cp["checks"]))
        self.assertEqual(cp["coverage"][-1]["training_rejections"], 1)
        self.assertEqual(
            cp["coverage_summary"]["parent"],
            dict(by="family", examined=1, matched=1, missing=0),
        )
        self.assertIn(
            "1/1 observed failure patterns within shared family labels",
            " ".join(cp["checks"]),
        )
        self.write("train.jsonl", train[1])
        cp = self.run_skill()["compare"]
        self.assertEqual(
            cp["coverage_summary"]["parent"],
            dict(by="overall", examined=1, matched=1, missing=0),
        )
        self.assertIn("without shared task labels", " ".join(cp["checks"]))

    def test_ranking_gain_can_hide_flat_or_worse_generation(self):
        self.write(
            "roster.jsonl",
            dict(id="q", group_id="q", panel="d", chosen_tokens=1, rejected_tokens=2),
        )
        self.write(
            "parent.jsonl",
            result("q", "old", chosen_logp_sum=-4, independent_passed=True),
        )
        self.write(
            "candidate.jsonl",
            result("q", "new", independent_passed=False, generated_text="Wrong answer"),
        )
        checks = " ".join(self.run_skill("--scope", "compare")["compare"]["checks"])
        self.assertIn("generation success was unchanged under the recorded", checks)
        self.assertIn("generation success declined under the independent", checks)

        self.write(
            "parent.jsonl",
            result("q", "old", chosen_logp_sum=-4, passed=False, independent_passed=False),
        )
        self.write("candidate.jsonl", result("q", "new", independent_passed=True))
        checks = " ".join(self.run_skill("--scope", "compare")["compare"]["checks"])
        self.assertNotIn("A ranking gain alone", checks)

    def test_candidate_only_gap_survives_parent_coverage_and_closes_on_repair(self):
        self.write(
            "roster.jsonl",
            dict(
                id="q",
                group_id="q",
                panel="d",
                family="notice",
                chosen_tokens=1,
                rejected_tokens=2,
                chosen="A\nB",
                rejected="A\nB\nB",
            ),
        )
        self.write(
            "parent.jsonl", result("q", "initial", generated_text="A", passed=False)
        )
        self.write(
            "candidate.jsonl",
            result("q", "final", generated_text="A unrelated prose", passed=False),
        )
        train = dict(
            id="p",
            family="notice",
            prompt="write",
            chosen="First\nSecond",
            rejected="First",
        )
        self.write("train.jsonl", train)
        stages = self.run_skill()
        before = stages["compare"]
        summaries = before["coverage_summary"]
        self.assertEqual(summaries["parent"]["missing"], 0)
        self.assertEqual(summaries["candidate_1"]["missing"], 1)
        self.assertIn("Candidate 1 in notice", " ".join(before["checks"]))
        self.assertIn("adding text to the first line", " ".join(before["checks"]))
        self.write(
            "train.jsonl",
            train,
            dict(
                id="p2",
                family="notice",
                prompt="new",
                chosen="Left\nRight",
                rejected="Left extra",
            ),
        )
        after = self.run_skill()["compare"]
        self.assertEqual(after["inputs"], before["inputs"])
        self.assertEqual(after["coverage_summary"]["candidate_1"]["missing"], 0)
        self.assertEqual(after["coverage_summary"]["parent"], summaries["parent"])

    def test_proposal_preserves_history_and_reuses_all_checkpoint_answers(self):
        self.write(
            "roster.jsonl",
            {
                "id": "q",
                "group_id": "q",
                "panel": "d",
                "family": "notice",
                "chosen": "A\nB",
                "rejected": "A\nB\nB",
            },
        )
        self.write(
            "parent.jsonl", result("q", "initial", generated_text="A", passed=False)
        )
        self.write(
            "candidate.jsonl",
            result("q", "final", generated_text="A unrelated prose", passed=False),
        )
        train = {
            "id": "p",
            "family": "notice",
            "prompt": "write",
            "chosen": "First\nSecond",
            "rejected": "First",
        }
        self.write("train.jsonl", train)
        self.write("dev.jsonl", train | {"id": "held", "prompt": "new"})
        self.write("sft.jsonl", {"prompt": "write"})
        self.write("updates.jsonl", {"step": 1, "stepped": True, "pair_count": 1})
        plan = self.write(
            "plan.json",
            {
                "train": "train.jsonl",
                "heldout": "dev.jsonl",
                "prior": "sft.jsonl",
                "roster": "roster.jsonl",
                "parent": "parent.jsonl",
                "candidates": ["candidate.jsonl"],
                "updates": "updates.jsonl",
                "options": {"pairs": {"expected_pairs": 1}},
            },
        )
        self.write(
            "proposed.jsonl",
            train,
            train
            | {
                "id": "p2",
                "prompt": "new",
                "chosen": "Left\nRight",
                "rejected": "Left extra",
            },
        )
        proposal = self.write(
            "proposed-plan.json",
            {"train": "proposed.jsonl", "options": {"pairs": {"expected_pairs": 2}}},
        )
        baseline = self.run_skill("--plan", plan)
        after = self.run_skill("--plan", plan, "--proposal", proposal)
        for stage in ("compare", "pairs", "updates"):
            self.assertTrue(baseline[stage]["completed"], baseline[stage]["gaps"])
            self.assertEqual(after[stage], baseline[stage])
        check = after["proposal"]
        self.assertTrue(check["completed"], check["gaps"])
        self.assertEqual(set(check["inputs"]), {"train", "heldout"})
        self.assertEqual(
            check["inputs"]["heldout"], after["pairs"]["inputs"]["heldout"]
        )
        self.assertEqual(
            self.data("proposal/pairs")["overlap"]["prompt"]["distinct_shared"], 1
        )
        self.assertEqual(
            after["compare"]["coverage_summary"]["candidate_1"]["missing"], 1
        )
        self.assertEqual(check["coverage_summary"]["candidate_1"]["missing"], 0)
        self.assertEqual(check["coverage_summary"]["parent"]["missing"], 0)
        self.assertIn("proposed pairs", " ".join(check["checks"]))
        self.assertEqual(self.run_skill("--plan", self.out / "plan.json"), after)
        self.write("proposed.jsonl", train)
        partial = self.run_skill("--plan", plan, "--proposal", proposal)
        self.assertFalse(partial["proposal"]["completed"])
        self.assertNotIn("coverage_summary", partial["proposal"])
        self.assertEqual(partial["compare"], baseline["compare"])

    def test_independent_grades_can_reveal_a_gap_and_clear_a_false_alarm(self):
        roster = {
            "group_id": "case",
            "panel": "d",
            "family": "notice",
            "chosen_tokens": 1,
            "rejected_tokens": 2,
            "chosen": "A\nB",
            "rejected": "A\nB\nB",
        }
        self.write("roster.jsonl", roster | {"id": "p"}, roster | {"id": "q"})
        self.write(
            "parent.jsonl",
            result(
                "p", "model", generated_text="A", passed=True, independent_passed=False
            ),
            result(
                "q",
                "model",
                generated_text="A\nB\nB",
                passed=False,
                independent_passed=True,
            ),
        )
        row = {
            "id": "1",
            "family": "notice",
            "prompt": "request",
            "chosen": "First\nSecond",
            "rejected": "First\nSecond\nSecond",
        }
        self.write("train.jsonl", row)
        self.write("revised.jsonl", row | {"rejected": "First"})
        plan = self.write(
            "plan.json",
            {
                "train": "train.jsonl",
                "roster": "roster.jsonl",
                "parent": "parent.jsonl",
                "proposal": {"train": "revised.jsonl"},
            },
        )
        stages = self.run_skill("--plan", plan)
        history = stages["compare"]
        proposed = stages["proposal"]
        self.assertEqual(history["coverage_summary"]["parent"]["missing"], 0)
        self.assertEqual(
            history["regraded"]["coverage_summary"]["parent"]["missing"], 1
        )
        self.assertEqual(proposed["coverage_summary"]["parent"]["missing"], 1)
        self.assertEqual(
            proposed["regraded"]["coverage_summary"]["parent"]["missing"], 0
        )
        self.assertEqual(
            {r["pattern"] for r in history["regraded"]["coverage"]}, {"prefix"}
        )
        self.assertIn("Independent grades", (self.out / "summary.md").read_text())
        checks = [
            json.loads(line)
            for line in (self.out / "compare-regraded/findings.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertIn("unrepresented_prefix", checks[0]["flags"])
        self.assertIn("rejection_passed", checks[1]["flags"])
        self.write(
            "parent.jsonl",
            result(
                "p", "model", generated_text="A", passed=True, independent_passed=False
            ),
            result("q", "model", generated_text="A\nB\nB", passed=False),
        )
        partial = self.run_skill("--plan", plan)
        self.assertNotIn("regraded", partial["compare"])
        self.assertNotIn("regraded", partial["proposal"])

    def test_proposals_do_not_guess_training_history_or_override_results(self):
        plan = self.write("plan.json", {})
        change = self.write(
            "proposal.json", {"train": "new.jsonl", "parent": "different.jsonl"}
        )
        self.run_skill("--proposal", change, error="--plan")
        self.run_skill("--plan", plan, "--proposal", change, error="proposal")
        self.write(
            "proposal.json",
            {"train": "new.jsonl", "options": {"compare": {"seed": 42}}},
        )
        self.run_skill("--plan", plan, "--proposal", change, error="proposal")
        self.write("proposal.json", {"train": "new.jsonl"})
        self.run_skill(
            "--plan", plan, "--proposal", change, "--scope", "updates", error="scope"
        )
        self.write("new.jsonl", pair())
        checked = self.run_skill("--plan", plan, "--proposal", change)
        self.assertFalse(checked["pairs"]["completed"])
        self.assertTrue(checked["proposal"]["completed"])
        self.assertNotIn("coverage_summary", checked["proposal"])
        self.assertIn("generation", " ".join(checked["proposal"]["gaps"]))

    def test_no_matching_training_slice_surfaces_without_guessing_role_alignment(self):
        self.write("train.jsonl", pair() | dict(family="known"))
        self.write(
            "roster.jsonl",
            *[
                dict(id=i, group_id=i, panel="d", family=name)
                for i, name in enumerate(["known", "new", "success"])
            ],
        )
        self.write("parent.jsonl", *[result(i, "p", passed=i == 2) for i in range(3)])
        cmp = self.run_skill()["compare"]
        self.assertEqual(
            cmp["missing_training_slices"],
            [
                dict(role="parent", slice="family/new", failed_generations=1, cases=1),
            ],
        )
        self.assertIn("No supplied training pairs", " ".join(cmp["checks"]))
        self.write("train.jsonl", pair() | dict(family="different_scheme"))
        self.assertNotIn("missing_training_slices", self.run_skill()["compare"])

    def test_independent_content_grades_recompute_gain_loss_and_family_interval(self):
        self.write(
            "roster.jsonl",
            *[
                dict(id=i, group_id=i, panel="d", family=f"task-{i // 2}")
                for i in range(6)
            ],
        )
        self.write(
            "parent.jsonl",
            *[
                result(i, "p", independent_passed=i < 3, valid_stop=i != 1)
                for i in range(6)
            ],
        )
        self.write(
            "candidate.jsonl",
            *[
                result(i, "q", independent_passed=i >= 2, valid_stop=i != 5)
                for i in reversed(range(6))
            ],
        )
        cmp = self.run_skill("--scope", "compare")["compare"]
        for section in ("compare", "compare-family"):
            a, b = [c["slices"]["all"] for c in self.data(section)["checkpoints"]]
            key = "independent_pass_and_stop"
            self.assertAlmostEqual(a["means"][key], 2 / 6)
            self.assertAlmostEqual(b["means"][key], 3 / 6)
            delta = b["vs_parent"]["outcomes"][key]
            self.assertEqual((delta["gains"], delta["losses"]), (2, 1))
            self.assertIsNotNone(delta["delta_ci95"])
            self.assertEqual(b["review_flags"]["recorded_pass_only"], 2)
        self.assertIn("3/6 independent passes with valid stop", " ".join(cmp["checks"]))
        self.assertIn("independent passes with a valid stop", " ".join(cmp["checks"]))

    def test_stable_pass_content_change_and_independent_regrade_survive_reordering(
        self,
    ):
        self.write(
            "roster.jsonl",
            *[
                dict(
                    case_id=i,
                    panel_id="d",
                    group_id=i,
                    chosen_tokens=1,
                    rejected_tokens=2,
                )
                for i in (1, 2, 3)
            ],
        )
        self.write(
            "parent.jsonl",
            result(3, "a", valid_stop=False),
            result(2, "a"),
            result(1, "a"),
        )
        self.write(
            "final.jsonl",
            result(2, "b"),
            result(1, "b", generated_text="different", independent_passed=False),
            result(3, "b"),
        )
        r = self.run_skill("--scope", "compare")["compare"]
        detail = [
            json.loads(line)
            for line in (self.out / "compare/findings.jsonl").read_text().splitlines()
        ]
        flags = {
            d["roster_line"]: d["flags"] for d in detail if d["role"] == "candidate_1"
        }
        self.assertIn("changed_passing_answer", flags[1])
        self.assertIn("grader_disagreement", flags[1])
        self.assertNotIn(2, flags)
        self.assertIn("stop_only_gain", flags[3])
        message = " ".join(r["checks"])
        self.assertIn("independent check", message)
        self.assertIn("independent grades for 1/3", message)
        self.assertNotIn(
            "independent_pass_and_stop",
            self.data("compare")["checkpoints"][1]["slices"]["all"]["means"],
        )
        self.assertIn("changed while still passing", message)
        self.assertIn("stopping alone", message)
        self.write(
            "final.jsonl",
            result(1, "b", independent_passed=1),
            result(2, "b"),
            result(3, "b"),
        )
        self.assertIn(
            "independent_passed",
            str(self.run_skill("--scope", "compare")["compare"]["gaps"]),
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
