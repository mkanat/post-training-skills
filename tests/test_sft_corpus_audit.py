"""End-to-end tests of the standalone SFT audit, with no training stack installed."""

import gzip
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "skills/sft-review/scripts/audit_corpus.py"


def encode(row):
    return json.dumps(row, ensure_ascii=False).encode() + b"\n"


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def decision(item, verdict, category="wrong_answer"):
    return {
        **item,
        "verdict": verdict,
        "category": None if verdict == "pass" else category,
        "evidence": "fixture comparison",
    }


class AuditTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)  # pyright: ignore[reportUninitializedInstanceVariable]
        self.out = self.root / "run"  # pyright: ignore[reportUninitializedInstanceVariable]

    def cli(self, *args, code=0, script=CLI):
        result = subprocess.run(
            [sys.executable, "-B", "-S", script, *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def write(self, path, rows):
        data = b"".join(encode(row) for row in rows)
        (self.root / path).write_bytes(gzip.compress(data) if path.endswith(".gz") else data)

    def review(self, *args, code=0):
        return self.cli(*args, code=code, script=CLI.with_name("review_cases.py"))

    def scan(self, *args, code=0, out="run"):
        self.cli("scan", "train", *args, "--out", out, code=code)
        return json.loads((self.root / out / "report.json").read_bytes())

    def findings(self):
        return {r["ref"]: r["issues"] for r in read(self.out / "findings.jsonl")}

    def summarize(self, rows, code=0):
        self.write("reviews", rows)
        result = self.cli("summarize", "run/report.json", "reviews", "--rubric", "v1", code=code)
        return json.loads(result.stdout) if code != 2 else {}

    def test_pilot_flags_crossed_context_and_preserves_compatible_combinations(self):
        cases = [
            (
                "event_time_conflict",
                "Draft an update ahead of the board meeting.",
                "Tests passed during the board meeting.",
                "Tests passed during the last inspection.",
            ),
            (
                "audience_handoff",
                "Write a checklist for incoming technicians.",
                "Tell the incoming crew about pending jobs.",
                "Ask the outgoing crew for open jobs.",
            ),
            (
                "location_dependent_activity",
                "Describe an ocean swim at our center in Denver.",
                "Swim across the bay.",
                "Travel to the coast for the outing.",
            ),
            (
                "daily_one_time_step",
                "Cover daily routines during renovations.",
                "Check each morning before installing the foundation.",
                "Each morning, check the safety harness.",
            ),
            (
                "weak_key_term",
                "Highlight two key terms in italics.",
                "This *helps* tire *pressure*.",
                "Compare *tire pressure* and *wheel alignment*.",
            ),
            (
                "possible_missing_task",
                "Your answer must contain four sentences. Your response should contain a title.",
                "Here is the information you wanted.",
                None,
            ),
            (
                "missing_keyword",
                "Include keywords [care, plan, hire].",
                "We plan to care about hiring.",
                "Plan to hire with care.",
            ),
            (
                "apparent_word_count",
                "Never use more than 3 words in the response.",
                "I certainly can help.",
                "I can help.",
            ),
        ]
        rows = []
        for _, prompt, problem, valid in cases:
            rows.append({"prompt": prompt, "answer": problem})
            better = prompt if valid else prompt + " Explain evaporation."
            rows.append({"prompt": better, "answer": valid or "Water evaporates as it warms."})
        self.write("train", rows)
        self.scan()
        flags = self.findings()
        for j, (issue, *_) in enumerate(cases):
            with self.subTest(issue):
                self.assertIn(issue, flags.get(f"1:{2 * j + 1}", {}))
                self.assertNotIn(issue, flags.get(f"1:{2 * j + 2}", {}))

    def test_pilot_role_merges_include_continuations_but_exclude_source_material(self):
        draft = "The lighthouse keeper watched the rain. " * 14
        question = "What kinds of tools can you use?"
        intro = "I can help you with the following tasks and services. "
        self.write(
            "train",
            [
                {
                    "prompt": "Write a short story about a lighthouse.\n\n" + draft,
                    "answer": "Let's go further into the keeper's backstory.",
                },
                {
                    "prompt": "Critique this short story:\n\n" + draft,
                    "answer": "The story needs tension.",
                },
                {
                    "prompt": "You are an AI assistant. " + question + "\n\n" + intro * 4,
                    "answer": intro * 4,
                },
                {
                    "prompt": "Could we expand the story?\n\nCould we add another twist?\n\nYes, we can. "
                    + draft,
                    "answer": "To develop the twist, add a visitor.",
                },
                {
                    "prompt": "Write a reply to the following email.\n\n" + draft,
                    "answer": "Thanks for the news.",
                },
                {
                    "prompt": "Write a poem about the coast.\n\n"
                    + draft
                    + "\n\nNow finish the poem.",
                    "answer": draft + "The clouds moved on.",
                },
                {
                    "prompt": "Write an opening scene.\n\nHere's some details to consider.\n"
                    + draft,
                    "answer": draft,
                },
                {
                    "prompt": "Answer the following question. What can a keeper do?\n\nHere are some options. "
                    + draft,
                    "answer": '"Here are some options. ' + draft + '"',
                },
                {
                    "prompt": "Edit the following question and reply.\n\nHere are some options. "
                    + draft,
                    "answer": "Consider adding the question first.",
                },
            ],
        )
        self.scan()
        self.assertEqual(
            {ref for ref, issues in self.findings().items() if "possible_merged_turn" in issues},
            {"1:1", "1:3", "1:4", "1:8"},
        )

    def test_contract_edge_probes_distinguish_alternative_implementations(self):
        cases = [
            (
                "python_recursion_depth",
                "Compute the height of a binary tree. Each node has two children.",
                "def h(t): return 1 + max(h(t[1]), h(t[2])) if t else 0",
                "def h(t): return height_iterative(t)",
            ),
            (
                "python_recursion_depth",
                "Total the entries of a list. Each value is at most 100.",
                "def f(x): return x[0] + f(x[1:]) if x else 0",
                "def f(x): return sum(x) if len(x)<2 else f(x[:len(x)//2])+f(x[len(x)//2:])",
            ),
            (
                "python_character_lower",
                "Keep letters and convert the resulting text to lowercase.",
                "def f(s): return ''.join(c.lower() for c in s if c.isalpha())",
                "def f(s): return ''.join(c for c in s if c.isalpha()).lower()",
            ),
            (
                "python_recursion_bound",
                "Recursively scan a sequence of length up to 2000.",
                "def f(x): return f(x[1:]) if x else 0",
                "def f(x): return f(x[:len(x)//2]) if x else 0",
            ),
            (
                "python_integer_boolean",
                "Reject invalid input unless it is an integer.",
                "def f(x): return isinstance(x, int)",
                "def f(x): return type(x) is int",
            ),
            (
                "python_ascii_only",
                "Keep alphanumeric characters from this Unicode string.",
                "def f(x): return re.sub('[^A-Za-z0-9]', '', x)",
                "def f(x): return ''.join(c for c in x if c.isalnum())",
            ),
            (
                "python_end_anchor",
                "Validate that a filename contains only digits.",
                r"def f(x): return re.match(r'^\d+$', x)",
                r"def f(x): return re.fullmatch(r'\d+', x)",
            ),
            (
                "python_empty_filter",
                "Return strings with at least one non-digit character.",
                "def f(xs): return [s for s in xs if not s.isdigit()]",
                "def f(xs): return [s for s in xs if s and not s.isdigit()]",
            ),
            (
                "python_empty_group",
                "Return the average per station, or zero if a station has no readings.",
                "def average(readings):\n"
                " totals = {}\n"
                " for station, value in readings:\n"
                "  totals.setdefault(station, [0, 0])\n"
                "  totals[station][0] += value\n"
                "  totals[station][1] += 1\n"
                " return {k: t[0] / t[1] if t[1] else 0 for k, t in totals.items()}",
                "def average(readings):\n"
                " return {k: sum(v)/len(v) if v else 0 for k, v in readings.items()}",
            ),
            (
                "python_distinct_indices",
                "Find a triplet with distinct indices.",
                "def f(xs): return any(x+y in set(xs) for x in xs for y in xs)",
                "from itertools import permutations\n"
                "def f(xs): return any(x+y == z for x,y,z in permutations(xs,3))",
            ),
            (
                "python_string_growth",
                "Concatenate strings in O(n) time.",
                "def f(xs):\n s=''\n for x in xs: s += x\n return s",
                "def f(xs): return ''.join(xs)",
            ),
        ]
        rows = [
            {"prompt": prompt, "answer": f"```python\n{program}\n```"}
            for _, prompt, bad, good in cases
            for program in (bad, good)
        ]
        rows.append(
            {
                "prompt": "Move non-digit characters to the beginning of a string.",
                "answer": "```python\ndef first(s):\n"
                " return ''.join(c for c in s if not c.isdigit()) + ''.join(c for c in s if c.isdigit())\n```",
            }
        )
        self.write("train", rows)
        self.scan()
        found = self.findings()
        self.assertNotIn("python_empty_filter", found.get(f"1:{len(rows)}", {}))
        for i, (flag, *_) in enumerate(cases):
            with self.subTest(flag):
                self.assertIn(flag, found.get(f"1:{i * 2 + 1}", {}))
                self.assertNotIn(flag, found.get(f"1:{i * 2 + 2}", {}))

    def test_explicit_limits_and_whole_word_lowering(self):
        cases = [
            ("Recursively sum up to 100 entries.", "def f(x): return x[0]+f(x[1:]) if x else 0"),
            ("List length between 1 and 100.", "def f(x): return x[0]+f(x[1:]) if x else 0"),
            ("Recursively scan |s| ≤ 100.", "def f(s): return f(s[1:]) if s else 0"),
            ("Tree with between 1 and 20 nodes.", "def f(t): return f(t[1]) if t else 0"),
            ("Lowercase ASCII letters.", "def f(s): return ''.join(c.lower() for c in s)"),
            ("Lowercase the words.", "def f(words): return ' '.join(w.lower() for w in words)"),
            ("Lowercase the words.", "def f(s): return ' '.join(w.lower() for w in s.split() if w)"),
        ]
        self.write("train", [
            {"prompt": prompt, "answer": f"```python\n{answer}\n```"}
            for prompt, answer in cases
        ])
        self.scan()
        for flags in self.findings().values():
            self.assertNotIn("python_recursion_depth", flags)
            self.assertNotIn("python_character_lower", flags)

    def test_derivations_and_diagrams_need_independent_evidence(self):
        problems = [
            (
                "unsolicited_rounding",
                "Find the volume.",
                "We round to the nearest liter. " + r"\boxed{3}",
                "Round to the nearest liter.",
            ),
            (
                "diagram_assumption",
                "In the diagram, find the area. [asy]draw(A--B);[/asy]",
                "The diagram shows that the sides are equal. " + r"\boxed{6}",
                "Find the area of an equilateral triangle.",
            ),
            (
                "power_base_case",
                "Given a sequence, find the missing value.",
                r"We have $a_1 = 3^1 = 3$. In general $a_n = 3^{n-1}$. Thus \boxed{2}.",
                None,
            ),
        ]
        rows = []
        for _, prompt, answer, valid in problems:
            rows.append({"prompt": prompt, "answer": answer})
            rows.append(
                {
                    "prompt": valid or prompt,
                    "answer": answer if valid else answer.replace("3^1 = 3", "1"),
                }
            )
        self.write("train", rows)
        self.scan()
        found = self.findings()
        for i, (flag, *_) in enumerate(problems):
            with self.subTest(flag):
                self.assertIn(flag, found.get(f"1:{i * 2 + 1}", {}))
                self.assertNotIn(flag, found.get(f"1:{i * 2 + 2}", {}))

    def test_tool_arguments_must_be_supported_by_visible_context(self):
        def call(n, args, name="search"):
            return {
                "role": "assistant",
                "tool_calls": [{"id": str(n), "name": name, "arguments": args}],
            }

        def reply(n, text="{}"):
            return {"role": "tool", "tool_call_id": str(n), "content": text}

        def user(s):
            return {"role": "user", "content": s}

        def record(*turns):
            return {"messages": [*turns, {"role": "assistant", "content": "Done."}]}

        request = user("Find comedies from this year.")
        movie = call(1, {"release_year": 2023})
        logs = {
            "messages": [{"text": "The packet arrived at noon."}, {"text": "No acknowledgment."}]
        }
        next_search = user("Have you got any other suggestions?")
        self.write(
            "train",
            [
                record(request, movie, reply(1)),
                record(
                    {"role": "system", "content": "Today is 2023-11-21."}, request, movie, reply(1)
                ),
                record(user("Films from the '80s."), call(1, {"release_year": 1980}), reply(1)),
                record(user("Films after 2017."), call(1, {"year": 2017}), reply(1)),
                record(user("Films from 2017."), call(1, {"year": 2017}), reply(1)),
                record(user("Group the messages by type."), call(1, logs), reply(1)),
                record(
                    user("Group the messages by type."),
                    call(1, {}, "fetch"),
                    reply(1, json.dumps(logs)),
                    call(2, logs),
                    reply(2),
                ),
                record(
                    user("Show comedies."),
                    call(1, {"genre": "comedy"}),
                    reply(1),
                    next_search,
                    call(2, {"genre": "comedy"}),
                    reply(2),
                ),
                record(
                    user("Show comedies."),
                    call(1, {"genre": "comedy"}),
                    reply(1),
                    next_search,
                    call(2, {"genre": "comedy", "page": 2}),
                    reply(2),
                ),
            ],
        )
        self.scan()
        findings = self.findings()
        for issue, expected in [
            ("relative_year_without_date", {1}),
            ("decade_as_single_year", {3}),
            ("year_range_as_equality", {4}),
            ("unsupported_tool_data", {6}),
            ("repeated_request_for_alternatives", {8}),
        ]:
            with self.subTest(issue):
                self.assertEqual(
                    {ref for ref, codes in findings.items() if issue in codes},
                    {f"1:{i}" for i in expected},
                )

    def test_instructions_and_transforms_preserve_evidence(self):
        def task(system, question, answer, reasoning=None):
            return {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer, "reasoning": reasoning},
                ]
            }

        source = "How about Wednesday at noon? Let me know if that works."
        brief = "Provide an objective summary of the input text."
        rewrite = "Rewrite the input text to sound more formal."
        self.write(
            "train",
            [
                task(brief, source, "She confirms the Wednesday meeting."),
                task(brief, source, "She proposes Wednesday at noon."),
                task(
                    rewrite,
                    "I have been testing the pump.",
                    "Over the past few months, I tested the pump.",
                ),
                task(
                    rewrite,
                    "I have been testing the pump for the past few months.",
                    "Over the past few months, I tested the pump.",
                ),
                task(
                    "Respond clearly.",
                    "List ingredients.",
                    "**Honey** and oats.",
                    "Avoid any markdown.",
                ),
                task(
                    "Respond clearly.", "List ingredients.", "**Honey** and oats.", "Use markdown."
                ),
                task("Respond clearly.", "Compile the results in JSON format.", "**Results**"),
                task("Respond clearly.", "Compile the results in JSON format.", '{"items":[]}'),
                task(
                    "Respond clearly.",
                    "Where is my order?",
                    "I'll look up the latest delivery status for you.",
                ),
                task(
                    "Respond clearly.",
                    "Where is my order?",
                    "You can look up the latest delivery status online.",
                ),
            ],
        )
        self.scan()
        findings = self.findings()
        for code, n in [
            ("proposal_as_confirmation", 1),
            ("unsupported_timeframe", 3),
            ("reasoning_format_conflict", 5),
            ("apparent_missing_json_container", 7),
            ("external_action_without_tool", 9),
        ]:
            with self.subTest(code):
                self.assertEqual(
                    {ref for ref, issues in findings.items() if code in issues}, {f"1:{n}"}
                )

    def test_quoting_and_local_constraints_have_distinct_scopes(self):
        cases = [
            (
                "exact_phrase_choice",
                'Use one of the following exact phrases: "green", "go now".',
                "Green",
                "go now",
            ),
            (
                "exact_sentence_ending",
                'End the story with the exact sentence: "She said, \u0027Stop!\u0027"',
                'She said, "Stop!"',
                "She said, 'Stop!'",
            ),
            (
                "paragraph_keyword_count",
                'Each paragraph should contain the keywords "oak" and "elm" exactly once.',
                "Oak, oak.\n\nElm, elm.",
                "Oak, elm.\n\nElm, oak.",
            ),
            (
                "apparent_word_count",
                "The speech should be exactly 4 words in length.",
                "It is fine.",
                "It is fine now.",
            ),
            (
                "apparent_sentence_count",
                "Describe this panorama in 2 sentences.",
                "Sky. Sea. Sand.",
                "Sky above. Sea below.",
            ),
            (
                "list_without_bullets",
                "Format the guide in 2 numbered bullet lists.",
                "1. Lunch\n- Soup\n2. Dinner\n```\n- code\n```",
                "1. Lunch\n- Soup\n2. Dinner\n- Rice",
            ),
        ]
        self.write(
            "train", [{"prompt": p, "answer": a} for _, p, bad, good in cases for a in (bad, good)]
        )
        self.scan()
        flags = self.findings()
        for i, (issue, *_) in enumerate(cases):
            with self.subTest(issue):
                self.assertIn(issue, flags.get(f"1:{i * 2 + 1}", {}))
                self.assertNotIn(issue, flags.get(f"1:{i * 2 + 2}", {}))

    def test_recover_prespecified_extra_decisions_only_on_the_same_corpus(self):
        self.write("train", [{"prompt": str(n), "answer": "item " + str(n)} for n in range(5)])
        self.scan("--include-text", "--per-stratum", "2", out="old")
        old = self.root / "old"
        self.write("primary", [decision(x, "pass") for x in read(old / "sample.jsonl")])
        new = self.scan("--prebuild", "--per-stratum", "2", "--include-text")
        external = [
            {k: v for k, v in decision(x, "fail").items() if k != "audit_id"}
            for x in read(self.out / "sample.jsonl")
            if x["ref"] in new["supplemental"]
        ]

        def recover(data, status):
            self.write("extra", data)
            self.review(
                "collect",
                "run/report.json",
                "primary",
                "--previous-report",
                "old/report.json",
                "--supplemental",
                "extra",
                "--out",
                "recovered",
                code=status,
            )

        recover(external[:-1], 2)
        recover([dict(x, row={"prompt": "invented", "answer": "guess"}) for x in external], 2)
        recover([{k: v for k, v in x.items() if k != "row"} for x in external], 2)
        recover(external, 0)
        merged = read(self.root / "recovered")
        totals = self.summarize(merged)["sample"]
        self.assertEqual((totals["pass"], totals["fail"], totals["pending"]), (2, 3, 0))
        self.assertFalse(any("row" in item for item in merged))
        self.assertEqual(
            {x["source_ledger_sha256"] for x in merged if x["ref"] in new["supplemental"]},
            {hashlib.sha256((self.root / "extra").read_bytes()).hexdigest()},
        )

    def test_planned_rescan_keeps_old_diagnostics_separate_and_bound(self):
        self.write(
            "train",
            [
                {"prompt": "Calculate an example for " + str(i), "answer": f"1 + 1 = {100 + i}"}
                for i in range(10)
            ],
        )
        old = self.scan("--per-stratum", "1", "--examples", "3", "--include-text", out="old")
        self.assertEqual(len(old["targeted"]), 3)
        self.write("plan.json", [{"extra_per_source": {}}])
        new = self.scan(
            "--review-plan",
            "plan.json",
            "--expect",
            "old/report.json",
            "--per-stratum",
            "1",
            "--examples",
            "0",
            "--include-text",
        )
        self.assertCountEqual(new["targeted"], old["targeted"])
        self.assertEqual(len(new["strata"][0]["sample"]), 1)
        self.write(
            "diagnostics", [decision(x, "fail") for x in read(self.root / "old/targeted.jsonl")]
        )
        self.review(
            "collect",
            "run/report.json",
            "diagnostics",
            "--previous-report",
            "old/report.json",
            "--out",
            "carried",
        )
        totals = self.summarize(read(self.root / "carried"), code=1)
        self.assertEqual(totals["targeted_only"]["fail"], 3)
        self.assertEqual(totals["sample"]["fail"], 0)

    def test_overlap_context_and_exposure(self):
        row = {
            "source": "a",
            "id": "private-id",
            "prompt": "private prompt",
            "completion": "private text",
            "scored_tokens": 4,
            "stepped_tokens": 8,
        }
        self.write("train", [row, row, {**row, "id": 2, "completion": "alternative"}])
        self.write(
            "part.gz",
            [
                {
                    "system": "different",
                    "prompt": "private prompt",
                    "response": "different",
                    "group_id": "doc",
                },
                {"instruction": "Explain", "input": "one", "output": "unique", "stepped_tokens": 0},
                {"instruction": "Explain", "input": "two", "output": "also unique"},
            ],
        )
        self.write(
            "dev",
            [
                {"prompt": " PRIVATE   PROMPT ", "group_id": "doc"},
                {"prompt": "Explain", "input": "one"},
            ],
        )
        r = self.scan("part.gz", "--heldout", "dev")
        issues = self.findings()
        self.assertEqual(r["train"]["rows"], 6)
        self.assertEqual(r["heldout"]["rows"], 2)
        self.assertEqual(r["train"]["scored_tokens"], {"known_rows": 3, "known_sum": 12})
        self.assertEqual(r["train"]["stepped_tokens"], {"known_rows": 4, "known_sum": 24})
        self.assertEqual(r["train_identity"]["example"]["unique"], 5)
        self.assertEqual(
            r["train_issue_exposure"]["duplicate_example"]["stepped_tokens"],
            {"known_rows": 2, "known_sum": 16},
        )
        self.assertEqual(issues["1:1"]["duplicate_id"], "1:2")
        for ref in ("1:1", "1:2", "1:3"):
            self.assertIn("multiple_targets", issues[ref])
            self.assertEqual(issues[ref]["heldout_folded"], "3:1")
            self.assertNotIn("heldout_prompt", issues[ref])
        self.assertEqual(issues["2:1"], {"heldout_user": "3:1", "heldout_group_id": "3:1"})
        self.assertNotIn("multiple_targets", issues["2:2"])
        self.assertEqual(issues["2:2"]["heldout_prompt"], "3:2")
        self.assertNotIn("heldout_prompt", issues["2:3"])
        for path in self.out.iterdir():
            self.assertNotIn(b"private", path.read_bytes())

    def test_many_to_many_overlap_counts_both_sides(self):
        row = {"prompt": "p", "answer": "a", "group_id": 9}
        self.write("train", [row] * 3 + [{"prompt": "other", "answer": "b"}])
        self.write("dev", [{"prompt": "p", "group_id": 9}] * 2 + [{"prompt": "new"}])
        self.write("test", [{"prompt": "similar", "group_id": 9}])
        r = self.scan("--heldout", "dev", "test", "--per-stratum", "0")
        self.assertEqual(r["flagged_lines"], {"train": 3, "heldout": 3})
        self.assertEqual(r["heldout_identity"]["group_id"], {"known_rows": 3, "unique": 1})
        self.assertEqual(r["train"]["issues"]["heldout_group_id"], 3)
        self.assertEqual(r["heldout"]["issues"]["train_group_id"], 3)
        self.assertEqual(r["heldout"]["issues"]["train_prompt"], 2)
        self.assertEqual([item["cross_split_lines"] for item in r["inputs"]], [3, 2, 1])
        self.assertEqual(r["inputs"][1]["issues"]["train_prompt"], 2)
        self.assertNotIn("train_prompt", r["inputs"][2]["issues"])
        issues = self.findings()
        self.assertEqual(issues["3:1"], {"train_group_id": "1:1"})
        self.assertEqual(issues["2:1"]["train_prompt"], "1:1")
        self.assertEqual(issues["2:2"]["train_prompt"], "1:1")
        self.assertTrue(all(x["ref"].startswith("1:") for x in read(self.out / "targeted.jsonl")))

    def test_shared_early_turn_and_separate_reasoning(self):
        user = {"role": "user", "content": "Compute"}
        reply = {"role": "assistant", "reasoning": "2 + 2 = 5", "content": "4"}
        early = [user, reply]
        self.write("train", [{"messages": [*early, user, dict(reply, reasoning="2 + 2 = 4")]}])
        self.write(
            "dev", [{"messages": early}, {"messages": [user, dict(reply, reasoning="2 + 2 = 4")]}]
        )
        report = self.scan("--heldout", "dev")
        issues = self.findings()
        self.assertEqual(report["train"]["reasoning_turns"], 2)
        self.assertEqual(report["train"]["reasoning_characters"], 18)
        self.assertIn("inconsistent_equation", issues["1:1"])
        self.assertNotIn("heldout_example", issues["1:1"])
        self.assertEqual(issues["1:1"]["heldout_prompt_target"], "2:1")
        self.assertEqual(issues["1:1"]["heldout_final_target"], "2:1")
        self.assertEqual(issues["2:1"]["train_prompt_target"], "1:1")
        self.assertEqual(issues["2:1"]["train_final_target"], "1:1")
        self.assertIn("train_prompt", issues["2:2"])
        self.assertNotIn("train_prompt_target", issues["2:2"])

    def test_heldout_final_action_inside_training(self):
        user = {"role": "user", "content": "Look up an item"}
        call = {"role": "assistant", "tool_calls": [{"name": "lookup", "id": "call1"}]}
        result = {"role": "tool", "tool_call_id": "call1", "content": "two"}
        reply = {"role": "assistant", "content": "Two items."}
        self.write(
            "train",
            [
                {"messages": [user, call, result, reply]},
                {"messages": [user, dict(call, weight=0), result, reply]},
            ],
        )
        self.write(
            "dev",
            [
                {"messages": [user, call]},
                {"messages": [user, call, result, dict(reply, content="Something else.")]},
                {"messages": [user, call, result]},
            ],
        )
        report = self.scan("--heldout", "dev")
        issues = self.findings()
        self.assertEqual(report["inputs"][1]["issues"]["train_prompt_target"], 3)
        self.assertEqual(report["inputs"][1]["issues"]["train_final_target"], 1)
        self.assertNotIn("train_example", report["heldout"]["issues"])
        self.assertEqual(issues["1:1"]["heldout_final_target"], "2:1")
        self.assertNotIn("heldout_final_target", issues["1:2"])
        self.assertEqual(issues["2:1"]["train_final_target"], "1:1")
        self.assertNotIn("train_final_target", issues["2:2"])
        self.assertNotIn("train_final_target", issues["2:3"])

    def test_shared_actions_ignore_ids_and_respect_training_masks(self):
        def row(text, name, args, weight, *, nested=False):
            fn = {"name": "query", "arguments": args}
            call = {"id": name, **({"function": fn} if nested else fn)}
            return {
                "messages": [
                    {"role": "user", "content": text},
                    {
                        "role": "assistant",
                        "weight": weight,
                        "tool_calls": [call],
                        "reasoning": "An independent calculation explains the very specific selection. "
                        * 2,
                    },
                    {"role": "tool", "content": "done", "tool_call_id": name},
                    {"role": "assistant", "content": text + " done"},
                ]
            }

        self.write(
            "train",
            [
                row("a", "id1", '{"a":3,"b":false}', 1, nested=True),
                row("b", "id2", {"b": False, "a": 3}, 0),
                row("c", "id3", {"a": "3", "b": False}, 1),
                row("d", "id4", {}, 1),
            ],
        )
        self.write(
            "dev",
            [
                row("e", "different", {"b": False, "a": 3}, 0),
                row("f", "other", {}, 0),
            ],
        )
        report = self.scan("--heldout", "dev", "--per-stratum", "0")
        self.assertEqual(report["train"]["issues"]["heldout_tool_call"], 1)
        self.assertEqual(report["train"]["issues"]["heldout_reasoning"], 3)
        self.assertEqual(self.findings()["1:1"]["heldout_tool_call"], "2:1")
        self.assertEqual(self.findings()["2:1"]["train_tool_call"], "1:1")

    def test_multiturn_actions_and_tool_results(self):
        user = {"role": "user", "content": "Use a tool"}
        call = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": x, "function": {"name": "lookup", "arguments": "{}"}} for x in ("a", "b")
            ],
        }
        a, b = ({"role": "tool", "content": "8 + 2 = 11", "tool_call_id": x} for x in ("a", "b"))
        final = {"role": "assistant", "content": "8 + 2 = 10"}
        self.write(
            "train",
            [
                {"messages": m}
                for m in [
                    [user, call, b, a, final],
                    [user, call],
                    [user, call, a, final],
                    [user, call, a, a, b, call, a, b, final],
                    [user, dict(final, weight=0, content="1 - 2 = 3"), user, final],
                    [
                        user,
                        final,
                        {"role": "user", "content": "again"},
                        {"role": "assistant", "content": "8 + 2 = 11\n10"},
                    ],
                ]
            ],
        )
        self.write("dev", [{"messages": [user, call, b, a]}])
        report = self.scan("--heldout", "dev")
        self.assertEqual(report["train"]["assistant_turns"], 11)
        issues = self.findings()
        self.assertEqual(issues["1:1"]["heldout_prompt"], "2:1")
        self.assertNotIn("inconsistent_equation", issues["1:1"])
        self.assertNotIn("empty_target", issues["1:2"])
        self.assertNotIn("missing_tool_result", issues["1:2"])
        self.assertIn("missing_tool_result", issues["1:3"])
        self.assertIn("unmatched_tool_result", issues["1:4"])
        self.assertIn("reused_call_id", issues["1:4"])
        self.assertNotIn("inconsistent_equation", issues["1:5"])
        self.assertIn("inconsistent_equation", issues["1:6"])
        self.assertIn("multiple_targets", issues["1:6"])

    def test_review_leads_respect_supervision_and_verbatim_requests(self):
        answer = "The new timetable includes the northbound departures. " * 4
        user = {"role": "user", "content": "Please summarize. " + answer[:100]}
        target = {"role": "assistant", "content": answer}
        call = {
            "role": "assistant",
            "tool_calls": [{"id": "a", "name": "lookup", "arguments": {}}],
        }
        result = {"role": "tool", "tool_call_id": "a", "content": '{"ok":false}'}
        final = {"role": "assistant", "content": "No result"}
        fence = chr(96) * 3
        code = f"{fence}python\ndef f(x): return x\nx = 1\n{fence}"
        self.write(
            "train",
            [
                {"messages": [user, target]},
                {"messages": [user, dict(target, weight=0), user, final]},
                {"messages": [dict(user, content="Copy this verbatim. " + answer), target]},
                {"messages": [user, call, result, final]},
                {"messages": [user, dict(call, weight=0), result, final]},
                {"messages": [user, call, dict(result, content='{"ok":true}'), final]},
                {"prompt": "Write f.", "completion": code},
                {"prompt": "Compute.", "completion": "360 / 35 = 10.286\n1 / 4 = 0.25"},
                {"prompt": "Compute again.", "completion": "1 / 4 = 0.25"},
                {"prompt": "Write g.", "completion": code.replace("x = 1", "def f(y): return y")},
                {"prompt": "Write h.", "completion": code.replace("x = 1", "def (")},
                {
                    "prompt": "Begin by echoing the exact prompt below verbatim. " + answer,
                    "completion": answer,
                },
            ],
        )
        self.scan()
        issues = self.findings()
        for issue, lines in (
            ("prompt_contains_answer", [1]),
            ("supervised_tool_failure", [4]),
            ("python_trailing_assignment", [7]),
            ("inexact_decimal_equality", [8]),
            ("python_redefined_name", [10]),
            ("python_parse_error", [11]),
        ):
            self.assertEqual(
                {k for k, v in issues.items() if issue in v}, {f"1:{n}" for n in lines}
            )

    def test_diagnostics_for_unexecuted_actions_and_explicit_formats(self):
        fence = chr(96) * 3
        code = f"{fence}python\ndef f(x): return x\n# Testing\n{fence}"
        self.write(
            "train",
            [
                {"prompt": "Output: Print the value", "completion": code},
                {
                    "prompt": "Output: Print the value",
                    "completion": code.replace("# Testing", "print(f(3))"),
                },
                {"prompt": "Send the invite.", "completion": "I will send the invite."},
                {"prompt": "Draft the reply.", "completion": "I will send the invite."},
                {"prompt": "The email should contain no more than 2 words.", "completion": "a b c"},
                {"prompt": "The last paragraph is exactly 1 word.", "completion": "a b\n\nc"},
                {"prompt": "The last paragraph is exactly 2 words.", "completion": "a b\n\nc"},
                {"prompt": "Return only JSON.", "completion": fence + "json\n{}\n" + fence},
                {"prompt": "The entire output must be JSON.", "completion": '{"a":1}'},
                {"prompt": "Show me a sample.", "completion": code.replace("# Testing", "")},
            ],
        )
        self.scan()
        issues = self.findings()
        for flag, lines in (
            ("python_missing_print", [1]),
            ("python_trailing_demo", [1]),
            ("external_action_without_tool", [3]),
            ("apparent_word_count", [5, 7]),
            ("apparent_invalid_raw_json", [8]),
        ):
            self.assertEqual({k for k, v in issues.items() if flag in v}, {f"1:{n}" for n in lines})

    def test_visible_constraints_survive_history_and_tool_results(self):
        system = {"role": "system", "content": "Use friendly language and emojis."}
        user = {"role": "user", "content": "Send a greeting."}
        answer = {"role": "assistant", "content": "Good morning!", "reasoning": "Use a ☀️"}
        call = {
            "role": "assistant",
            "tool_calls": [{"id": "q", "name": "get", "arguments": {}}],
        }
        result = {"role": "tool", "tool_call_id": "q", "content": '{"result":"🌞"}'}
        request = {"role": "user", "content": "Return the selected entries as JSON objects."}
        self.write(
            "train",
            [
                {"messages": [system, user, answer]},
                {
                    "messages": [
                        system,
                        user,
                        dict(answer, weight=0),
                        user,
                        dict(answer, content="Hi! 🌞"),
                    ]
                },
                {"messages": [dict(system, content="Use emojis where appropriate."), user, answer]},
                {"messages": [dict(system, content="Do not use emojis."), user, answer]},
                {"messages": [request, call, result, answer]},
                {
                    "messages": [
                        request,
                        call,
                        result,
                        dict(answer, content='```json\n{"id":2}\n```'),
                    ]
                },
                {"messages": [dict(system, role="developer"), user, call, result, answer]},
                {"prompt": "The summary should be exactly 3 words.", "answer": "Sales fell."},
                {
                    "prompt": 'The first word of the second paragraph must be "Next".',
                    "answer": "Next.",
                },
                {
                    "prompt": 'The first word of the second paragraph must be "Next".',
                    "answer": "First.\n\nNext, go.",
                },
                {"prompt": "Describe my JSON file.", "answer": "It stores a list of records."},
                {
                    "messages": [
                        dict(system, content="Return only JSON."),
                        user,
                        call,
                        result,
                        dict(answer, content="{}"),
                    ]
                },
            ],
        )
        self.scan()
        findings = self.findings()
        for flag, expected in (
            ("apparent_missing_emoji", [1, 7]),
            ("apparent_missing_json_container", [5]),
            ("apparent_word_count", [8]),
            ("apparent_paragraph_opener", [9]),
            ("apparent_invalid_raw_json", []),
        ):
            self.assertEqual(
                {ref for ref, issues in findings.items() if flag in issues},
                {f"1:{i}" for i in expected},
            )

    def test_dialogue_and_math_leads_preserve_supplied_material(self):
        advice = "To start, decide which plans are realistic. " * 4
        request = "How do I plan a week?\n\n"
        earlier = {
            "role": "assistant",
            "content": "Bread pairs well.",
            "reasoning": "The user previously asked about soup.",
        }
        user = {"role": "user", "content": "What goes with it?"}
        self.write(
            "train",
            [
                {"prompt": request + advice, "answer": "Keep an agenda."},
                {
                    "prompt": "Can you rewrite this passage?\n\n" + advice,
                    "answer": "Choose achievable goals.",
                },
                {"prompt": request + "> " + advice, "answer": "Choose achievable goals."},
                {"prompt": "Finish with this exact phrase [ender].", "answer": "Bye [ender]."},
                {"prompt": 'Finish with [ender]. [ender] can be "Thanks!"', "answer": "Thanks!"},
                {"prompt": "Draft a template for [city_name].", "answer": "I live in [city_name]."},
                {"prompt": "Write a sentence about rain.", "answer": "A [rain]y day."},
                {"prompt": "Explain scheduling.", "answer": "Agree on time and地点 first."},
                {"prompt": "Translate to Japanese.", "answer": "東京駅はJR東日本の駅。"},
                {"prompt": "Find a side.\n\nNew Problem: Find the area.", "answer": "4"},
                {"prompt": "Find a side.\n\n(Note: use metres.)", "answer": "4 m"},
                {"prompt": "How many per term?", "answer": r"A term is about 8 weeks. \boxed{16}"},
                {
                    "prompt": "How many per term of 8 weeks?",
                    "answer": r"A term is about 8 weeks. \boxed{16}",
                },
                {
                    "prompt": "How many pieces?",
                    "answer": r"Round down, then round down again. \boxed{2}",
                },
                {
                    "prompt": "Round down each time.",
                    "answer": r"Round down, then round down again. \boxed{2}",
                },
                {"messages": [user, earlier]},
                {"messages": [dict(user, content="Soup?"), dict(earlier, weight=0), user, earlier]},
                {
                    "prompt": "Use [keyword] twice.\n[keyword]: blue",
                    "answer": "Blue sky, blue sea.",
                },
                {"prompt": "Visit [city_name].\n[city_name]=Bath", "answer": "Welcome to Bath."},
            ],
        )
        self.scan()
        findings = self.findings()
        for flag, n in (
            ("possible_merged_turn", 1),
            ("possible_unfilled_slot", 4),
            ("bracket_inside_word", 7),
            ("possible_script_splice", 8),
            ("appended_problem", 10),
            ("assumed_duration", 12),
            ("repeated_rounding", 14),
            ("possible_invented_history", 16),
        ):
            self.assertEqual(
                [ref for ref, issues in findings.items() if flag in issues], [f"1:{n}"]
            )

    def test_code_contracts_and_execution_risks_are_static(self):
        def code(prompt, body):
            return {"prompt": prompt, "answer": f"```python\n{body}\n```"}

        words = "Words are sequences of alphanumeric characters."
        expression = r"def split(s): return re.findall(r'\w+', s)"
        same = "Decide whether two JSON objects are equivalent."
        stdio = "The first line contains n. Output a single line containing n."
        marker = self.root / "probe"
        self.write(
            "train",
            [
                code(words, expression),
                code(words + " Also count underscores.", expression),
                code(words, r"def split(s): return re.findall(r'[^\W_]+', s)"),
                code(same, "def same(x, y): return x == y"),
                code(same, "def same(x, y): return type(x) == type(y) and x == y"),
                code(stdio, "def solve(n): return n"),
                code(stdio, "print(input())"),
                code("Clean a temporary directory.", "def clean(path): shutil.rmtree(path)"),
                dict(
                    code("Return n.", "def solve(n): return n"),
                    tests=[f"open({str(marker)!r}, 'w').close()\nos.remove('unused')"],
                ),
                code("Test a set.", "def discard(xs, x): xs.remove(x)"),
            ],
        )
        self.scan()
        self.assertFalse(marker.exists())
        findings = self.findings()
        for flag, expected in (
            ("python_word_character_scope", [1]),
            ("python_json_equality", [4]),
            ("python_missing_print", [6]),
            ("filesystem_deletion_code", [8, 9]),
        ):
            self.assertEqual(
                {ref for ref, issues in findings.items() if flag in issues},
                {f"1:{i}" for i in expected},
            )

    def test_semantic_tool_leads_distinguish_dependent_and_sequential_calls(self):
        def call(identifier, name, args):
            return {"id": identifier, "function": {"name": name, "arguments": json.dumps(args)}}

        def example(prompt, groups, final="Done"):
            messages = [{"role": "user", "content": prompt}]
            for group in groups:
                messages.append({"role": "assistant", "tool_calls": group})
                messages.extend(
                    {"role": "tool", "content": "{}", "tool_call_id": c["id"]} for c in group
                )
            messages.append({"role": "assistant", "content": final})
            return {"messages": messages}

        lookup = call("a", "get_users", {})
        update = call("b", "update_list", {"users": ["K"]})
        query = "Update the list with the retrieved users."
        by_year = call("f", "search", {"year": 1990})
        by_title = call("s", "search", {"title": "A. Smith"})
        self.write(
            "train",
            [
                example(query, [[lookup, update]]),
                example(query, [[lookup], [update]]),
                example("Show users and independently add K.", [[lookup, update]]),
                example("Films from the 1990s.", [[by_year]]),
                example("Films from 1990.", [[by_year]]),
                example("Films with A. Smith.", [[by_title]], "Films starring A. Smith."),
                example("Find the film titled A. Smith.", [[by_title]], "Found A. Smith."),
                example(
                    "Create it.",
                    [[update]],
                    "Created successfully. In an actual implementation you would receive it.",
                ),
                example("Create it.", [[update]], "Created successfully."),
            ],
        )
        self.scan()
        findings = self.findings()
        for flag, n in (
            ("possible_parallel_dependency", 1),
            ("decade_as_single_year", 4),
            ("possible_title_argument_mismatch", 6),
            ("possible_simulated_success", 8),
        ):
            self.assertEqual(
                [ref for ref, issues in findings.items() if flag in issues], [f"1:{n}"]
            )

    def test_search_is_not_playback_and_time_sensitive_claims_need_context(self):
        request = {"role": "user", "content": "Find a recording."}
        offer = {"role": "assistant", "content": "Would you like to listen to the preview?"}
        yes = {"role": "user", "content": "I'd love to listen to it."}
        reply = {"role": "assistant", "content": "Enjoy listening to your selection!"}
        search = {"name": "search_audio"}
        history = [request, offer, yes]
        where = "Try these stores at 17 North Street and 44 South Avenue."
        model = "The latest model is the X3."
        retrieved = [
            dict(request, content="Find some stores."),
            {"role": "assistant", "tool_calls": [{"name": "search", "id": "q", "arguments": {}}]},
            {"role": "tool", "tool_call_id": "q", "content": where},
            dict(reply, content=where),
        ]
        self.write(
            "train",
            [
                {"tools": [search], "messages": [*history, reply]},
                {"tools": [search, {"name": "play_audio"}], "messages": [*history, reply]},
                {"messages": [*history, dict(reply, content="I can't play audio here.")]},
                {"prompt": "What is the latest model?", "answer": model},
                {"prompt": "What is the latest model as of 2021?", "answer": model},
                {"prompt": "Find some stores.", "answer": where},
                {"messages": retrieved},
                {"prompt": "Rewrite this store list.", "answer": where},
            ],
        )
        self.scan()
        findings = self.findings()
        for issue, ref in (
            ("possible_unsupported_playback", "1:1"),
            ("undated_current_claim", "1:4"),
            ("unverified_business_addresses", "1:6"),
        ):
            self.assertEqual({k for k, values in findings.items() if issue in values}, {ref})

    def test_shared_program_inside_a_longer_explanation(self):
        code = "```python\ndef double(x): return x * 2\n```"
        other = "```py\ndef unrelated(x): return x - 1\n```"
        explanation = "Here is a detailed comparison of the methods. " * 800
        self.write(
            "train",
            [
                {"prompt": "Scale.", "completion": explanation + "\n" + code},
                {"prompt": "Different scale.", "completion": code.replace("* 2", "* 3")},
            ],
        )
        self.write(
            "test", [{"prompt": "Compare.", "completion": f"{other}\n{explanation}\n{code}"}]
        )
        self.scan("--heldout", "test")
        issues = self.findings()
        self.assertEqual(issues["1:1"]["heldout_python_body"], "2:1")
        self.assertNotIn("heldout_python_body", issues.get("1:2", {}))

    def test_frequent_answers_use_distinct_supervised_training_rows(self):
        fence = chr(96) * 3
        code = f"{fence}python\ndef f(x): return x\n{fence}"
        prose = "Today we walked along the old trail at sunrise and stopped for a picnic at noon."
        prose += " The path was muddy."
        self.write(
            "train",
            [
                *({"prompt": f"Write {i}.", "completion": f"{i}\n{code}"} for i in range(5)),
                *({"prompt": f"Tell {i}.", "completion": prose} for i in range(10)),
                {
                    "messages": [
                        {"role": "user", "content": "Earlier"},
                        {"role": "assistant", "content": code, "weight": 0},
                        {"role": "user", "content": "Now"},
                        {"role": "assistant", "content": "Done"},
                    ]
                },
            ],
        )
        self.scan()
        issues = self.findings()
        for flag, lines in (
            ("frequent_python_body", range(1, 6)),
            ("frequent_answer", range(6, 16)),
        ):
            flagged = {k: v[flag] for k, v in issues.items() if flag in v}
            self.assertEqual(set(flagged), {f"1:{n}" for n in lines})
            self.assertTrue(all(v in flagged and k != v for k, v in flagged.items()))

    def test_declared_tools_and_argument_diagnostics(self):
        def user(i):
            return {"role": "user", "content": f"Check item {i}"}

        schema = {
            "type": "object",
            "properties": {
                "n": {"type": "integer"},
                "note": {"type": ["string", "null"]},
                "extra": {"type": "string", "nullable": True},
            },
            "required": ["n"],
            "additionalProperties": False,
        }
        tool = {"name": "count", "parameters": schema}
        system = {"role": "system", "content": "", "tools": [{"function": tool}]}

        def action(args, name="count"):
            call = {"id": "a", "function": {"name": name, "arguments": args}}
            return {"role": "assistant", "tool_calls": [call]}

        valid = action('{"n":3.0,"note":null,"extra":null}')
        result = {"role": "tool", "content": "3", "tool_call_id": "a", "name": "other"}
        reply = {"role": "assistant", "content": "Three."}
        self.write(
            "train",
            [
                {"messages": [system, user(1), valid]},
                {"tools": [tool], "messages": [user(2), action({"n": True, "other": 2})]},
                {"messages": [system, user(3), action({"note": []})]},
                {"messages": [system, user(4), action({"n": 2}, "other")]},
                {"messages": [system, user(5), action('{"n":3,"n":1}')]},
                {"messages": [system, user(6), valid, result, reply]},
                {"messages": [user(7), valid]},
                {"messages": [system, user(8), action(None)]},
                {"messages": [system, user(9), action({"n": 3.5})]},
            ],
        )
        report = self.scan()
        issues = self.findings()
        self.assertEqual(report["train"]["tool_calls"], 9)
        self.assertEqual(report["train"]["calls_with_schema"], 5)
        self.assertNotIn("1:1", issues)
        self.assertEqual(set(issues["1:2"]), {"argument_type_mismatch", "extra_argument"})
        self.assertEqual(
            set(issues["1:3"]), {"argument_type_mismatch", "missing_required_argument"}
        )
        self.assertEqual(set(issues["1:4"]), {"undeclared_tool"})
        self.assertEqual(set(issues["1:5"]), {"invalid_tool_arguments"})
        self.assertEqual(set(issues["1:6"]), {"tool_result_name_mismatch"})
        self.assertNotIn("1:7", issues)
        self.assertEqual(set(issues["1:8"]), {"invalid_tool_arguments"})
        self.assertEqual(set(issues["1:9"]), {"argument_type_mismatch"})

    def test_invalid_records_and_known_coverage_gaps(self):
        raw = [
            b"\xff",
            b"",
            b"[]",
            b'{"prompt":"x","answer":"a","answer":"b"}',
            b'{"prompt":"x","answer":"\\ud800"}',
            b'{"prompt":"x","answer":NaN}',
            b'{"messages":[{"role":"assistant","content":[]}]}',
            b'{"prompt":"x","answer":"a","response":"b"}',
            b'{"prompt":"x","answer":"ok","scored_tokens":true}',
            b'{"prompt":"x"}',
        ]
        good = {"prompt": "Q", "completion": "", "scored_tokens": 0, "finish_reason": "length"}
        (self.root / "train").write_bytes(b"\n".join(raw) + b"\n" + encode(good))
        self.write("dev", [{"messages": [{"role": "reviewer", "content": "x"}]}])
        r = self.scan("--heldout", "dev", code=1)
        self.assertEqual([s["invalid"] for s in r["inputs"]], [len(raw), 1])
        self.assertEqual(r["train"]["rows"], 1)
        self.assertEqual(
            r["train"]["issues"], {"empty_target": 1, "zero_scored_tokens": 1, "truncated": 1}
        )
        self.assertEqual(len(self.findings()), len(raw) + 2)
        self.assertEqual(r["strata"][0]["sample"], ["1:11"])
        summary = self.summarize([decision(read(self.out / "sample.jsonl")[0], "fail")])
        self.assertEqual(summary["excluded_invalid_train_lines"], len(raw))
        self.assertEqual(summary["estimate_for_readable_train_rows"]["confidence_95"], [1, 1])

    def test_independent_evidence(self):
        cases = [
            ("1/2", {"number": "0.50"}),
            ("1/2", {"number": "2"}),
            ("1/0", {"number": "1"}),
            ("3 then 4", {"number": "4"}),
            ("-1.1", {"number": "-11/10"}),
            ('{"a":true,"b":[0]}', {"json": {"b": [0], "a": True}}),
            ('{"a":1}', {"json": {"a": True}}),
            ('{"a":1,"a":2}', {"json": {"a": 2}}),
            ('{"a":1.00000000000000000001}', {"json": {"a": 1}}),
            ("A ", {"exact": "A"}),
            ("A ", {"exact": "A "}),
            ("?", {"status": "unknown"}),
            ("ok", {"status": "pass"}),
            ("wrong", {"status": "fail"}),
            ("other", None),
        ]
        rows = [{"prompt": f"Q{i}", "completion": text} for i, (text, _) in enumerate(cases)]
        self.write("train", rows)
        self.write(
            "checks.gz",
            [
                {
                    "sha256": hashlib.sha256(encode(row)).hexdigest(),
                    "checks": {"oracle.v1": rule} if rule else {},
                }
                for row, (_, rule) in zip(rows, cases, strict=True)
            ],
        )
        r = self.scan("--checks", "checks.gz", code=1)
        stats = r["train"]["reference_checks"]["oracle.v1"]
        self.assertEqual(stats, {"pass": 5, "fail": 8, "unknown": 1, "not_run": 1})
        reference = r["train"]["reference_coverage"]
        self.assertEqual(reference.pop("failed_row_exposure")["scored_tokens"]["known_rows"], 0)
        self.assertEqual(
            reference,
            {
                "any_check": 14,
                "any_pass_or_fail": 13,
                "any_fail": 8,
                "any_unknown": 1,
                "no_checks": 1,
            },
        )
        issues = self.findings()
        self.assertEqual(
            {k for k, v in issues.items() if "fail.oracle.v1" in v},
            {f"1:{n}" for n in [2, 3, 4, 7, 8, 9, 10, 14]},
        )
        self.assertEqual(issues["1:12"], {"unknown.oracle.v1": None})
        self.assertNotIn("1:15", issues)

    def test_count_rows_once_across_checks_and_bind_review_content(self):
        a = {"prompt": "p", "answer": "a", "scored_tokens": 7}
        b = {"prompt": "q", "answer": "b", "scored_tokens": 0}
        self.write("train", [a, b])
        rules = {"first": {"exact": "1"}, "second": {"exact": "2"}, "third": {"status": "unknown"}}
        self.write(
            "checks",
            [
                {"sha256": hashlib.sha256(encode(row)).hexdigest(), "checks": items}
                for row, items in [(a, rules), (b, {})]
            ],
        )
        report = self.scan("--checks", "checks", "--include-text", code=1)
        coverage = report["train"]["reference_coverage"]
        self.assertEqual(coverage["any_fail"], 1)
        self.assertEqual(coverage["any_unknown"], 1)
        self.assertEqual(
            coverage["failed_row_exposure"]["scored_tokens"], {"known_rows": 1, "known_sum": 7}
        )
        first, second = read(self.out / "sample.jsonl")
        self.summarize([decision(dict(first, row=b), "fail")], code=2)
        review = self.summarize([decision(first, "fail"), decision(second, "pass")])
        exposure = review["sample"]["exposure_by_verdict"]
        self.assertEqual(exposure["fail"]["scored_tokens"], {"known_rows": 1, "known_sum": 7})
        self.assertEqual(exposure["pass"]["scored_tokens"], {"known_rows": 1, "known_sum": 0})
        self.assertEqual(exposure["fail"]["stepped_tokens"], {"known_rows": 0, "known_sum": 0})

    def test_evidence_alignment_and_bad_references(self):
        records = [{"prompt": p, "answer": "1"} for p in ("a", "b")]
        self.write("train", records)
        a, b = [
            {"sha256": hashlib.sha256(encode(row)).hexdigest(), "checks": {}} for row in records
        ]
        for i, items in enumerate(
            ([b, a], [a], [a, b, b], [a, dict(b, checks={"math": {"number": "1/0"}})])
        ):
            self.write("checks", items)
            self.cli("scan", "train", "--checks", "checks", "--out", str(i), code=2)
            self.assertFalse((self.root / str(i) / "report.json").exists())

    def test_unavailable_text_target_is_unknown(self):
        action = {
            "messages": [
                {"role": "user", "content": "Request weather"},
                {"role": "assistant", "tool_calls": [{"id": "c"}]},
            ]
        }
        self.write("train", [action])
        self.write(
            "checks",
            [
                {
                    "sha256": hashlib.sha256(encode(action)).hexdigest(),
                    "checks": {"ref": {"exact": "sunny"}, "schema": {"json": 0}},
                }
            ],
        )
        report = self.scan("--checks", "checks")
        self.assertEqual(report["train"]["reference_checks"]["ref"]["unknown"], 1)
        self.assertEqual(report["train"]["reference_checks"]["schema"]["unknown"], 1)
        self.assertEqual(report["train"]["reference_coverage"]["any_pass_or_fail"], 0)

    def test_corrupt_gzip_and_malformed_records(self):
        (self.root / "partial.gz").write_bytes(gzip.compress(encode({"prompt": "test"}))[:-3])
        self.write("train", [{"prompt": "p", "answer": "a"}])
        self.cli("scan", "train", "--heldout", "partial.gz", "--out", "broken", code=2)
        self.assertFalse((self.root / "broken/report.json").exists())
        self.write(
            "train",
            [
                {"instruction": "problem", "answer": "bad"},
                {"prompt": "p", "output": "ambiguous", "answer": "a"},
                {"messages": [{"role": "user", "content": "something"}], "input": "missing"},
            ],
        )
        report = self.scan(code=1)
        self.assertEqual(report["inputs"][0]["invalid"], 3)
        self.assertIsNone(self.summarize([], code=1)["estimate_for_readable_train_rows"])

    def test_replay_and_manifest(self):
        self.write("train", [{"prompt": str(i), "answer": str(i)} for i in range(50)])
        self.write("dev", [{"prompt": "other"}])
        r = self.scan("--heldout", "dev", "--per-stratum", "3")
        self.assertEqual(
            r,
            self.scan(
                "--heldout", "dev", "--per-stratum", "3", "--expect", "run/report.json", out="same"
            ),
        )
        self.assertEqual(read(self.out / "sample.jsonl"), read(self.root / "same/sample.jsonl"))
        self.cli("scan", "train", "--out", "run", code=2)
        self.cli("scan", "train", "--out", "missing", "--expect", "run/report.json", code=2)
        self.write("dev", [{"prompt": "changed"}])
        self.cli(
            "scan",
            "train",
            "--heldout",
            "dev",
            "--out",
            "changed",
            "--expect",
            "run/report.json",
            code=2,
        )
        self.write("train", [])
        self.cli("scan", "train", "--out", "empty", code=2)
        self.assertEqual(json.loads((self.out / "report.json").read_bytes()), r)

    def test_weighted_estimate_keeps_investigations_separate(self):
        self.write(
            "train",
            [
                {
                    "source": "big" if i < 90 else "small",
                    "scored_tokens": 1 if i < 90 else 9,
                    "prompt": str(i),
                    "answer": "repeated line\n" * 3,
                }
                for i in range(100)
            ],
        )
        self.write("dev", [{"prompt": "heldout private content"}])
        self.scan("--heldout", "dev", "--per-stratum", "5", "--examples", "3", "--include-text")
        sample = read(self.out / "sample.jsonl")
        risk = read(self.out / "targeted.jsonl")
        self.assertEqual((len(sample), len(risk)), (10, 3))
        self.assertEqual(len({item["ref"] for item in sample + risk}), 13)
        self.assertTrue(all(item["ref"].startswith("1:") for item in sample + risk))
        self.assertNotIn("heldout private content", (self.out / "sample.jsonl").read_text())
        labels = [
            decision(item, "fail" if item["row"]["source"] == "small" else "pass")
            for item in sample
        ]
        result = self.summarize(labels + [decision(item, "fail") for item in risk])
        self.assertEqual(result["targeted_only"]["fail"], 3)
        self.assertEqual(result["sample"]["fail"], 5)
        comparison = json.loads(self.review("compare", "run/report.json", "reviews").stdout)
        self.assertEqual(comparison["sample"]["by_verdict"]["fail"]["no_flags"], 0)
        self.assertEqual(comparison["targeted_only"]["by_verdict"]["fail"]["no_checks"], 3)
        estimate = result["estimate_for_readable_train_rows"]
        self.assertAlmostEqual(estimate["defect_rate"], 0.10)
        # Ten long rows carry as much supervision as the other ninety.
        self.assertEqual(
            result["estimated_token_share_on_failed_rows"]["scored_tokens"], [0.5, 0.5]
        )
        radius = math.sqrt(math.log(40) * (0.9**2 + 0.1**2) / 10)
        self.assertAlmostEqual(estimate["confidence_95"][0], 5 / 100)
        self.assertAlmostEqual(estimate["confidence_95"][1], 0.1 + radius)
        self.assertEqual(estimate, self.summarize(labels)["estimate_for_readable_train_rows"])

    def test_exposure_uses_each_reviewed_length_and_handles_unknowns(self):
        self.write(
            "train",
            [
                {"prompt": "A", "answer": "no", "scored_tokens": 2, "stepped_tokens": 2},
                {"prompt": "B", "answer": "yes", "scored_tokens": 7, "stepped_tokens": 0},
                {"prompt": "C", "answer": "maybe", "scored_tokens": 1},
            ],
        )
        self.scan("--include-text")
        by_prompt = {r["row"]["prompt"]: r for r in read(self.out / "sample.jsonl")}
        labels = [decision(by_prompt["A"], "pass"), decision(by_prompt["B"], "fail")]
        partial = self.summarize(labels, code=1)
        self.assertIsNone(partial["estimated_token_share_on_failed_rows"]["scored_tokens"])
        result = self.summarize(labels + [decision(by_prompt["C"], "uncertain")], code=1)
        shares = result["estimated_token_share_on_failed_rows"]
        self.assertEqual(shares["scored_tokens"], [0.7, 0.8])
        self.assertIsNone(shares["stepped_tokens"])

    def test_review_gaps_and_corruption(self):
        self.write("train", [{"prompt": str(i), "answer": "a"} for i in range(4)])
        self.scan()
        a, b, c, d = read(self.out / "sample.jsonl")
        summary = self.summarize(
            [
                decision(a, "fail"),
                decision(b, "pass"),
                decision(c, "uncertain", "missing_evidence"),
            ],
            code=1,
        )
        self.assertEqual(summary["sample"]["pending"], 1)
        self.assertEqual(summary["sample"]["uncertain"], 1)
        estimate = summary["estimate_for_readable_train_rows"]
        self.assertIsNone(estimate["defect_rate"])
        self.assertEqual(estimate["confidence_95"], [0.25, 0.75])
        self.assertEqual(estimate["unresolved_range"], [0.25, 0.75])
        valid = decision(a, "pass")
        for bad in (
            [valid, valid],
            [dict(valid, audit_id="other")],
            [dict(valid, ref="1:5")],
            [dict(valid, verdict="maybe")],
            [dict(valid, evidence="")],
            [dict(valid, verdict="fail")],
        ):
            self.summarize(bad, code=2)
        report = json.loads((self.out / "report.json").read_bytes())
        report["strata"][0]["sample"].remove(d["ref"])
        (self.out / "report.json").write_bytes(encode(report))
        self.summarize([valid], code=2)

    def test_pending_batches_and_review_reuse(self):
        self.write(
            "train", [{"prompt": str(i), "answer": "private", "source": "a"} for i in range(4)]
        )
        old = self.scan("--include-text")
        self.review("batch", "run/report.json", "--limit", "1", "--include-text", "--out", "first")
        (first,) = read(self.root / "first")
        self.assertEqual(first["row"]["answer"], "private")
        self.write("submitted", [decision(first, "fail")])
        self.review("collect", "run/report.json", "submitted", "--out", "ledger")
        self.assertNotIn("row", read(self.root / "ledger")[0])
        self.assertEqual((self.root / "ledger").stat().st_mode & 0o077, 0)
        self.review(
            "batch", "run/report.json", "--completed", "ledger", "--source", "a", "--out", "rest"
        )
        rest = read(self.root / "rest")
        self.assertEqual(len(rest), 3)
        self.assertNotIn(first["ref"], [x["ref"] for x in rest])
        self.assertNotIn("row", rest[0])
        self.review("collect", "run/report.json", "submitted", "--out", "ledger", code=2)
        self.review("collect", "run/report.json", "submitted", "ledger", "--out", "dup", code=2)
        self.assertFalse((self.root / "dup").exists())

        rerun = self.scan("--include-text", "--label", "new checks", out="again")
        self.review("collect", "again/report.json", "ledger", "--out", "bare", code=2)
        self.review(
            "collect",
            "again/report.json",
            "ledger",
            "--previous-report",
            "run/report.json",
            "--out",
            "carried",
        )
        (carried,) = read(self.root / "carried")
        self.assertEqual(carried["audit_id"], rerun["audit_id"])
        self.assertEqual(carried["source_audit_id"], old["audit_id"])
        self.assertEqual(carried["verdict"], "fail")
        for changed, opts in [
            ("no-text", []),
            ("changed-seed", ["--include-text", "--seed", "19"]),
        ]:
            self.scan(*opts, out=changed)
            self.review(
                "collect",
                changed + "/report.json",
                "ledger",
                "--previous-report",
                "run/report.json",
                "--out",
                "wrong",
                code=2,
            )
        self.write(
            "train", [{"prompt": str(i), "answer": "other", "source": "a"} for i in range(4)]
        )
        self.scan("--include-text", out="changed")
        self.review(
            "collect",
            "changed/report.json",
            "ledger",
            "--previous-report",
            "run/report.json",
            "--out",
            "wrong",
            code=2,
        )
        self.assertFalse((self.root / "wrong").exists())

    def test_review_helper_rejects_changed_copies(self):
        row = {"prompt": "p", "answer": "original"}
        self.write("train", [row, row])
        self.scan("--include-text", "--per-stratum", "1")
        self.review("batch", "run/report.json", "--targeted", "--out", "targeted")
        (extra,) = read(self.root / "targeted")
        self.review("batch", "run/report.json", "--refs", extra["ref"], "--out", "foreign", code=2)
        (entry,) = read(self.out / "sample.jsonl")
        entry["row"]["answer"] = "corrupt"
        self.write("run/sample.jsonl", [entry])
        self.review("batch", "run/report.json", "--include-text", "--out", "corrupt", code=2)
        self.assertFalse((self.root / "corrupt").exists())

    def test_compare_partial_checks_with_whole_review(self):
        rows = [
            {"prompt": "p", "answer": "right final with a bad derivation"},
            {"prompt": "q", "answer": "unsupported assertion"},
            {"prompt": "r", "answer": "3"},
            {"prompt": "s", "answer": "unresolved"},
            {"not_a_task": "invalid"},
        ]
        self.write("train", rows)
        rules = [
            {"final": {"status": "pass"}},
            {},
            {"sum": {"number": "4"}, "units": {"status": "unknown"}},
            {},
            {},
        ]
        checks = [
            {"sha256": hashlib.sha256(encode(r)).hexdigest(), "checks": c}
            for r, c in zip(rows, rules, strict=True)
        ]
        self.write("checks", checks)
        self.scan("--checks", "checks", code=1)
        forms = read(self.out / "sample.jsonl")
        self.write("ledger", [decision(item, "fail") for item in forms[:3]])
        args = ("compare", "run/report.json", "ledger")
        self.review(*args, code=2)
        comparison = json.loads(self.review(*args, "--checks", "checks").stdout)
        counts = comparison["sample"]["by_verdict"]
        self.assertEqual(counts["pending"]["rows"], 1)
        self.assertEqual(
            counts["fail"],
            {
                "rows": 3,
                "no_flags": 2,
                "no_checks": 1,
                "all_applied_checks_pass": 1,
                "any_failed_check": 1,
                "any_unknown_check": 1,
            },
        )
        self.assertCountEqual(comparison["sample"]["unflagged_failures"], ["1:1", "1:2"])
        self.assertEqual(comparison["targeted_only"]["by_verdict"], {})
        self.write("tampered", [*checks[:-1], dict(checks[-1], sha256="wrong")])
        self.review(*args, "--checks", "tampered", code=2)
        findings = self.out / "findings.jsonl"
        raw = findings.read_bytes()
        findings.write_bytes(raw + raw)
        self.review(*args, "--checks", "checks", code=2)
        findings.write_bytes(b"")
        self.review(*args, "--checks", "checks", code=2)

    def test_inspect_verifies_whole_shard_outside_the_draw(self):
        rows = [{"prompt": "p", "answer": "a"}, {"prompt": "another", "answer": "b"}]
        self.write("train", rows)
        self.write("held.jsonl.gz", [{"prompt": "p"}])
        report = self.scan("--heldout", "held.jsonl.gz", "--per-stratum", "0", "--examples", "0")
        self.assertEqual(report["review_rows"], {})
        cmd = ("inspect", self.out / "report.json")
        self.review(*cmd, "train", "--refs", "1:2", "1:1", "--out", "records")
        out = read(self.root / "records")
        self.assertEqual([x["row"] for x in out], rows)
        self.assertEqual({x["audit_id"] for x in out}, {report["audit_id"]})
        self.assertEqual({x["role"] for x in out}, {"train"})
        self.review(*cmd, "held.jsonl.gz", "--refs", "2:1", "--out", "peer")
        self.assertEqual(read(self.root / "peer")[0]["role"], "heldout")
        for refs in (["1:1", "2:1"], ["1:1", "1:1"], ["1:3"], ["0:1"], ["3:1"], ["1:a"], ["2:1"]):
            self.review(*cmd, "train", "--refs", *refs, "--out", "rejected", code=2)
            self.assertFalse((self.root / "rejected").exists())
        self.write("train", [rows[0], dict(rows[1], answer="changed")])
        self.review(*cmd, "train", "--refs", "1:1", "--out", "rejected", code=2)
        self.assertFalse((self.root / "rejected").exists())

    def test_no_sample_no_estimate(self):
        self.write("train", [{"prompt": "test", "answer": "ok"}])
        self.scan("--per-stratum", "0")
        self.assertIsNone(self.summarize([], code=1)["estimate_for_readable_train_rows"])


if __name__ == "__main__":
    unittest.main()
