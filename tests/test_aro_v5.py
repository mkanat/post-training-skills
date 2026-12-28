"""Optional ARO adapter and span matcher tests. Normal runs need no training data."""

from __future__ import annotations

import ast
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/sft-review/scripts"
sys.path.insert(0, str(SCRIPTS))
from aro_v5 import bundle, evidence, if_patterns, oracles, overlap, patterns  # noqa: E402
from compare_builds import compare  # noqa: E402


class BundleTest(unittest.TestCase):
    def test_panel_code_match_ignores_prose_but_preserves_the_program(self):
        code = (
            "```python\ndef bill(quantity):\n    unit_price_in_cents = 2500\n"
            "    return unit_price_in_cents * quantity\n```"
        )
        panel = [
            {"role": "assistant", "content": f"The cost in cents is\n{code}\nPay on delivery."}
        ]
        index = set(overlap.turn_keys(panel))
        self.assertEqual(
            overlap.panel_hits(index, [{"role": "assistant", "content": code}]),
            ["capability_code"],
        )
        self.assertEqual(
            overlap.panel_hits(
                index, [{"role": "assistant", "content": code.replace("2500", "250")}]
            ),
            [],
        )

    def test_pinned_turns_and_receipt_coverage(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "b01_eval"
            held = root / "views/held"
            raw.mkdir()
            held.mkdir(parents=True)
            request = "Please check the blue part in the catalogue."
            cue = " Think carefully inside a think block before giving your final answer."
            answer = "The blue part has been discontinued. It can be replaced with the current model at no extra charge."
            thought = "Check all inventory entries and their archived prices before choosing a replacement."
            caller = {"id": "first", "name": "lookup", "arguments": {"n": 4, "id": "part"}}
            views = [
                {
                    "messages": [
                        {"role": "user", "content": request},
                        {"role": "assistant", "content": "", "tool_calls": [caller]},
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": answer, "reasoning": thought},
                    ]
                },
            ]
            result = {"inputs": {}, "artifacts": {}}
            pins = {}
            for name, view in zip(bundle.PANEL_FILES, views, strict=True):
                (raw / name).write_bytes(bundle.pack({"split": name}))
                (held / name).write_bytes(bundle.pack(view))
                pins[name] = bundle.sha(raw / name)
                result["inputs"][f"b01_eval/{name}"] = {"sha256": pins[name]}
                result["artifacts"][f"views/held/{name}"] = {"sha256": bundle.sha(held / name)}
            summary = {"capability_panel_sha256": pins}
            coverage = {"checked_sft_records": 7, "hits": 0}
            receipt = {"public_contamination": summary, "decoded_shard_public_clearance": coverage}
            self.assertEqual(bundle.verify_panel_pins(receipt, root, 7), pins)
            self.assertEqual(bundle.verify_panel_pins({"public_contamination": {}}, root, 7), {})
            with self.assertRaisesRegex(ValueError, "clearance"):
                bundle.verify_panel_pins(receipt, root, 8)
            index = overlap.panel_index(held, pins, result=result)
            self.assertEqual(
                overlap.panel_hits(index, [{"role": "assistant", "reasoning": thought}]),
                ["capability_assistant"],
            )
            self.assertEqual(
                overlap.panel_hits(
                    index,
                    [
                        {"role": "user", "content": request.upper() + cue},
                        {
                            "role": "assistant",
                            "content": answer.lower(),
                            "reasoning": thought,
                            "tool_calls": [dict(caller, id="second")],
                        },
                    ],
                ),
                ["capability_assistant", "capability_tool_call", "capability_user"],
            )
            self.assertEqual(
                overlap.panel_hits(
                    index,
                    [
                        {"role": "user", "content": "Hi"},
                        {
                            "role": "assistant",
                            "tool_calls": [dict(caller, arguments={"n": 4, "id": "other"})],
                        },
                    ],
                ),
                [],
            )
            name = bundle.PANEL_FILES[0]
            with self.assertRaisesRegex(ValueError, "different raw panel"):
                overlap.panel_index(held, {**pins, name: "f" * 64}, result=result)
            (held / name).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "changed decoded panel"):
                overlap.panel_index(held, pins, result=result)
            (raw / name).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "capability panel"):
                bundle.verify_panel_pins(receipt, root, 7)

    def test_equal_size_rebuild_can_change_masks_and_repeat_different_records(self):
        with tempfile.TemporaryDirectory() as work:

            def write_release(name, ids, mask):
                root = Path(work) / name
                shard = root / "sft_L2048"
                shard.mkdir(parents=True)
                (root / "eval_exclusions.json").write_bytes(b"{}")
                (shard / "mask.bin").write_bytes(mask)
                (shard / "ids.bin").write_bytes(bytes(range(6)))
                (shard / "meta.jsonl").write_bytes(bundle.pack({"record_ids": ids}))
                bucket = {p.stem + "_sha256": bundle.sha(p) for p in shard.iterdir()}
                identity = {"build_id": name, "seed": 42, "tokenizer_sha256": "same"}
                manifest = {**identity, "buckets": {"2048": bucket}}
                receipt = {
                    **identity,
                    "manifest_digest": bundle.stable(manifest),
                    "data_config_sha256": "recipe",
                    "scheduled_prefix": {},
                    "source_revisions": {},
                }
                bundle.save(root / "manifest.json", manifest)
                bundle.save(root / "build_receipt.json", receipt)
                bundle.save(
                    root / "COMPLETE.json",
                    {
                        "build_id": name,
                        "manifest_sha256": bundle.sha(root / "manifest.json"),
                        "build_receipt_sha256": bundle.sha(root / "build_receipt.json"),
                    },
                )
                return root

            first = write_release("first", ["a", "a", "b"], b"\x05")
            second = write_release("second", ["a", "b", "b"], b"\x03")
            diff = compare(first, second)
            self.assertEqual(diff["changed"], ["mask", "metadata"])
            self.assertEqual(diff["removed"]["examples"], [("a", 1)])
            self.assertEqual(diff["added"]["examples"], [("b", 1)])
            (second / "sft_L2048/mask.bin").write_bytes(b"\x05")
            with self.assertRaisesRegex(ValueError, "mask"):
                compare(first, second)

    def test_test_counts_must_match_the_actual_roster(self):
        counts = {"s": 3}
        tokens = {"s": 17}
        self.assertEqual(bundle.test_coverage({}, counts, tokens), {})
        entry = {"tested_rows": 3, "accepted": 3, "tested_scored_tokens": 17, "scored_tokens": 17}
        receipt = {"quarantine": {"s": entry}}
        self.assertEqual(bundle.test_coverage(receipt, counts, tokens)["s"]["rows"], 3)
        for bad_counts, bad_tokens in (({"s": 2}, tokens), (counts, {"s": 18})):
            with self.assertRaisesRegex(ValueError, "test coverage"):
                bundle.test_coverage(receipt, bad_counts, bad_tokens)
        del entry["tested_rows"]
        with self.assertRaisesRegex(ValueError, "test coverage"):
            bundle.test_coverage(receipt, counts, tokens)

    def test_prompt_test_coverage_and_duplicate_bounds(self):
        stats = {
            "tested_rows": 5,
            "accepted": 5,
            "tested_scored_tokens": 20,
            "scored_tokens": 20,
            "prompt_tested_rows": 2,
            "prompt_assertions": 4,
            "distinct_solutions": 3,
            "max_solution_repeats": 2,
        }

        def check(**updates):
            receipt = {"quarantine": {"s": {**stats, **updates}}}
            return bundle.test_coverage(receipt, {"s": 5}, {"s": 20})["s"]

        self.assertEqual(check()["distinct_solutions"], 3)
        for bad in (
            {"prompt_tested_rows": 0},
            {"prompt_assertions": 1},
            {"prompt_tested_rows": True},
            {"distinct_solutions": 2},
            {"max_solution_repeats": 4},
        ):
            with self.assertRaises(ValueError):
                check(**bad)

    def test_schedule_is_a_prefix(self):
        meta = [
            {
                "record_ids": [i],
                "sources": ["s"],
                "domains": ["d"],
                "record_scored_tokens": [i],
                "scored_tokens": i,
                "used_positions": 10,
            }
            for i in (1, 2, 3)
        ]
        manifest = {
            "buckets": {"2048": {"scored_tokens": 6, "num_windows": 3, "used_positions": 30}},
            "total_records": 3,
            "domain_scored_tokens": {"d": 6},
            "scored_tokens_by_source": {"s": 6},
        }
        plan = {
            "total_steps": 2,
            "total_packed_positions": 4096,
            "update_scored_tokens": [1, 2],
            "domain_scored_tokens": {"d": 3},
            "source_scored_tokens": {"s": 3},
            "total_scored_tokens": 3,
        }
        receipt = {"scheduled_prefix": plan, "sft_scored_tokens_actual": 6}
        summary = bundle.reconcile(meta, manifest, receipt)
        self.assertEqual(summary["scheduled_records"], 2)
        self.assertEqual(summary["total_scored"], 6)
        self.assertEqual(summary["scheduled_scored"], 3)
        plan["update_scored_tokens"] = [2, 1]
        with self.assertRaisesRegex(ValueError, "per-update"):
            bundle.reconcile(meta, manifest, receipt)

    def test_panel_ends_at_first_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = bundle.Bundle(root, root)
            basic = [1, 51, 88, 2, 80, 1, 52, 10, 99, 11, 2]
            full = [*basic, 80, 1, 53, 81, 2, 80, 1, 52, 93, 2]
            (root / "sft_L2048").mkdir()
            bundle.save(root / "manifest.json", {"assistant_header_ids": [1, 52]})
            meta = {"record_scored_tokens": [6]}
            (b.shard / "meta.jsonl").write_bytes(bundle.pack(meta))
            (b.shard / "ids.bin").write_bytes(
                struct.pack("<2049H", 0, *full, 0, *[3] * (2047 - len(full)))
            )
            doc = {
                "body_ids": basic,
                "source": "sim",
                "kind": "call",
                "assistant_payload_mask": [0] * 8 + [1, 0, 0],
            }
            other = dict(doc, body_ids=[*basic[:-3], 97, 11, 2])
            fn = "dev_capability.jsonl"
            (root / fn).write_bytes(bundle.pack(doc) + bundle.pack(other))
            stats = overlap.compare(
                b,
                [{"shard": 2, "path": fn}],
                {"scheduled_windows": 1, "total_records": 1},
                root,
                2048,
            )
            self.assertIsNotNone(stats)
            if stats is None:
                self.fail("missing result")
            self.assertEqual(stats["held"]["dev_capability"]["prefix"], 2)
            self.assertEqual(stats["held"]["dev_capability"]["final_target"], 1)
            self.assertNotIn("full", stats["held"]["dev_capability"])
            self.assertEqual(stats["panels"]["dev_capability"]["sim.call.final_target.tokens"], 1)


@unittest.skipUnless(
    shutil.which("c++") and sys.byteorder == "little", "C++20 and little-endian host needed"
)
class SpanTest(unittest.TestCase):
    def test_all_offsets_against_independent_longest_substring(self):
        rng = random.Random(17)

        def noise(n):
            return [rng.randrange(32, 4096) for _ in range(n)]

        fields = {}
        records = []
        for offset in range(16):
            for size in (47, 48, 49, 80):
                # Put the match at every offset from an anchor and at both edges.
                body = noise(size)
                fields[2, len(fields) + 1, 1] = [99] * offset + body
                records.append([98] * (15 - offset) + body)
        fields[3, 1, 1] = [50] * 87
        fields[3, 1, 2] = [50] * 99
        records.extend([[50] * 92, noise(47), noise(48)])
        # A matching span split across an EOD must never count.
        fields[5, 1, 0] = records[-2][-30:] + records[-1][:30]
        expected_train = {}
        expected_held = {}
        for n, record in enumerate(records, 1):
            for (shard, item, _), field in fields.items():
                size = (
                    SequenceMatcher(None, record, field, autojunk=False).find_longest_match().size
                )
                if size >= 48:
                    expected_train[n, shard] = max(size, expected_train.get((n, shard), 0))
                    expected_held[shard, item] = max(size, expected_held.get((shard, item), 0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "spans"
            subprocess.run(
                [
                    "c++",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    SCRIPTS / "aro_v5/spans.cpp",
                    "-o",
                    binary,
                ],
                check=True,
            )
            packed = [0]
            with (root / "ids").open("wb") as raw:

                def flush():
                    raw.write(struct.pack("<2049H", *packed, *[3] * (2049 - len(packed))))

                for record in records:
                    if len(packed) + len(record) + 1 > 2049:
                        flush()
                        packed = [0]
                    packed.extend([*record, 0])
                flush()
            with (root / "eval").open("wb") as raw:
                for key, body in fields.items():
                    raw.write(struct.pack(f"<IIII{len(body)}H", *key, len(body), *body))
            cmd = [binary, root / "eval", root / "ids", root / "train", root / "held"]
            subprocess.run(cmd, check=True, capture_output=True)
            for kind, expected in [("train", expected_train), ("held", expected_held)]:
                actual = {}
                for n, s, h, k, i, j, length in overlap.read_hits(root / kind):
                    key = (n, s) if kind == "train" else (s, h)
                    self.assertNotIn(key, actual)
                    actual[key] = length
                    self.assertEqual(
                        records[n - 1][i : i + length], fields[s, h, k][j : j + length]
                    )
                self.assertEqual(actual, expected)
            with (root / "eval").open("ab") as bad:
                bad.write(b"?")
            self.assertEqual(subprocess.run(cmd, capture_output=True, check=False).returncode, 2)


def pair(prompt, answer, source="local_math", domain="math"):
    return {
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "source": source,
        "domain": domain,
        "window": 0,
        "index": 0,
        "scored_tokens": 4,
    }


class OracleTest(unittest.TestCase):
    def test_arithmetic(self):
        for prompt, expected in [
            (r"Compute 64 * 3 - 9. Write the final answer inside \boxed{...}.", "183"),
            ("Compute 64 * 3 - 9. Then halve the result.", None),
            ("Compute 2 + (3.", None),
            ("Is -7 <= -9? Answer true or false", "false"),
            ("Express 1/2 + 2/4 as a reduced fraction or integer.", "1"),
            ("Solve for x: 3x - 2 = -17.", "-5"),
            ("Compute -44 - (-9).", "-35"),
            ("What is the remainder when 98 is divided by 6?", "2"),
            ("Find an answer.", None),
        ]:
            self.assertEqual(oracles.independent_math(prompt), expected)
        self.assertEqual(
            oracles.word_problem(
                "A store has 4 boxes with 6 things each. It sells 8 things. How many remain?"
            ),
            16,
        )
        self.assertEqual(
            oracles.word_problem(
                "Mia buys 2 snacks at $2.45 each and 3 drinks at $0.80 each, and pays with $10.00. How many cents in change?"
            ),
            270,
        )
        self.assertEqual(oracles.prime_sum(2, 10), 17)
        self.assertEqual(oracles.prime_sum(1, 2), 2)
        for answer, ok in [(r"\boxed{12}", True), (r"\boxed{1/2}", False), (r"\boxed{9}", False)]:
            checks, _ = evidence.assess(pair("Compute 4 * 3.", answer))
            self.assertIs(checks["math.box.v1"], ok)
        checks, _ = evidence.assess(pair("Explain.", r"\boxed{4}"))
        self.assertIsNone(checks["math.box.v1"])

    def test_grounding_and_evidence_sets(self):
        q = (
            "[DOC-1] Project A is assigned to lead B C at hub D.\n"
            "[DOC-2] Hub D authorized 4 units for Project A.\n"
            "[DOC-3] Current unit cost for Project A at hub D is 7 credits.\n"
            "Using only the active records above, compute the total credit cost (units * unit cost) for Project A led by B C at hub D. Reply with JSON"
        )
        answer = '{"answer":28,"evidence_ids":["DOC-3","DOC-1","DOC-2"]}'
        self.assertTrue(oracles.grounded(q, answer))
        self.assertFalse(oracles.grounded(q, answer.replace("28", "29")))
        self.assertFalse(oracles.grounded(q, answer.replace("DOC-1", "DOC-4")))
        self.assertTrue(
            oracles.grounded(
                q.replace("cost for Project A at hub D", "cost for Project A at hub E"),
                '{"answer":"INSUFFICIENT_EVIDENCE","evidence_ids":[]}',
            )
        )

    def test_whole_word_and_patterns(self):
        once = 'Use the word "check" at least once.'
        self.assertFalse(if_patterns.rules(once, "Checklist")["if.word_count.v1"])
        self.assertTrue(if_patterns.rules(once, "Check here.")["if.word_count.v1"])
        self.assertFalse(
            if_patterns.rules('Be sure to mention "cat".', "[cat_food]")["if.include.v1"]
        )
        for template in (
            "Do not include the words",
            "Avoid using the forbidden words",
            "Make sure none of these words appear:",
        ):
            self.assertFalse(if_patterns.rules(f'{template} "cat".', "A cat.")["if.exclude.v1"])
        q = 'Use the word "door" at least 2 times.'
        self.assertFalse(if_patterns.rules(q, "Door. Outdoor.")["if.word_count.v1"])
        self.assertTrue(if_patterns.rules(q, "Door. DOOR!")["if.word_count.v1"])
        self.assertFalse(
            if_patterns.rules(q + ' Use the word "floor" at least 2 times.', "Door. Floor. Floor.")[
                "if.word_count.v1"
            ]
        )
        self.assertFalse(
            if_patterns.rules('Use the word "door" less than 2 times.', "door. DOOR!")[
                "if.word_count.v1"
            ]
        )
        self.assertFalse(
            if_patterns.rules('Include the keywords "word", "some".', "word SOMEWHERE")[
                "if.include.v1"
            ]
        )
        self.assertFalse(
            if_patterns.rules(
                'Do not use any of the forbidden words "one", "two".', "Lone one TWO"
            )["if.exclude.v1"]
        )
        self.assertTrue(
            if_patterns.rules('Ensure the letter "c" appears at least 2 times.', "Cactus")[
                "if.letter_count.v1"
            ]
        )
        self.assertEqual(if_patterns.rules("General essay", "none"), {})
        self.assertFalse(patterns.has_word(patterns.BROAD, "The IT manager presented a report."))
        self.assertTrue(patterns.has_word(patterns.PRONOUN, "They asked for a report."))
        self.assertFalse(patterns.has_word(patterns.PRONOUN, "The theme was life."))
        self.assertTrue(patterns.has_word(patterns.BROAD, "It was requested."))
        self.assertFalse(
            patterns.AGGREGATE.search("SELECT SUM(" + chr(96) + "Units" + chr(96) + ") FROM T")
        )
        self.assertTrue(
            patterns.AGGREGATE.search("SELECT SUM " + chr(96) + "Units" + chr(96) + " FROM T")
        )
        self.assertEqual(list(patterns.counts_shape([True, {"num": [12, 34]}, 1.5])), [12, 34, 1.5])
        self.assertEqual(len(patterns.BOUNDARY.findall("A is true. B is here? C is away. Now.")), 3)

    def test_instruction_context(self):
        def issues(prompt, answer):
            return set(patterns.instruction_context(prompt, answer))

        self.assertEqual(
            issues("For spring opening", "Prepare in December."), {"if.season_conflict"}
        )
        self.assertEqual(issues("For midsummer", "Check oven spring."), set())
        self.assertEqual(issues("For midwinter", "Plan for winter."), set())
        self.assertEqual(
            issues("Setup", "Polishing tarnished frets with fine masking tape."),
            {"if.tape_as_polish"},
        )
        prompt = 'Paragraph 2 must start with the word "Notably".'
        self.assertEqual(issues(prompt, "One.\n\nNotably two."), {"if.missing_opener_comma"})
        self.assertEqual(issues(prompt, "One.\n\nNotably, two."), set())

    def test_code_is_inert(self):
        q = (
            "Write a Python function "
            + chr(96)
            + "solve(nums: list[int]) -> int"
            + chr(96)
            + " returning the sum of elements x with -1 <= x < 4."
        )
        sol = "def solve(nums: list[int]) -> int:\n    return sum(x for x in nums if -1 <= x < 4)"
        self.assertTrue(oracles.simple_code(q, ast.parse(sol)))
        self.assertIsNone(oracles.simple_code(q, ast.parse(sol.replace("<=", "<"))))
        self.assertIsNone(oracles.simple_code(q, ast.parse("raise AssertionError()\n" + sol)))
        for code, ok in [("if :", False), ("raise AssertionError()", True)]:
            text = chr(96) * 3 + "python\n" + code + "\n" + chr(96) * 3
            checks, _ = evidence.assess(pair("Write code", text, "opencodeinstruct", "code"))
            self.assertIs(checks["python.parse.v1"], ok)

    def test_tool_binding_and_budget(self):
        m: list[dict[str, Any]] = [
            {},
            {"content": "Order 2 units of SKU-1. Our total budget limit is 15 credits."},
        ]

        def call(name, args, observation):
            key = str(len(m))
            m.extend(
                [
                    {"tool_calls": [{"name": name, "id": key, "arguments": args}]},
                    {"name": name, "tool_call_id": key, "content": json.dumps(observation)},
                ]
            )

        call(
            "lookup_inventory",
            {"sku": "SKU-1"},
            {"sku": "SKU-1", "stock": 2, "unit_price": 5, "primary_warehouse": "A"},
        )
        call(
            "check_warehouse",
            {"warehouse": "A"},
            {"warehouse": "A", "status": "offline", "next_fallback": "B"},
        )
        call(
            "check_warehouse",
            {"warehouse": "B"},
            {"warehouse": "B", "status": "online", "handling_fee": 2},
        )
        call(
            "quote_shipment",
            {"warehouse": "B", "quantity": 2},
            {"warehouse": "B", "quantity": 2, "shipping_cost": 3, "handling_fee": 2},
        )
        m.append({"content": '{"warehouse":"B","within_budget":true,"total_cost":15}'})
        self.assertTrue(oracles.tools(m))
        m[1]["content"] = m[1]["content"].replace("Order", "We need a quote for")
        self.assertTrue(oracles.tools(m))
        m[1]["content"] = m[1]["content"].replace("15", "14")
        self.assertFalse(oracles.tools(m))
        m[1]["content"] = m[1]["content"].replace("14", "15")
        m[3]["tool_call_id"] = "mismatch"
        self.assertFalse(oracles.tools(m))

    def test_byte_binding_and_frozen_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = bundle.Bundle(root, root)
            bundle.save(root / "eval_exclusions.json", {"fingerprints": [evidence.norm("LOOK")]})
            train = root / "train"
            record = pair("Look", "Okay", "other", "chat")
            for text in ("look", "OKAY", "Look   Okay"):
                self.assertTrue(evidence.exclusion(record["messages"], {evidence.norm(text)}))
            self.assertTrue(evidence.exclusion(record["messages"], {bundle.digest(b"user:Look")}))
            self.assertFalse(evidence.exclusion(record["messages"], {evidence.norm("elsewhere")}))
            train.write_bytes(
                bundle.pack(record) + bundle.pack(pair("Compute 2 + 3.", r"\boxed{6}"))
            )
            result, _ = evidence.build(
                b, train, root, {"scheduled_windows": 1, "total_records": 2}, bundle.sha(train)
            )
            self.assertEqual(result["probes"]["frozen_exclusion"]["rows"], 1)
            self.assertEqual(result["checks"]["math.box.v1"], {"fail": 1})
            checks = list(bundle.rows(root / "checks.jsonl"))
            self.assertEqual(
                checks[0], {"sha256": bundle.digest(bundle.pack(record)), "checks": {}}
            )
            self.assertEqual(checks[1]["checks"]["math.box.v1"]["status"], "fail")


@unittest.skipUnless(
    os.getenv("SFT_V5_BUNDLE"), "opt in with a trusted local SFT_V5_BUNDLE and ARO environment"
)
class PackedFixtureTest(unittest.TestCase):
    def test_repair_replay_with_local_generator_and_parallel_tools(self):
        from collections import Counter

        from aro.data import chat_format as wire
        from aro.data.posttrain_tasks import make_compositional_chat
        from aro_v5.decode import export_turn
        from check_aro_repairs import conversation, regenerated

        tool = wire.ToolDeclaration("count", "Count", {"type": "object"})
        calls = tuple(wire.ToolCall(str(i), "count", {"n": i}) for i in range(2))
        responses = tuple(wire.ToolResponse(str(i), "count", {"answer": i}) for i in range(2))
        conv = wire.ChatConversation(
            (
                wire.ChatTurn("system", tools=(tool,)),
                wire.ChatTurn("user", "Count both"),
                wire.ChatTurn("assistant", tool_calls=calls),
                wire.ChatTurn("tool", tool_responses=responses),
                wire.ChatTurn("assistant", "Zero and one", think="Read both results"),
            )
        )
        self.assertEqual(conversation([m for t in conv.turns for m in export_turn(t)]), conv)
        short = wire.ChatConversation(conv.turns[:3], call_only=True)
        self.assertEqual(conversation([m for t in short.turns for m in export_turn(t)]), short)
        task = make_compositional_chat(1036227)
        if task.reference_conversation is None:
            self.fail("missing reference")
        row = {
            "source": "local_chat",
            "id": task.task_id,
            "messages": [m for t in task.reference_conversation.turns for m in export_turn(t)],
        }
        counts = Counter()
        self.assertEqual(regenerated(row, counts), "unchanged")
        self.assertEqual(counts["chat_full_rewrites"], 1)
        self.assertEqual(regenerated({**row, "messages": []}, counts), "regenerated")

    def test_additional_reference_families(self):
        from collections import Counter

        from aro.data import posttrain_tasks as tasks
        from aro_v5.decode import export_turn
        from check_aro_repairs import check_generated_python, regenerated

        counts = Counter()
        programs = []
        for source, task in (
            ("local_code", tasks.make_code(4)),
            ("local_format_chat", tasks.make_format_only_chat(1100316)),
            ("local_code_broad", tasks.make_broad_code(1400588, family=0)),
            ("local_code_broad", tasks.make_broad_code(100, family=14)),
            ("local_code_contract", tasks.make_contract_code(3402502, style="examples")),
        ):
            if task.reference_conversation is None:
                self.fail("missing reference")
            messages = [m for t in task.reference_conversation.turns for m in export_turn(t)]
            row = {"source": source, "id": task.task_id, "messages": messages}
            self.assertEqual(regenerated(row, counts, programs), "unchanged")
            edited = messages[:-1] + [
                {"role": "assistant", "content": "```python\nraise Exception()\n```"}
            ]
            self.assertEqual(
                regenerated({**row, "messages": edited}, counts, programs), "regenerated"
            )
        check_generated_python(programs, counts)
        self.assertEqual(counts["tested_python_rows"], 4)

    def test_incorrect_generated_answer_fails_its_private_examples(self):
        from collections import Counter
        from dataclasses import replace

        from aro.data.chat_format import ChatConversation, ChatTurn
        from aro.data.posttrain_tasks import make_code
        from check_aro_repairs import check_generated_python

        task = make_code(4)
        name = task.private_key["function_name"]
        wrong = ChatTurn("assistant", f"```python\ndef {name}(*args): return object()\n```")
        invalid = replace(
            task, reference_conversation=ChatConversation((*task.prompt_turns, wrong))
        )
        with self.assertRaisesRegex(ValueError, task.task_id):
            check_generated_python([task, invalid], Counter())

    def test_failed_python_call_is_visible_even_after_recovery(self):
        from aro.data.posttrain_tasks import make_python_tool_task
        from aro_v5.decode import export_turn

        for debug in (True, False):
            task = make_python_tool_task(7, include_debug_turn=debug)
            if task.reference_conversation is None:
                self.fail("missing reference")
            messages = [m for t in task.reference_conversation.turns for m in export_turn(t)]
            checks, candidates = evidence.assess(
                {"source": "local_python_tool", "domain": "tools", "messages": messages}
            )
            self.assertTrue(checks["tool.answer.v1"])
            self.assertEqual("tool.failed_action" in candidates, debug)

    def test_first_action_split_trace(self):
        from aro.data.chat_format import ChatConversation, render_training_record
        from aro.data.posttrain_tasks import (
            make_tool_world,
            make_tool_world_reference_conversation,
        )
        from trace_aro_v5 import conversation_decoder, route, trace_pair

        data = bundle.Bundle.locate(Path(os.environ["SFT_V5_BUNDLE"]))
        decoder = conversation_decoder(data)
        world = make_tool_world(41001, tok=decoder.tok)
        full = make_tool_world_reference_conversation(world)
        k = next(i for i, t in enumerate(full.turns) if t.role == "assistant") + 1
        short = ChatConversation(full.turns[:k], call_only=True)
        prefix = list(render_training_record(decoder.tok, short).record.body_ids)
        body = list(render_training_record(decoder.tok, full).record.body_ids)
        result = trace_pair(decoder, prefix, body)
        self.assertTrue(result["held_ends_at_first_call"])
        self.assertTrue(result["train_continues"])
        self.assertEqual(result["held_content_split"], route(short))
        self.assertEqual(result["train_content_split"], route(full))
        self.assertFalse(trace_pair(decoder, body, body)["train_continues"])
        with self.assertRaises(ValueError):
            trace_pair(decoder, [0, *prefix[1:]], body)

    def test_real_reader_and_renderer(self):
        from aro.data.posttrain_data import (
            PostTrainBuildRecipe,
            PostTrainRow,
            build_shards,
            verify_build,
        )
        from aro.data.posttrain_tasks import (
            make_math,
            make_tool_world,
            make_tool_world_reference_conversation,
        )
        from aro_v5 import decode

        data = bundle.Bundle.locate(Path(os.environ["SFT_V5_BUNDLE"]))
        tok = data.tokenizer()
        training = []
        for i in range(120):
            task = make_math(10000 + i, level=1 + i % 3)
            training.append(
                PostTrainRow(
                    task.task_id, task.group_id, "math", "local_math", task.reference_conversation
                )
            )
        for i in range(20):
            world = make_tool_world(41000 + i, tok=tok)
            task = world.to_task()
            training.append(
                PostTrainRow(
                    task.task_id,
                    task.group_id,
                    "tools",
                    "local_tools",
                    make_tool_world_reference_conversation(world),
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = bundle.Bundle(data.data, root / "fixture")
            build_shards(
                training,
                PostTrainBuildRecipe("offline-smoke", buckets=(2048,)),
                tok,
                b.build,
                tokenizer_sha256=data.manifest["tokenizer_sha256"],
                is_fixture=True,
            )
            # This writer fixture has no publication receipt. Still verify hashes and masks.
            m = verify_build(b.build, require_complete=False)
            stats = {
                "total_records": m.total_records,
                "total_scored": sum(m.domain_scored_tokens.values()),
                "total_windows": b.manifest["buckets"]["2048"]["num_windows"],
            }
            target = root / "view.jsonl"
            result = decode.export(b, target, 1, stats)
            self.assertEqual(result["stats"]["rows"], 140)
            self.assertEqual(result["stats"]["with_call"], 20)
            self.assertEqual(
                {row["id"] for row in bundle.rows(target)}, {v.row_id for v in training}
            )
            for row in bundle.rows(target):
                values, _ = evidence.assess(row)
                self.assertTrue(values and all(values.values()), row["id"])
            reader = decode.Reader(b)
            y, mask = reader.batch(0, 1)
            corrupt = bytearray(mask[0].tobytes())
            corrupt[corrupt.index(1)] = 0
            with self.assertRaises(ValueError):
                list(
                    decode.export_window(
                        reader.decoder,
                        0,
                        y[0].tolist(),
                        bytes(corrupt),
                        next(bundle.rows(b.shard / "meta.jsonl")),
                    )
                )


if __name__ == "__main__":
    unittest.main()
