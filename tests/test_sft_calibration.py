"""Exercise the portable blind calibration flow without a training framework."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "skills/sft-review/scripts/calibrate_review.py"


def write(path, values):
    path.write_text("".join(json.dumps(x) + "\n" for x in values), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class BlindCalibrationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.key = self.root / "private.jsonl"
        self.controls = [
            {
                "case": "secret" + str(i),
                "verdict": label,
                "family": f"group{i % 2}",
                "row": {"prompt": f"Item {i}", "completion": "Visible answer"},
            }
            for i, label in enumerate(("fail", "pass", "uncertain", "fail", "pass", "uncertain"))
        ]
        write(self.key, self.controls)

    def invoke(self, action, *args, status=0):
        r = subprocess.run(
            [
                sys.executable,
                "-B",
                "-E",
                "-S",
                str(SCRIPT),
                action,
                str(self.key),
                "--seed",
                "40",
                *args,
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, status, r.stdout + r.stderr)
        return r.stdout

    def ballot(self, name, labels):
        path = self.root / (name + ".jsonl")
        self.invoke("prepare", "--reader", name, "--out", path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("secret", path.read_text())
        self.assertNotIn("group", path.read_text())
        forms = read(path)
        self.assertEqual(len(forms), len(labels))
        answers = []
        for form in forms:
            self.assertIsNone(form["verdict"])
            self.assertEqual(
                set(form), {"audit_id", "ref", "row", "verdict", "category", "evidence"}
            )
            i = int(form["row"]["prompt"].split()[-1])
            vote = labels[i]
            answers.append(
                dict(
                    form,
                    verdict=vote,
                    category=None if vote == "pass" else "issue",
                    evidence=f"Checked item {i}",
                )
            )
        saved = self.root / (name + "-completed.jsonl")
        write(saved, reversed(answers))
        return saved

    def test_shared_misses_and_clean_losses_keep_their_own_denominators(self):
        a = self.ballot("a", ["pass", "fail", "uncertain", "pass", "uncertain", "pass"])
        b = self.ballot("b", ["pass", "fail", "pass", "fail", "pass", "pass"])
        self.assertNotEqual(read(a)[0]["audit_id"], read(b)[0]["audit_id"])
        r = json.loads(self.invoke("score", "--votes", "a", a, "--votes", "b", b))
        result = r["overall"]
        self.assertEqual(result["reference_counts"], {"pass": 2, "fail": 2, "uncertain": 2})
        self.assertEqual(result["reference_by_vote"]["b"]["fail"], {"pass": 1, "fail": 1})
        self.assertEqual(result["defects_accepted"], ["secret0"])
        self.assertEqual(result["ambiguous_accepted"], ["secret5"])
        self.assertEqual(result["clean_withheld"], ["secret1", "secret4"])
        self.assertEqual(
            {x["case"] for x in r["readers"]["a"]["differences"]},
            {"secret0", "secret1", "secret3", "secret4", "secret5"},
        )
        self.assertEqual(result["clean_unanimously_failed"], ["secret1"])
        self.assertEqual(r["families"]["group0"]["clean_withheld"], ["secret4"])
        self.assertFalse(r["families"]["group1"]["defects_accepted"])
        self.assertNotIn("Visible answer", str(r))
        self.assertEqual(set(r["case_votes"]), {c["case"] for c in self.controls})
        self.assertEqual(len({c["row_sha256"] for c in r["case_votes"].values()}), 6)
        self.assertEqual(r["case_votes"]["secret0"]["reference"], "fail")
        self.assertEqual(r["case_votes"]["secret0"]["votes"], {"a": "pass", "b": "pass"})
        self.assertEqual(r["case_votes"]["secret3"]["votes"], {"a": "pass", "b": "fail"})

    def test_exclude_earlier_panels_by_content_even_with_new_ids(self):
        previous = self.root / "old.jsonl"
        old = [dict(c, case="prior" + c["case"]) for c in self.controls[:2]]
        write(previous, old)
        out = self.root / "never-created.jsonl"
        self.invoke("prepare", "--exclude-key", previous, "--reader", "b", "--out", out, status=2)
        self.assertFalse(out.exists())
        a = self.ballot("a", ["pass"] * 6)
        self.invoke("score", "--votes", "a", a, "--exclude-key", previous, status=2)
        write(previous, [dict(c, row=dict(c["row"], prompt=c["case"])) for c in old])
        self.invoke("prepare", "--exclude-key", previous, "--reader", "b", "--out", out)
        r = json.loads(self.invoke("score", "--votes", "a", a, "--exclude-key", previous))
        self.assertEqual(len(r["excluded_key_sha256"]), 1)
        self.assertNotEqual(r["excluded_key_sha256"][0], r["key_sha256"])

    def test_incomplete_substituted_or_reused_ballots_cannot_be_scored(self):
        a = self.ballot("a", ["pass"] * 6)
        self.invoke("prepare", "--reader", "a", "--out", self.root / "a.jsonl", status=2)
        self.invoke("score", "--votes", "a", a, "--votes", "a", a, status=2)
        self.invoke("score", "--votes", "b", a, status=2)
        forms = read(a)
        for altered in (
            forms[:-1],
            forms + forms[:1],
            [*forms[1:], dict(forms[0], row={"completion": "changed"})],
            [*forms[1:], dict(forms[0], evidence="")],
            [*forms[1:], dict(forms[0], verdict=None, evidence=None)],
        ):
            write(a, altered)
            self.invoke("score", "--votes", "a", a, status=2)
        write(a, forms)
        write(self.key, [*self.controls[1:], dict(self.controls[0], verdict="pass")])
        self.invoke("score", "--votes", "a", a, status=2)

    def test_refuse_incomplete_duplicate_and_leaky_controls(self):
        example = self.controls[0]
        for controls in (
            self.controls[:1],
            self.controls + [example],
            self.controls + [dict(example, case="copy")],
            self.controls + [dict(example, case="other", row={"prompt": "a", "label": "gold"})],
            self.controls + [dict(example, case="other", row={"prompt": "missing target"})],
            self.controls
            + [
                dict(
                    example,
                    case="other",
                    row={
                        "messages": [{"role": "assistant", "content": "Answer", "verdict": "pass"}]
                    },
                )
            ],
            [dict(example, verdict="pending"), self.controls[1]],
        ):
            write(self.key, controls)
            self.invoke("prepare", "--reader", "a", "--out", self.root / "forms.jsonl", status=2)
