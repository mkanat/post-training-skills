"""Exercise the bundled guide with synthetic data, independent of ARO."""

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/sft-review"
GUIDE = SKILL / "references/corpus-audit.md"


class ExamplesTest(unittest.TestCase):
    def test_local_links(self):
        for page in (SKILL / "SKILL.md", *SKILL.glob("references/*.md"), ROOT / "README.md"):
            for link in re.findall(r"\]\(([^()]+)\)", page.read_text(encoding="utf-8")):
                if "://" in link or (page.parent == ROOT and "sft-review" not in link):
                    continue
                target, _, anchor = link.partition("#")
                destination = page.parent / target if target else page
                self.assertTrue(destination.exists(), (page, link))
                if anchor and (page == GUIDE or "corpus-" in link or "aro-v5-" in link):
                    headings = re.findall(
                        r"^#+ (.+)$", destination.read_text(encoding="utf-8"), re.M
                    )
                    self.assertIn(
                        anchor,
                        [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings],
                    )

    @unittest.skipUnless(shutil.which("sh") and shutil.which("mktemp"), "POSIX example")
    def test_documented_workflow(self):
        # Only execute this repository's own examples. Corpus text goes into data files.
        guide = GUIDE.read_text(encoding="utf-8")
        (example,) = re.findall(r"```jsonl\n(.*?)```", guide, re.S)
        scan, check, batch, summarize = re.findall(r"```sh\n(.*?)```", guide, re.S)
        start, finish = batch.split("# After reviewing batch 1", 1)
        # Fill the deliberate manual pause between drawing a batch and collecting it.
        finish = "# After reviewing batch 1" + finish
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            first, second, third = example.splitlines(keepends=True)
            (work / "train-01.jsonl").write_bytes(first.encode())
            (work / "train-02.jsonl.gz").write_bytes(gzip.compress((second + third).encode()))
            (work / "train.jsonl").write_bytes(example.encode())
            (work / "dev.jsonl").write_bytes(b'{"prompt":"A different question?"}\n')
            (work / "test.jsonl").write_bytes(b'{"prompt":"Please check stock"}\n')
            commands = (
                'python3() { "$TEST_PYTHON" -B "$@"; }\n'
                + scan
                + check
                + start
                + """
python3 - "$work" <<'FILL'
import json, sys
from pathlib import Path

notes = {"1:1": "Half of one.", "2:1": "French greeting.", "2:2": "Tool result matches."}
work = Path(sys.argv[1])
with (work / "batch1.jsonl").open() as src, (work / "completed1.jsonl").open("x") as dest:
    for line in src:
        row = json.loads(line)
        row.update(verdict="pass", evidence=notes[row["ref"]])
        print(json.dumps(row), file=dest)
FILL
"""
                + finish
                + 'cp "$work/ledger1.jsonl" reviewed-sample.jsonl\n'
                + 'cp "$work/scan/targeted.jsonl" reviewed-targeted.jsonl\n'
                + summarize
                + 'printf "%s" "$work"'
            )
            run = subprocess.run(
                ["sh", "-eu", "-c", commands],
                cwd=work,
                capture_output=True,
                text=True,
                check=False,
                env={
                    **os.environ,
                    "SKILL": str(SKILL),
                    "TMPDIR": tmp,
                    "TEST_PYTHON": sys.executable,
                },
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            out = Path(run.stdout.splitlines()[-1])
            self.assertEqual(out.parent.resolve(), work.resolve())
            report = json.loads((out / "scan/report.json").read_bytes())
            checked = json.loads((out / "checked/report.json").read_bytes())
            summary = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(report["train"]["rows"], 3)
            self.assertEqual(report["train"]["assistant_turns"], 4)
            self.assertEqual(report["heldout"]["rows"], 2)
            self.assertEqual(report["train"]["issues"], {})
            self.assertEqual(
                checked["train"]["reference_checks"]["answer.v1"],
                {"pass": 1, "fail": 0, "unknown": 0, "not_run": 2},
            )
            self.assertEqual((out / "batch2.jsonl").read_bytes(), b"")
            self.assertEqual(summary["sample"]["pass"], 3)
            comparison = json.loads((out / "comparison.json").read_bytes())
            self.assertEqual(comparison["sample"]["by_verdict"]["pass"]["no_checks"], 3)
            self.assertEqual(summary["estimate_for_readable_train_rows"]["confidence_95"], [0, 0])
