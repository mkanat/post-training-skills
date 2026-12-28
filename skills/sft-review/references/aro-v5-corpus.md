# Worked example of auditing a packed ARO v5 corpus

Use this as an example of adapting the portable review to binary training data.
For another project, substitute its manifest, tokenizer, reader, masks and
held-out splits. Reuse the checks for complete ordered coverage, label
boundaries, independent oracles and repairs on a frozen audit. The lengths,
directory names, task families and selection rules below belong to this example.

Use [audit_aro_v5.py](../scripts/audit_aro_v5.py) for a published, single-bucket
ARO SFT build using the v5 wire format at length 2048, including the v6 and v7
data recipes. It uses the project's reader offline. For other formats, follow
the [general procedure](corpus-audit.md) and replace the format-specific pieces.
This adapter never starts a training run or calls a tool from a demonstration.

## Inputs and environment

Use a trusted ARO project environment with `aro.data`, its tokenizer, NumPy and
CPU PyTorch available to Python. Run on a little-endian host. The optional span
check uses a trusted C++20 compiler, `c++` or the executable named by `CXX`.
Keep temporary space private, with enough room for the decoded views, check
ledger and SQLite index. Use fewer workers if memory is limited. Each worker
loads the project libraries and tokenizer.

Point `SKILL` at the directory containing this skill's `SKILL.md`. Set `DATA` to
an immutable local bundle root with the following layout.

```text
tokenizer.json
token_byte_lengths.bin
<one build directory>/
    manifest.json
    build_receipt.json
    COMPLETE.json
    eval_exclusions.json
    sft_L2048/{ids.bin,mask.bin,meta.jsonl}
public_posttrain_eval/    # All JSON suites pinned in the receipt
public_base_eval/         # Optional public JSON suites
b01_eval/                 # Optional dev.bin, final.bin, *_capability.jsonl,
                          # long_docs.json and pg19_eval.json
```

Check access and provenance first. The inventory records digests of all files
present, including any extra notes. A checksum in a downloaded file alone cannot
authenticate its source. The adapter checks all build-pinned public suites and
reports missing standard optional splits in `verified.json`. Confirm the
intended roster and inspect `held.json` for any unsupported external split.

## Run and reproduce

For a proposed recipe, first run the [pre-build review](prebuild.md) on the
surviving data, new sources and generator previews. Use the original raw test
fields for the suite audit. Before accepting a final packed candidate include
`--review-plan "$plan"` and all earlier `--prior-review` paths. Complete every
random and targeted decision, including the additional draws, in the same
review. Check the plan's limits separately from strict repair replay.

Run from the ARO checkout. Choose the seed and sample size before inspection.
This example uses ten rows per stratum as a pilot. Keep the private work
directory outside `DATA` and the source tree.

```sh
work=$(mktemp -d)
run_audit() {
  .venv/bin/python -B "$SKILL/scripts/audit_aro_v5.py" "$DATA" \
    --workers 4 --seed 1729 --per-stratum 10 --examples 2 "$@"
}
run_audit --out "$work/first"
```

Add `--include-text` to retain `views/train.jsonl`, `views/held/` and private
copies of selected training records. Otherwise views are temporary and the
review forms contain references. Use `--max-context` to match the evaluation
context limit. Use `--skip-spans` only when deliberately omitting contiguous
token checks. Other overlap checks still run. Do not interpret omitted checks as
zero matches.

An exit status of 1 with a completed `result.json` means an independent check
failed or the frozen exclusions matched. Inspect the results. A missing
`result.json` means the attempt is incomplete. Keep the original run and use a
fresh directory after resolving an error. Status 0 still requires review.

```sh
run_audit --out "$work/replay" --expect "$work/first/result.json"
```

Use the same options on both invocations, including text retention if enabled.
Decoder parallelism may change. The replay compares inputs, plan, adapter,
reader and library versions, audit ID and every generated file's size and hash.
A changed bundle or program needs a fresh baseline. Save the old result. Keep
decisions and later reports outside the hashed outputs.

## Read the evidence

| Files                                                                   | What to check                                                                                                                                                                                             |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inputs.json`, `plan.json`, `result.json`                               | Input inventory, frozen settings, code fingerprints, generated artifact hashes and exit status.                                                                                                           |
| `verified.json`, `decoded.json`                                         | Build rows and tokens, scheduled prefix, unused tail by subtraction, assistant actions, tools and reasoning. Actual stepped exposure still requires run evidence.                                         |
| `held.json`, `view_manifest.json`                                       | Ordered map from scanner shard numbers to original files, row counts, view hashes and records ending in partial UTF-8.                                                                                    |
| `scan/report.json`, `scan/findings.jsonl`                               | Generic scan coverage, check failures, overlap witnesses and diagnostic flags. A training reference `1:N` points to the Nth packed occurrence in physical order. Its `window` and `index` are zero-based. |
| `checks.jsonl`, `evidence.json`                                         | One line-bound check set per training occurrence, per-check outcomes and source-specific pattern counts.                                                                                                  |
| `candidates.jsonl`, `templates.json`                                    | Private row pointers for failures, unknowns, pattern hits and comparison populations. Template groups contain counts and a witness ref. A group or a pattern hit need not be erroneous.                   |
| `exact_wire.json`, `wire_witnesses.jsonl`                               | Direct token comparisons for conversation records in capability panels. Distinguish identical prompts, shared opening replies, complete held-out final actions, long actions and full conversations.      |
| `spans.json`, `train_spans.tsv`, `held_spans.tsv`, `public_spans.jsonl` | Longest exact token matches on each side, when enabled. Inspect common boilerplate and numeric sequences before assigning leakage.                                                                        |
| `scan/sample.jsonl`, `scan/targeted.jsonl`                              | Review the probability draw first, then the separate diagnostic cases.                                                                                                                                    |

Use the [review helper](../scripts/review_cases.py) and the general
[semantic review procedure](corpus-audit.md#review-a-probability-sample). The
report for `batch`, `collect`, `compare` and `summarize` is `scan/report.json`.
Supply the run's `--checks checks.jsonl` for `compare`. Fill a separate ledger
with evidence for each reviewed demonstration. The adapter can reproduce the
evidence and sample. It cannot reproduce a reviewer's judgment from the corpus
alone.

Use `review_cases.py inspect` on `views/train.jsonl` or a file under
`views/held/` to retrieve other candidate and overlap witnesses by reference. If
you discarded the views, make another run with `--include-text` in private
storage. Use the original report and the regenerated input shard for `inspect`.
The helper verifies the complete shard hash before writing any copies.

### Trace a held-out tool call through the split rule

A build that pins capability panels requires both original files. The reader
checks their SHA-256 values and the producer's decoded row count. It
independently compares complete decoded requests of at least 24 normalized
characters, assistant text and reasoning of at least 80, and tool names with
nonempty typed arguments. It also checks fenced Python and unlabelled code
blocks of at least 80 characters inside longer explanations. It preserves case
and indentation inside the block. It strips the explicit thinking cue, ignores
call IDs, and counts each affected conversation once under `capability_overlap`
in `evidence.json`. Short generic phrases, paraphrases and incomplete spans
still need judgment. For historical builds without pins, use the wire and
general cross-split results. To measure the new rule on a historical audit,
supply the proposed recipe to the replay below.

For runs with capability comparisons,
[trace_aro_v5.py](../scripts/trace_aro_v5.py) checks the first recorded training
witness for every complete held-out `final_target` match. Run it in the same ARO
environment, keeping the output outside the audited run.

```sh
.venv/bin/python -B "$SKILL/scripts/trace_aro_v5.py" "$DATA" "$work/first" \
  > "$work/split-trace.json"
```

The script verifies input and witness identities, compares the original token
sequences, reconstructs both conversations and applies the SFT content split
function to each. Inspect pairs where the shorter record ends at the first call,
the full record continues and the assignments differ. Check whether the
builder's first-exchange filter considers pending calls. This diagnostic only
tests the content rule. Other filters, raw parent identities, template families
and historical split parameters can change the actual routing. The output
includes the split code hashes so later changes can be identified.

## Adapt the implementation

- [Bundle verification](../scripts/aro_v5/bundle.py) checks completion and
  manifest identities, raw digests, tokenizer byte lengths, evaluation pins and
  frozen exclusions. Reconcile every scheduled update against window metadata.
- [Decoding](../scripts/aro_v5/decode.py) compares the production batch with the
  shifted raw uint16 IDs and unpacked mask. It independently locates roles and
  actions, checks tool and reasoning envelopes, compares generation prefixes,
  re-renders every record and verifies EOD and padding. Preserve the packed
  occurrence order when changing the worker count.
- [Held-out views](../scripts/aro_v5/heldout.py) preserve file order.
  Fill-in-the-middle prompts are reconstructed for text comparison. A document
  ending in an incomplete UTF-8 sequence retains the remaining bytes as hex.
  Span checks still use original document IDs. Public prompt, answer, code,
  test, setup, suffix and choice fields are tokenized individually where
  supplied.
- [Raw overlap](../scripts/aro_v5/overlap.py) compares each assistant prefix and
  action. A `final_target` match can cover the entire held-out record even when
  training continues. Panel counts use the stored assistant payload mask and
  require body length plus one to fit the chosen context. The raw match counts
  also include overlength examples. A match matters to a downstream score only
  when the evaluation is used for that model.
- [Span search](../scripts/aro_v5/spans.cpp) indexes held-out 32-token anchors
  every 16 tokens and verifies matching IDs before extending both ends. Every
  contiguous match of at least 48 tokens contains such an anchor. Keep a longest
  witness per training occurrence and held-out suite and one per held-out row.
  The seven TSV columns are training ordinal, held-out shard, held-out ordinal,
  field, training offset, held-out offset and length. Ordinals and shards start
  at one. Offsets start at zero. Field 0 is the original body. Public fields
  start at 1 in the order defined by `public` in `heldout.py`. The reader
  independently verifies each retained slice. Shorter strings, paraphrases and
  different tokenizations need other checks.
- [Independent checks](../scripts/aro_v5/evidence.py) use the
  [task solvers](../scripts/aro_v5/oracles.py) and
  [instruction checks](../scripts/aro_v5/if_patterns.py). They recompute local
  math answers, evidence IDs and abstentions, warehouse state transitions,
  selected Python tool answers and simple function contracts. They also check
  syntax, requested trace presence and explicit word and letter constraints.
  Python is parsed statically. Tool observations are checked for consistency
  within a transcript. For example, both “Order” and “We need a quote for”
  can lead to the same correct shipping calculation. Check the requested
  action separately. Tools that only return quotes cannot place an order.
  A syntax pass cannot establish program correctness or
  faithful execution. A trace presence check cannot validate the reasoning.
- [Follow-up probes](../scripts/aro_v5/patterns.py) look for missing quantities,
  ungrounded numerical arguments, sentence and pronoun constraints, SQL
  formatting and other repeated patterns. These probes include denominators.
  Compare task descriptions against the actual prompts and inspect both hits and
  controls. A keyword inside a compound field, for example, may warrant
  uncertainty. Preserve the distinction between local language constraints and a
  benchmark's versioned scoring rules.

When templates or data sources change, recalibrate the narrow solvers on
positive and negative controls and report any new coverage gaps. Never apply a
template solver to unrelated prompts solely because a source label looks
similar. An unsupported answer can remain unknown. If a changed grammar breaks a
check, inspect the original row and revise the check before rerunning.

The repository tests use synthetic records. From the skills checkout, run
`python3 -B -m unittest discover -s tests`. With the ARO environment, set
`SFT_V5_BUNDLE` to the trusted local root and use the ARO interpreter for the
same command to exercise a generated fixture with production packing, reading,
tool turns, arithmetic and a deliberately corrupted mask.

## Verify a repair against a frozen audit

For the automatic workflow, run
`python3 -B -E "$SKILL/scripts/audit_project.py" "$DATA" --project-reader "$PWD"`
from the trusted checkout. The supplied project reader imports the local
training code. Check that checkout and its environment before using it. Point
`RUN` at the printed private directory. It contains the normal `reviews/` and
`REPORT.md`, with the original adapter outputs in `$RUN/packed`. The adapter
retains decoded views when review copies are enabled.

If the checkout defines `aro.data.posttrain_quality.sft_rejection` and
`tools.modal_build_posttrain.passes_v5_firewall_and_holdout`, use
[check_aro_repairs.py](../scripts/check_aro_repairs.py) to test proposed rules
offline. After reviewing the examples, run the following from the trusted
checkout. This step needs the builder's dependencies in the project environment.

```sh
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -B \
  "$SKILL/scripts/check_aro_repairs.py" "$RUN/packed" \
  --reviews "$RUN/reviews/sample.jsonl" "$RUN/reviews/targeted.jsonl" \
  > "$RUN/repair-replay.json"
```

For a standalone adapter run, pass its output directory directly and supply the
corresponding reviewed ledgers. The script verifies the frozen scan, ledger
identities, overlap witnesses and decoded bytes. It checks rejections for
imported examples, compares the held-out witnesses, regenerates the affected
local families by seed and measures current word and fact coverage.
`--mode reviewed` limits replay to reviewed or matched training examples.
`--mode generators` restricts the checks to local generation. Keep the default
full run for release decisions. The replay compares the format-only and broad
code generators as well as contract-code examples, including explicit string
transformations and positive combination cases. It never executes code read from
the corpus. A reference change needs substantive review before it counts as a
repair.

Pass `--data-config PATH` for the proposed data recipe when the source mix
changes. The replay reports retired imports separately and checks intermediate
Python tool failures. The independent scan also flags incompatible seasons,
incorrect fret care and missing punctuation after requested paragraph openers.
Check `review_coverage`, `ledger_sha256` and the verdicts. A full replay of a
project’s `packed` directory uses its working review forms by default. Supply
`--reviews` for separate ledgers. Resolve pending decisions, explain uncertainty
and rerun after adjudication. An empty `unresolved_failures` list with no
decisions says nothing about content. Verify the original imported-code worker's
boundary from the producer and receipt, including candidates excluded before
packing.

For a newly built corpus run the full replay with `--require-clean` and the
actual data config. It fails on any exclusion or generator mismatch, an empty
random sample, missing decisions or uncertain verdicts. For mechanical checks
before reviewing the candidate, omit `--require-clean`. For each matching basic,
broad or contract Python reference it also runs the answer rebuilt by the
trusted local generator against its private examples in the project's batch
verifier. It reports `local.tested_python_rows` and
`local.generated_python_cases`. The executable text and cases come only from the
trusted generator. These checks establish consistency with the example outputs.
Review the user-visible contract and the oracle separately. When panels are
pinned, it checks the archived raw file hashes and decoded views and replays the
turn checks across every source. For strict imported Python builds it also
checks the active policy, recounts solution bodies across the entire packed
roster, and compares repetition with the receipt and producer limit. Keep this
separate from the historical replay where changes are expected. Unit tests and
upstream ratings are absent from packed examples. The adapter reconciles any
reported test counts with actual packed rows and scored tokens in
`verified.json`. An empty `reported_test_coverage` means the receipt lacks these
counts. Confirm the recipe and revisions and verify that the producer actually
ran the tests.

Inspect `missed`, `unresolved_failures`, per-source counts and control
decisions. A new reference can change the split route. Inspect rerouted
contracts separately. A changed answer still needs review. Exclusion counts are
estimates against the old roster before source replenishment, packing and
scheduling. This comparison cannot certify a fresh build. Audit that build
independently with its own receipt and a fresh draw.
