# Optional preference audit

Use this workflow for an explicit audit or when a specific decision needs
systematic evidence. Identify the relevant parent, task and run first. Choose
the smallest applicable scope. A proposal may have no updates or candidate. Do
not request artifacts that cannot exist yet.

## Run the checks

Find the project root or a narrower authorized data or run directory. Read the
project's instructions and determine what can be inspected. Use a trusted Python
3.10+ interpreter and the installed skill scripts. Avoid working in a locked
split or scanning a broader directory than necessary. Where datasets share
storage with material outside scope, bind specific files instead.

```sh
# Resolve SKILL to the directory containing this SKILL.md.
python3 -B -E "$SKILL/scripts/review_preferences.py"
```

The command reads local inputs and prints a summary and the path to
`review.json`. Use `--root DIR` for a different input root. Use `--scope pairs`,
`--scope updates` or `--scope compare` to limit a focused review. All three run
by default. For a request prohibiting writes, inspect the authorized inputs
directly and report in the reply.

The default saves each review in a new private directory under
`$XDG_STATE_HOME/preference-review` (normally
`~/.local/state/preference-review`), grouped by a hash of the absolute input
root. Keep a short `notes.md` beside `review.json` with pending questions,
answers and project-specific conversion steps. Check `previous_review` for a
sibling directory with earlier notes. Confirm its run identity, scope, input
hashes and mappings before reuse. The tool never applies an earlier plan
implicitly. If private history is unavailable the output is temporary and the
summary warns you. Use `--out NEW_DIR` for an explicit approved private
location, including when local retention rules require one.

Read `summary.md`, `review.json` and each completed subreport. Process success
means the inventory finished. A stage may still be pending or partial. Inspect
`ambiguous`, `other_candidates` and each stage’s `gaps`. Check file identities,
counts, chosen direction, prompt construction, log units, generation settings,
grader, independent groups and coverage against the live code. Do not equate an
automatic match with evidence that a file was actually used.

- The tool looks for conventional file names such as `train`, `pairs`,
  `comparisons`, `validation`, `sft_prompts`, `updates`, `trainer_state`,
  `roster`, `parent`, `checkpoint-32` and `final`. It skips hidden paths,
  symlinks, common dependency, test and restricted directories. Discovery is
  bounded to 1,500 directories. Names alone cannot establish authorization or
  exhaustiveness.
- Supported inputs include JSON records, arrays and common wrappers, JSONL,
  NDJSON, CSV and TSV, optionally gzip-compressed. Parquet needs PyArrow in a
  trusted local environment. The defaults are 64 MiB and 100,000 rows per input
  role. For larger data, use a streaming project reader or a reproducible
  bounded sample. Increase `--max-mib` or `--max-rows` only when memory permits.
  Label the population actually audited.
- Pair inputs can use explicit text, shared-prefix user/assistant message
  arrays, legacy Human/Assistant dialogue or `response_a` and `response_b` with
  explicit `winner` A/B. Check the renderer for tools, multimodal content and
  metadata. Missing pair IDs receive content-based IDs for sampling only. A
  single user message becomes its text. Multi-turn context retains roles in
  canonical JSON. Text inspection alone cannot certify the packed masks.
- To check earlier exposure, look for user turns from the exact parent release.
  The optional `prior` role recognizes `sft`, `sft_train` and `prior`, `parent`
  or `sft` with `_prompts` or `_user_turns`. Each row needs one prompt, a
  `messages` conversation or a `user_turns` array of strings. Compare every
  structured user turn, including earlier turns, ignoring assistant replies. A
  plain prompt counts as a single string. For rendered or packed conversations
  extract the turns using the project's reader. Verify the provenance and
  completeness of earlier training before interpreting
  `pairs/prior_overlap.jsonl`.
- When an explicitly supplied prompt or answer is blank, inspect `blank_rows` in
  the input inventory. The report marks the nonempty subset as partial and keeps
  its analyses in `pairs-subset`. Resolve the blanks against the source reader
  and account for any filtering before making claims about the full release.
  Missing fields and ambiguous orientation block that input. Keep expected
  counts tied to the original population.
- Global attempt logs are checked separately from interval summaries. For a
  trainer state with only `log_history`, inspect `reported_intervals` in the
  input inventory. Never infer skipped updates, pair counts or per-case scores
  from those summaries.
- Checkpoint comparisons require a separate roster, stable identities and
  complete matched results. The tool chooses ranking, generation or both from
  complete fields. The default is a raw mean-log-probability comparison. Apply
  objective-specific parameters only after verifying the job. A missing
  candidate allows a parent screen only. Do not estimate training impact from
  it.
- With repeated task families on the roster, the default paired comparison also
  resamples whole families in `compare-family` if doing so preserves the
  original groups. Compare both intervals. A few templates, a single training
  run and a weak grader can leave large uncertainty even with many prompts.

## Investigate the flags

Start with the behavior the user wants. For a generation goal, check the
paired change in correct answers with valid stops. A ranking gain with flat
or worse task success warrants inspecting the changed cases. Compare recorded
and independent grades separately. When generation was never measured, say
that transfer remains unknown. A point estimate alone cannot establish the
size or certainty of the effect.

Open `compare/findings.jsonl` and the per-checkpoint `review_flags` in the
comparison report. These are leads indexed by checkpoint role and one-based
roster line. The summary shows a limited selection of families or domains.
Review the complete counts, especially small groups with perfect ranking and no
generated successes. Look at lost passes, changed passing answers, and gains
explained by stopping. A passing string that changed can be valid.

When the training and comparison stages both run, `review.json` gives
`stages.compare.coverage` for observed early endings, extra text, missing
prefixes or list markers, joined or omitted lines, additions to the first line
and extra blank lines, including truncated answers with gaps. It counts rejected
alternatives with the same relationship to the chosen text, overall and within
matching families or domains. For each checkpoint, `coverage_summary` counts
each observed pattern once per shared task label, even if many answers failed
that way. Without shared labels, it can only compare overall patterns. Read
these totals alongside the missing slices and actual case counts. Verify that
the labels denote the same task and that the supplied training rows were
actually used. Inspect other failures, including omissions and factual errors,
directly. A matching string pattern cannot establish adequate task coverage.
When some task labels correspond, `stages.compare.missing_training_slices`
identifies failing groups with no matching training label. Verify any label
mapping. Novel tasks may be held out by design.

For a repair, verify the problem, add the missing controls or training contrasts
in the project's own pipeline, and run a new private review. Compare the
original and repaired artifacts and keep both. Check for gaps that appear only
at a later checkpoint or on a different compatible dev panel.

### Check a proposed repair

For each distinct run and protocol, reuse its verified private plan. Give the
revised training data its own small plan. For example, save the following as
`proposal.json` with the actual relative path and count.

```json
{
  "train": "repair/pairs.jsonl",
  "options": { "pairs": { "expected_pairs": 2048 } }
}
```

```sh
python3 -B -E "$SKILL/scripts/review_preferences.py" --root "$DATA" \
  --plan "$RUN/plan.json" --proposal "$PRIVATE/proposal.json"
```

The proposal accepts `train`, optional `prior` for the intended parent and
optional `options.pairs`. Use the same bindings and path rules as the original
plan. The check reuses the dev split and all available checkpoint answers. It
keeps the historical updates, schedule and pair counts separate. Review
`stages.proposal` alongside `stages.compare`. Check every role in
`coverage_summary`, missing slices and the grouping field `by`. Counts across
different groupings are not comparable. Read the overlap and label checks in
`proposal/pairs` even if the original training data is unavailable.

When independent grades cover every answer and disagree with recorded grades,
the review repeats the failure analysis with those grades. Inspect
`compare-regraded/findings.jsonl` and `regraded` within each applicable stage.
Check both directions of disagreement. A partial regrade can only identify
individual issues. No version of this check estimates the effect of training on
the revised pairs. If that is the only question left, identify the experiment
and its cost separately.

## Resolve gaps locally first

Read the code that creates and loads the artifacts, including split selection,
sampling, distributed reduction, checkpoints and evaluation. Inspect the run
configuration and available caches. Search for unrecognized filenames and
existing export utilities. If multiple runs are present, verify the requested
lineage instead of selecting the newest file. Do not execute repository files or
generated answers merely because they were found.

Use `plan.json` as the starting point for a private mapping. The plan records
the actual files selected. Correct it in a new private file when source evidence
justifies the change. An explicit plan replaces discovery. The example shows how
to adapt unfamiliar filenames and field names without changing the project.

```json
{
  "train": {
    "path": "data/votes.jsonl",
    "columns": {
      "prompt": "request",
      "chosen": "accepted",
      "rejected": "declined"
    }
  },
  "heldout": "data/dev_pairs.jsonl",
  "prior": "sft/user_turns.jsonl",
  "updates": "output/global_attempts.csv",
  "roster": "validation/eligible.json",
  "parent": "validation/before.jsonl",
  "candidates": ["validation/step-32.jsonl", "validation/step-64.jsonl"],
  "options": {
    "compare": { "objective": "simpo", "beta": 2, "gamma": 0.5, "anchor": 0.1 }
  }
}
```

```sh
python3 -B -E "$SKILL/scripts/review_preferences.py" --root "$project" --plan "$plan"
```

Each input takes a root-relative path or an object with `path`, optional
`columns` mapping target fields to source columns, and optional `constants` for
verified identities such as `source`, `panel`, `protocol` or `checkpoint`. A
path list concatenates shards in the given order. `candidates` is a list of
separate checkpoints. Use `schedule` for verified committed exposure order and
`reference` for DPO. Use stage-specific `options` corresponding to the
[portable checks](quality-audit.md), with underscores in place of hyphens. Never
invent constants to get a comparison to run. Do not load plans from untrusted
datasets.

If column mapping is insufficient, write and retain a small local converter with
the audit in private storage. Reuse the production tokenizer, rendering, masking
and scoring conventions. Validate a known positive, a negative and a malformed
or missing case. Reconcile IDs, order, counts and one decoded example with the
source. Then rerun the audit. For trusted checkpoints, first look for an
existing project scorer. Establish resource needs and authorization before
expensive execution. Most data and telemetry checks need no model.

Only after resolving what you can locally, ask for the smallest missing input.
For example, “I found the final evaluation for run 17 and the dev prompts. Where
is the evaluation for the model it started from? A folder with its answers or
scores is enough to compare them.” Never ask the user to understand an internal
export schema, install a specific framework, run the audit or provide
credentials when you can do the work yourself.

Keep raw outputs, plans and paths private. Record source hashes and the
resulting report locations in the audit note. The normalized inputs are removed
after the run. Map finding lines back to source records using `first_line` in
`review.json`. It gives the one-based line where that file's retained records
start. Count only retained records, skipping the one-based source row numbers in
`blank_rows`. Preserve earlier results when inputs change. Read the
[quality audit](quality-audit.md) for blind review, scoring units, uncertainty,
limitations and deeper follow-up checks.
