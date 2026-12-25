# Local ARO preference exports

Use this optional adapter only in a trusted checkout with ARO’s post-training
APIs. Other projects can export directly to the
[portable audit format](quality-audit.md). The adapter reads local files and has
no remote storage or training commands. It writes private exports, which may
include complete examples and generated answers. Choose a new output directory
per invocation and use only runs and dev data you are allowed to inspect.

Use the project environment with `aro` and `tools` importable. From the project
root, set `SKILL` to the installed skill directory, `TOK` to the matching
tokenizer and the other path variables below to the artifacts you have verified.
Ask for a missing path or a normalized export when needed. Record the project
revision, environment, parameters and input locations alongside the receipts. A
missing `receipt.json` means the export is incomplete.

```sh
umask 077
work=$(mktemp -d)
export PYTHONPATH="src:."
exporter="$SKILL/scripts/export_aro_preferences.py"
audit="$SKILL/scripts/audit_preferences.py"
python -B "$exporter" --help
```

## Recover the actual training pairs

```sh
python -B "$exporter" pairs --build "$PREF_BUILD" --tokenizer "$TOK" \
  --out "$work/packed"
python -B "$exporter" dev --tokenizer "$TOK" --seed 42 --cases 128 \
  --out "$work/panel"
python -B "$audit" pairs "$work/packed/pairs.jsonl" \
  --heldout "$work/panel/wire.jsonl" --sample 8 --out "$work/data"
```

Use the complete preference build identified by the boundary. An SFT build can
have zero pairs. The adapter verifies the manifest, tokenizer and masks, decodes
each final target span through the shifted reader and checks both full prompt
prefixes and terminal tokens. The reported counts include the terminal token.
Use `wire.jsonl` for prompt comparisons because the packed prompts include the
control sequence. Grouping by prompt hash only detects exact duplicates.

- To recover source ratings, add `--source-cache "$CACHE"` to `pairs`. Install
  PyArrow in the project environment if needed. For each of `ultrafeedback` and
  `orca_dpo` present in the build, provide `<source>.json` (a copy of that
  revision's `COMPLETE.json`) and `<source>.parquet` (its single `train_prefs`
  shard). Verify provenance separately. The adapter checks the receipt revision,
  split and file size, records the local digest, reconstructs IDs with the
  project adapter and requires a unique match with identical repacked IDs and
  both masks. A source row number is one-based. Ratings are recorded only when
  available. This cannot reconstruct absent votes, judge rationale or human
  agreement.
- For a proposed local targeted build, use
  `preview --config "$CAMPAIGN" --tokenizer "$TOK" --public-cache "$PUBLIC_CACHE" --out "$work/fixture"`.
  This invokes the project's fixture builder, including its checks on locally
  authored code and public exclusions. Verify the cache first. The temporary
  fixture and its receipt describe the recipe. Repeat `pairs` against the
  released build before making claims about training.
- To check prior SFT exposure, add `--sft-build "$SFT_BUILD"` to `dev`. This
  scans complete user turns in verified packed shards using exact token
  equality, logs the number of turns and reports matching roster lines. It does
  not cover paraphrases, related tasks, pretraining or exposure through
  selection.

## Compare the same training examples at saved steps

```sh
python -B "$exporter" pairs --build "$PREF_BUILD" --tokenizer "$TOK" \
  --sample 8 --seed 1729 --checkpoint "$PARENT" --sha256 "$PARENT_SHA" \
  --out "$work/train0"
python -B "$exporter" pairs --build "$PREF_BUILD" --tokenizer "$TOK" \
  --sample 8 --seed 1729 --checkpoint "$FINAL" --sha256 "$FINAL_SHA" \
  --out "$work/train1"
python -B "$audit" compare "$work/train0/roster.jsonl" \
  "$work/train0/scores.jsonl" "$work/train1/scores.jsonl" --measure rank \
  --objective simpo --beta 2 --gamma 0.5 --anchor 0.1 --out "$work/train-change"
```

Check the resolved coefficients before using these examples. This samples up to
eight rows per source by the same rule as `pairs --sample 8` in the portable
audit. It overrepresents rare sources. Analyze by source and keep training fit
separate from generalization. Compare the model's action scores in a packed row
(causal padding removed) with the token NLL of each branch alone. Inspect
`isolation.jsonl`, score differences and ranking disagreements. Different shapes
can change FP32 rounding. Separately, changing the earlier answer while keeping
the same tensor shape, positions and EOD boundaries must leave every scored
rejected token unchanged. This CPU check does not establish GPU kernel or
gradient equivalence.

## Compare dev ranking and free generation

```sh
python -B "$exporter" dev --tokenizer "$TOK" --seed 42 --cases 128 \
  --checkpoint "$PARENT" --sha256 "$PARENT_SHA" --generate 192 \
  --out "$work/dev0"
python -B "$exporter" dev --tokenizer "$TOK" --seed 42 --cases 128 \
  --checkpoint "$FINAL" --sha256 "$FINAL_SHA" --generate 192 \
  --out "$work/dev1"
python -B "$audit" compare "$work/panel/roster.jsonl" \
  "$work/dev0/both.jsonl" "$work/dev1/both.jsonl" --measure both \
  --objective simpo --beta 2 --gamma 0.5 --anchor 0.1 --expected-cases 128 \
  --out "$work/dev-change"
```

Use trusted local checkpoints with independently known SHA-256 hashes. The
loader verifies FP32 master weights and tokenizer identity. Use a single parent
for a preflight. Insert available intermediate results in order. Omit
`--generate` and use `scores.jsonl` with `--measure rank` for ranking alone. The
adapter uses the targeted dev panel from the current checkout. Check its digest
against the original release or label the analysis as a new diagnostic. A new
panel cannot recreate historical outputs.

- Scores use the full completion through `im_end`, FP64 sums of FP32 token
  scores and a dense cross-check on the chosen branch. Inspect the next-token
  contrast at the first different token. Entropy and stop diagnostics use
  teacher-forced chosen prefixes. `stop_before_end` averages all nonterminal
  positions.
- Generation is greedy on CPU, in prompt-length order with batches of up to
  eight. The cap is in generated tokens. The private export contains parsed
  visible text, tool-call count, stop reason and verdict. A valid stop requires
  `im_end`. Check raw protocol errors separately.
- These are **narrow constraint checks**. Copy, separator, prefix and key-value
  cases require exact text. Bullets check the header, bullet count and
  structure. Word bounds check length only. Python checks parse a function name
  and compatible positional arity without running generated code. Empty answers
  and tool calls fail. Positive and negative controls must pass their expected
  checks. Neither factual accuracy nor functional correctness follows from these
  probes.
- To investigate early endings, repeat `dev` with `--line-truncations`. This
  selects two-line copies from the requested dev panel and substitutes the first
  line as the rejection. It produces a separate panel digest. Compare against
  the original two-line slice and inspect the actual first divergent tokens. A
  punctuation token can already encode the newline. Keep this exploratory
  variant separate from any promotion gate.

## Reconcile saved telemetry and verdicts

```sh
python -B "$exporter" updates "$TELEMETRY" --boundary "$BOUNDARY" \
  --out "$work/log"
python -B "$audit" updates "$work/log/updates.jsonl" \
  --expected-steps 64 --expected-pairs 2048 --out "$work/exposure"
python -B "$exporter" history "$PARENT_REPORT" "$FINAL_REPORT" \
  --protocol "$VERIFIED_PROTOCOL" --out "$work/archive"
python -B "$audit" compare "$work/archive/observed.jsonl" \
  "$work/archive/observations_0.jsonl" "$work/archive/observations_1.jsonl" \
  --measure generation --observed-roster --out "$work/historical"
```

Provide contiguous preference telemetry from step one, accounting for skips and
resume boundaries. The adapter verifies the global pair denominator and
per-update token increments against cumulative counters. Optional `--boundary`
checks the final step and totals. Match its parent, final, input manifest and
tokenizer identities to the other receipts. Set expected counts from the
schedule. Cross-check scored exposure against actual masks, repeats and the
cursor. For a verified sequential pass over each pair once, add
`--schedule "$work/packed/pairs.jsonl"` to the portable `updates` command.

For archived reports verify the effective decoder, grader and budgets yourself
before assigning a common protocol. The adapter requires complete dev reports,
checks case counts and summary verdicts, and excludes likelihood-only preference
rows. Its roster comes from the first report. Supply an independently frozen
roster when available. Archived verdicts do not contain the original generated
text. Never combine them with new outputs as though they came from the same
replay.
