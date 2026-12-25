# Local ARO preference exports

Use this optional adapter only in a trusted checkout with ARO’s post-training
APIs. Other projects can export directly to the
[portable audit format](quality-audit.md). The adapter reads local files and has
no remote storage or training commands. It writes private exports, which may
include complete examples and generated answers. Choose a new output directory
per invocation and use only runs and dev data you are allowed to inspect.

For a v2 dev evaluation, first look for `dev_preference/` under the attempt. Run
`review_preferences.py --root "$ATTEMPT/dev_preference" --scope compare`. The
ordinary portable entry point recognizes the paired roster, parent and candidate
there, including when the parent was cached. A standalone evaluation is exported
in the parent slot as a single-checkpoint screen. Verify the checkpoint digest
and stage before interpreting it. These files contain visible text. Keep them
private.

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
  `preview --config "$CAMPAIGN" --tokenizer "$TOK" --public-cache "$PUBLIC_CACHE" --sft-build "$SFT_BUILD" --out "$work/fixture"`.
  This invokes the project's fixture builder, including its checks on locally
  authored code, the pinned parent SFT release and public exclusions. Verify the
  cache first. Inspect `preference_parent` in the receipt and the independent
  packed scan in `sft_overlap`. Add the same `--sample`, `--checkpoint` and
  `--sha256` options as below to rescore before the temporary shards are
  removed. The temporary fixture and its receipt describe the recipe. Repeat
  `pairs` against the released build before making claims about training.
- To check prior SFT exposure, add `--sft-build "$SFT_BUILD"` to `dev` or
  `pairs`. This scans complete user turns in verified packed shards using exact
  token equality, logs the number of turns and reports matching roster or pair
  lines. It does not cover paraphrases, related tasks, pretraining or exposure
  through selection.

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
rejected token unchanged. When the project exposes the SimPO readout, the
exporter also calls it on the full padded training slot. Check
`simpo_selected_readout` in the receipt for sample size, worst token and
mean-gap differences, and changed rankings (including ties). Zero checked means
that comparison was unavailable. Investigate any changed ranking. This CPU check
does not establish GPU kernel or gradient equivalence.

## Compare dev ranking and free generation

```sh
python -B "$exporter" dev --tokenizer "$TOK" --seed 42 --cases 128 \
  --checkpoint "$PARENT" --sha256 "$PARENT_SHA" --generate "$CAP" \
  --out "$work/dev0"
python -B "$exporter" dev --tokenizer "$TOK" --seed 42 --cases 128 \
  --checkpoint "$FINAL" --sha256 "$FINAL_SHA" --generate "$CAP" \
  --out "$work/dev1"
python -B "$audit" compare "$work/panel/roster.jsonl" \
  "$work/dev0/both.jsonl" "$work/dev1/both.jsonl" --measure both \
  --objective simpo --beta 2 --gamma 0.5 --anchor 0.1 --expected-cases 128 \
  --out "$work/dev-change"
```

Use trusted local checkpoints with independently known SHA-256 hashes. Resolve
`CAP` from the evaluation configuration and keep it fixed. Record decoder,
batching and verification differences from the actual campaign. The loader
verifies FP32 master weights and tokenizer identity. Use a single parent for a
preflight. Insert available intermediate results in order. Omit `--generate` and
use `scores.jsonl` with `--measure rank` for ranking alone. The adapter uses the
targeted dev panel from the current checkout. Check its digest against the
original release or label the analysis as a new diagnostic. A new panel cannot
recreate historical outputs.

- Scores use the full completion through `im_end`, FP64 sums of FP32 token
  scores and a dense cross-check on the chosen branch. Inspect the next-token
  contrast at the first different token. Entropy and stop diagnostics use
  teacher-forced chosen prefixes. `stop_before_end` averages all nonterminal
  positions.
- Generation is greedy on CPU, in prompt-length order with batches of up to
  eight. The cap is in generated tokens. The private export contains parsed
  visible text, tool-call count, stop reason and verdict. A valid stop requires
  `im_end`. Check raw protocol errors separately.
- Use a checkout with the v2 panel and `preference_generation_task` API. The
  adapter calls the project's content grader and checks the positive and
  negative controls before generation. Copying, separators, labels and bullets
  preserve the requested facts. Word limits also require the given facts and an
  allowed registration sentence. Python checks actual behavior on public and
  private calls. Passing these calls does not prove general correctness. A
  content grade is separate from a valid stop. Empty answers and tool calls
  fail. Compare v2 results only within a matching protocol and roster.
- Local Python grading requires a trusted Linux host with `/usr/bin/bwrap`,
  `/usr/bin/python3` and working user and network namespaces. The optional
  verifier isolates each answer with a read-only root, system interpreter and
  libraries, a cleared environment, no host network and strict child limits. It
  checks known good and bad probes before scoring. If qualification fails, keep
  ranking separate and use an approved isolated project worker for generation.
  Never run generated code in a host subprocess.
- To investigate early endings, repeat `dev` with `--line-truncations`. This
  selects two-line copies from the requested dev panel and substitutes the first
  line as the rejection. It produces a separate panel digest. Compare against
  the original two-line slice and inspect the actual first divergent tokens. A
  punctuation token can already encode the newline. Keep this exploratory
  variant separate from any promotion gate.

## Regrade the saved dev answers

Once you have checked the identities of the two exports, run this step without
repeating inference. Use only an approved environment for Python grading. For
the CPU adapter, substitute `"$work/panel/roster.jsonl"` and the two
`both.jsonl` files. For a parent screen omit `--candidate`.

```sh
dev="$ATTEMPT/dev_preference"
python -B "$exporter" regrade --roster "$dev/roster.jsonl" \
  --parent "$dev/parent.jsonl" --candidate "$dev/candidate.jsonl" \
  --seed 42 --cases 128 --cap "$CAP" --out "$work/recheck"
python -B -E "$SKILL/scripts/review_preferences.py" \
  --root "$work/recheck" --scope compare --out "$work/checked"
```

The adapter matches v2 dev identities, prompts and alternatives against the
trusted checkout. It checks both control answers and re-evaluates the saved
visible answers with the current grader and a second implementation. The second
grader reads public instructions and checks the visible examples plus additional
calls for Python. Both use the same qualified sandbox. Inspect
`project_grade_changes` and `disagreements` in the receipt, then compare
`passed`, `current_passed` and `independent_passed` per case. The portable
comparison keeps the recorded and independent grades separate. Review any
disagreement before trusting either result. Changed prompts or label choices
require a separate panel.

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
