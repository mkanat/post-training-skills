# Extended SFT checks

Choose sections relevant to the evidence or requested audit. The numbered
references point to the [failure guide](sft-failure-report.md). Keep the
[execution boundary](automatic-review.md#check-the-execution-boundary) in force.
Use disposable fixtures for fault injection. Never interrupt a live run to test
recovery.

## Find the first divergence

Choose the smallest relevant trace. Follow it upstream and downstream when
shared code, fixtures or cached artifacts could spread a defect.

1. **Demonstration to target.** Inspect a real or sanitized example before and
   after filtering, rendering, packing, serialization and collation. Compare
   actual training and serving prefix IDs. Tabulate predictor index, target ID,
   role, segment, visibility and loss weight at boundaries. Check first answer,
   terminal, tool result, padding and truncation. Confirm exactly one shift by
   inspecting the loss consumer. Reconcile group overlap, rejected rows and
   scheduled versus stepped exposure. For repeated passes, count distinct
   supervision and total exposure separately. Trace the loader before and after
   a pass boundary, including the first update after resume. Verify any
   permutation at the intended unit, exclusion of unused tails and alignment of
   loss masks, metadata and per-domain attribution.
2. **Target to update.** Independently compute a tiny expected sum and
   denominator. Compare preclip gradients for one batch versus unequal
   microbatches and ranks, including a partial tail or zero local labels.
   Determine whether the reducer sums or averages and what the framework already
   scales. Check active optimizer parameters, LR used, finite gradients, actual
   delta and skip behavior. Check weights, moments and counters **after** the
   last step, including a synthetic nonfinite injected by the optimizer.
   Exercise deadlines immediately before a step, during a step and between the
   last save check and the next batch request. A resumable stop must agree with
   its durable cursor, token counts, RNG state and orchestrator. Compare the
   next update to an uninterrupted run and exported predictions to in-memory
   predictions. Trace actual operand dtypes, autocast, matmul and compiler
   settings through calibration and training. Disabling FP8 can leave BF16
   enabled. Invalidate calibration and compile caches when the execution policy
   changes. Trace activation checkpointing through the actual sequence-length
   and compilation branches. Inspect saved tensors with the training shape and
   measure peak memory during backward, graph capture and replay. A shape
   estimate cannot establish device capacity. On a fixed parent probe compare
   actual probability changes to a higher-precision reference, including small
   differences lost to a large common term (§07). Check that the last trusted
   boundary has matching weights, progress and probe evidence after a restart.
   Preserve each failed segment separately. For captured backward passes, run
   consecutive replays with different action masks. Compare both outputs and the
   accumulated gradients with direct calls. Check where the gradient buffers are
   cleared and verify the next update too. A single clean replay can miss a
   stale buffer or a reset between microbatches.

   Before scaling, compare a capped pilot with the last successful run on
   comparable hardware. Recover the actual launch settings and bills. Report
   packed positions and supervised tokens per device-second, both warm and end
   to end, plus cost per million supervised tokens. Explain large gaps even if
   the new estimate fits the budget. Check microbatch size, scored positions at
   the output layer, kernel selection and repeated startup or checkpoint costs.
   Pilot a continuation from its real optimizer state. Expect rounding
   differences across precisions. To isolate a surprising discrepancy, replay
   the same batch with identical weights, moments, RNG and precision after
   warmup. Account for expected nondeterminism. Compare gradients as well as
   losses. If a fused operation varies on identical inputs, try small integer
   operands with exactly representable intermediate sums and a direct reference
   at the failing shape. This can expose a faulty reduction even when forward
   scores agree.

   For a cost-limited run, rehearse launch and recovery against the complete
   remaining comparison. Test partial calibration, stale attempts and cold
   control checkpoints (§16). Rehearse each successive reservation with real
   timeout, shutdown and verifier allowances. A total of expected runtimes can
   fit even when the next job cannot start. Simulate loss of the worker response
   after a durable save. Verify the checkpoint pair, progress receipt and
   lineage before reuse, and reconcile spending separately. Also interrupt
   between saves. Check for automatic worker replacement, including when
   application retries are off. Verify the new worker starts at the committed
   cursor. Charge both attempts and count replayed updates once in the final
   trajectory (§16).

3. **Request to verdict.** Replay a held-out item from prompt alone. Inspect raw
   IDs, stop cause, visible parse, semantic verdict, aggregation and selection.
   List the checkpoints required for each panel and follow each through
   dispatch, scoring, storage and selection. A training parent, retention
   reference and current incumbent can be three different models. Compare
   candidate and incumbent by stable item ID under one protocol. Account for
   missing, duplicate, empty, malformed and failed cases. Test graders with both
   a valid alternative and a plausible wrong answer. Inspect output from both
   models on passing cases too. Look for repeated items, generic filler and
   responses that ignore changes to the input (§13). Keep generated code inside
   approved isolation. When changing decoding for speed, compare direct and
   optimized runs over several steps, including a partial batch, early stops and
   seeded sampling. Verify the optimized path actually ran. Recheck time and
   memory with the full evaluation workload (§12).
4. **Test to contract.** Review tests as potential sources of error. Check
   independent expected values, real path coverage, skipped cases, stale
   snapshots and permissive mocks. Use §15 for differential tests and its
   executable CPU reference for the loss and gradients in §05. A green suite or
   falling loss alone cannot validate the pipeline.

## Repair and verify

- Prioritize leakage, wrong targets or updates, corrupt state and invalid
  verdicts by impact and reach. Give each confirmed defect a minimal
  counterexample or concrete code trace. Distinguish design risks and untested
  hypotheses from defects. Avoid prescribing a masking policy, hyperparameter or
  architecture without evidence.
- Reproduce the failure when feasible. Test the observable result with an
  independent oracle, a failing example and a neighboring valid case. Check that
  the test would fail with the defect present. Avoid assertions about
  implementation details. Add validation only where a concrete failure or
  contract requires it. Repair the earliest responsible layer and affected
  consumers, including tests or evals. Preserve versioned historical scoring
  when needed. Never loosen a gate to hide a regression.
- On a repaired corpus, use `--prior-review` with each available authorized
  review of the earlier data. Check failed programs and other targets under new
  prompts. Separate these regression checks from held-out overlap and a fresh
  blind sample.
- For rebuilds intended to reproduce the same data, use the
  [build comparison](../scripts/compare_builds.py) in the automatic workflow.
  Check ordering, repeated records, scored targets and split membership.
- Rerun the focused check and relevant integration tests. Verify actual
  collection and report skips. Use a small deterministic local fixture when full
  execution is unavailable. State which distributed, hardware or behavioral
  checks remain unverified.
- Follow §16 to identify stale builds, caches, scores, checkpoints and
  downstream decisions. Recover from existing evidence where sufficient. Keep
  original results distinguishable from corrected results.

Lead with material findings or verified changes. Include location, trigger,
expected versus observed behavior, impact, repair and test evidence. State
remaining risks, what must be rescored, regenerated or retrained, and limits on
causal claims. If no defect is confirmed, give coverage and gaps.
