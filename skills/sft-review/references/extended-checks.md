# Extended SFT checks

Choose sections relevant to the evidence or requested audit. The numbered
references point to the [failure guide](sft-failure-report.md). Keep the
[execution boundary](automatic-review.md#check-the-execution-boundary) in force.
Use disposable fixtures for fault injection. Never interrupt a live run to test
recovery.

## Repeated passes and rebuilds

Trace the last batch of one pass and the first of the next, including after a
resume. Check that permutation moves masks, metadata and domain attribution with
their examples. Reconcile discarded tails, unique targets and repeated exposure.
For independent rebuilds, [compare ordered inputs](automatic-review.md) and
check prior failures separately from a fresh blind sample.

## Distributed loss and optimizer state

Use the CPU reference in §15 to check the sum and denominator in §05. Compare
preclip gradients for a single batch against unequal microbatches and ranks.
Include a partial tail and a rank with zero local labels. Account for framework
scaling and whether the reducer sums or averages. Inject a nonfinite value
during the final optimizer step and check weights, moments, counters and saved
state after the step.

## Precision, compilation and throughput

- Trace actual operand types through autocast, matmul and calibration. Check
  cache invalidation after a policy change. Expect rounding differences across
  precisions. For surprising discrepancies, repeat with identical weights,
  moments, RNG and precision after warmup. Compare gradients and losses. For
  unstable fused reductions, try exactly representable small sums at the failing
  shape against a direct reference (§07).
- Replay two different masks consecutively through captured backward passes.
  Compare outputs, accumulated gradients and the next update to direct calls.
  Inspect saved tensors at the real training shape. Measure memory during
  backward, capture and replay to verify activation checkpointing and capacity.
- For an authorized pilot, use the real continuation state. Compare packed
  positions and supervised tokens per device-second, warm and end to end, and
  cost per million supervised tokens against a comparable run. Investigate
  microbatch size, scored positions, kernels, startup and checkpoint overhead.

## Recovery and budget (§16)

Exercise deadlines before and during a step and between the save check and next
fetch. Simulate interruption between saves and loss of acknowledgement after a
durable save. Check lineage, cursor, counts, RNG and optimizer state. Compare
the next update to uninterrupted training and exported predictions to in-memory
predictions. Check automatic worker replacement even with retries disabled.
Count replayed updates once and charge all attempts. Rehearse each reservation
including cold starts, partial calibration, verification, timeouts and shutdown.
Preserve evidence from each failed attempt.

## Evaluation changes (§12–15)

Trace each required checkpoint through dispatch and selection. Distinguish the
training parent, retention reference and incumbent. For optimized decoding,
confirm which path ran and compare several steps against direct calls with a
partial batch, early stops and seeded sampling. Check full-workload memory and
time. Inspect passing answers for generic filler by changing a meaningful input.
Use independent expected values and verify that a known defect fails.
