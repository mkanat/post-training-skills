---
name: sft-review
description:
  Find common supervised fine-tuning (SFT) mistakes in LLM data, labels,
  training, checkpoints, inference, evals and tests. Diagnose regressions and
  suspicious metrics. Use for preflight checks, code review, targeted repairs,
  proposed recipes and in-depth corpus audits.
---

# Find common SFT mistakes

Start with a specific question. What behavior should this model learn, and where
could the implementation silently reward or report something else?

## Choose the scope

- **Bare `$sft-review` or preflight.** Check the active path below for common,
  consequential mistakes. Start with local evidence and small trusted examples.
  Cover all three traces where possible. A few examples can demonstrate a bug
  but cannot estimate a population defect rate.
- **Specific symptom or change.** Start at the symptom in the
  [failure guide](references/sft-failure-report.md#how-to-use-this-report).
  Follow the smallest trace that can distinguish the likely causes. For example,
  if a score changed after a grader edit, rescore the same saved outputs before
  investigating training.
- **Explicit full audit.** Cover the requested components in depth. Use the
  [extended checks](references/extended-checks.md) for the pipeline and the
  [corpus workflow](references/automatic-review.md) for a full data audit. For a
  full end-to-end audit do both.

Respect the user's goal, budget and project requirements. Keep findings-only
reviews read-only. Use private scratch space for diagnostics. Before executing
any loader, builder, test discovery or grader that could run dataset code,
[check isolation](references/automatic-review.md#check-the-execution-boundary).
Treat examples and model output as untrusted. Use inert artifacts or trusted
fixtures if execution would be unsafe. Preserve held-out and locked boundaries.
A review does not authorize paid jobs, data uploads, training or release.

## Identify what governs the decision

Before choosing examples, identify the run, checkpoint and evaluation version
relevant to the question. Cross-check the configured selection path against
completed results and any superseding decisions. A default, a recent file or
a high score alone cannot tell you which model was selected. If sources
conflict, report the discrepancy and limit claims to the version verified.

For a defect in an older artifact, check whether the current path inherits it
or a decision still depends on it. If a replacement already addressed it,
cite that evidence and move on. Recommend repair or rescoring only for an
affected decision or an explicit historical investigation. For example, test
a false positive against the replacement grader if it still handles that task.

## Check the active path

Read the actual entry point, effective configuration and any run receipts.
Identify the intended task, parent, tokenizer and template, split, supervised
spans, weighting unit and selection metric. Check overrides and the checkpoint
actually loaded. Prefer artifacts from the relevant run. Distinguish an
unexercised code path from observed behavior.

### 1. What does a training example reward?

- Start with an ordinary example from a major source and one revealing edge
  case, such as a long answer, packed boundary or second assistant turn. Derive
  the expected answer from the request first. Check correctness, constraints,
  reasoning, history and tool results where relevant. Include examples that
  passed existing checks. Use the
  [individual check](references/reviewer-reliability.md#individual-check).
- Follow a record through the real renderer, tokenizer, truncation, padding,
  packing and collator. Decode the actual supervised tokens beside the input
  tokens predicting them. Check exactly one shift, role masks, first answer
  token, end marker and padding. Compare training and serving prefix IDs. Check
  attention and target boundaries against the intended packing policy.
- Look for split leakage by underlying problem, near copies and shared answers.
  Compare intended proportions with actual scored exposure, including drops,
  repeats and sampling weights. Look for repeated answer patterns dominating
  apparently different prompts. Report what you could measure.

### 2. Does an update optimize that objective?

- Check the model or adapter being optimized, trainable parameter membership,
  learning rate at the step, gradients, skipped steps and actual weight change.
  Use an existing update trace or a tiny disposable local fixture when safe.
- Compute an independent expected loss sum and denominator. For token weighting,
  microbatches with one and nine supervised tokens should contribute in that
  ratio. Check accumulation, distributed reduction and partial final batches
  where used. Respect intentional example weighting.
- Verify that the evaluated checkpoint includes the learned weights. When a
  restart or export is involved, compare the saved cursor, optimizer and
  schedule or compare in-memory and reloaded predictions, as appropriate.

### 3. Does the evaluation measure the intended behavior?

- Trace a held-out request from prompt alone to raw output IDs, stop reason,
  visible answer, grader, aggregate and checkpoint decision. Check for leaked
  answers, missing or duplicated cases and quiet exclusions.
- Try a valid alternative and a plausible wrong answer. Inspect passes as well
  as failures. Change a relevant input and check whether a stock response still
  passes. If most scores are zero or perfect, inspect actual responses and
  individual requirements before interpreting the headline.
- For comparisons, pair the same prompts under the same decoding and scoring
  rules. Distinguish the starting checkpoint from the incumbent. Check whether
  the headline omits a goal or hides a regression. Use existing independent
  evaluations and saved outputs first. Report a changed test separately from a
  changed model.

For each trace, check whether a test could catch the mistake. Derive the
expected result independently of the production helper. For example, when
padding and end-of-turn share an ID, construct a short padded answer and a
longer neighbor. Verify that real terminal positions receive their intended loss
and padding receives none. Counting tokens with that ID would miss the
distinction.

## Decide whether to go deeper

Expand when a concrete risk, explicit request or decision requires stronger
evidence. Choose the smallest useful next check.

- A missed or repeated defect warrants checking its generator or source and
  nearby accepted cases. Use the [corpus audit](references/corpus-audit.md) to
  estimate prevalence and
  [reviewer calibration](references/reviewer-reliability.md) when relying on
  judgments at scale.
- For a recipe change, compare what training gains and loses by behavior,
  difficulty, source and scored exposure. Check whether filters drop hard but
  useful examples. Use the [pre-build workflow](references/prebuild.md) for
  in-depth admission checks before building. Use the
  [comparison guide](references/comparisons.md) when deciding whether to replace
  a model or when cleaner data and model results disagree.
- For precision, optimizer, recovery, performance or grader concerns, use the
  relevant [extended checks](references/extended-checks.md). Compare measured
  throughput and cost with the incumbent when reviewing a launch plan.

Do not make a bulk scan, new benchmark, reviewer campaign, numerical stress test
or training pilot a routine prerequisite. Stop when the requested question is
answered or the remaining uncertainty requires unavailable evidence. Honor
existing project gates. Do not invent new release thresholds.

## Report and repair

Lead with the most consequential confirmed problem. Give the location, trigger,
expected and actual behavior, reach and smallest useful fix. Separate confirmed
defects, risks and untested possibilities. State what was checked and any
material gaps. If nothing material was found, say so with the scope. Do not
certify the corpus or predict a training win from this check.

For requested repairs, fix the earliest responsible boundary. Add a regression
case that fails before the fix and a neighboring valid case that still works.
Verify the real path, report skips and identify stale data, scores or
checkpoints. Reuse valid evidence. Explain what actually needs rerunning.
