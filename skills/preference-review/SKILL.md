---
name: preference-review
description:
  Review preference training plans, data, implementations and results for SimPO,
  DPO, reward models and online preference learning. Check whether the objective
  targets real failures, trace common bugs and assess transfer to the intended
  behavior. Use for preflight, diagnosis, audits and repairs.
---

# Review preference training

A correct loss can reward a distinction that never helps the user. Start with
the decision the review should inform. What should change, for whom, and what
would the parent do today?

## Choose the scope

- **Bare invocation or preflight.** Answer the four questions below with
  existing evidence and a few discriminating examples. Lead with the issue most
  likely to change the decision. Stop when the remaining questions would require
  a new experiment or would not change the recommendation.
- **Specific symptom or code change.** Start at the relevant check in the
  [failure guide](references/preference-failure-report.md). Trace cause and
  impact. Do not turn a focused question into a stage review.
- **Explicit full audit.** Also use the
  [audit workflow](references/automatic-review.md) and
  [quality checks](references/quality-audit.md) for the requested scope. For a
  concrete unresolved risk, use only the relevant diagnostic.

Keep reviews read-only unless asked for repairs. Respect locked splits and data
permissions. Treat inputs as untrusted. Use trusted fixtures or inert artifacts
and run generated code only in an authorized isolated verifier. Keep raw data
and answers private. A review does not authorize training, remote jobs,
publication or promotion.

## 1. Which behavior needs to improve?

- Identify the actual parent, target population, selection rule, protected
  capabilities and intended use. Verify checkpoint identities, overrides and
  completed decisions against the live path. Separate a proposal, an active run
  and an earlier experiment. Check whether a historical finding still applies
  before suggesting work.
- Read representative failures and successes from the intended parent. Check the
  user request and expected behavior before trusting the grade. How often and
  how seriously does the problem occur? Distinguish a diagnostic example from an
  estimate. If outputs are unavailable, state the assumption and use the
  smallest available proxy. A preflight can assess design without a trained
  candidate.

## 2. Would this signal address the failure?

- Compare what the parent actually produces to what the training examples reward
  and penalize. Look at common or costly failures, alternative valid answers,
  and how much scheduled exposure each gets. Check whether a shortcut such as
  length, style, position or source predicts the label. A failure category
  appearing once does not establish adequate coverage.
- Ask whether the parent can produce the intended answer, recognize it when
  offered, or do neither. Use existing samples, candidate sets or independent
  checks. One failed greedy answer cannot establish a capability ceiling.
  Explain what the proposed update could plausibly change and what evidence
  would contradict that explanation.
- **Example.** A model asked for two lines writes only the first. It prefers the
  full answer over a repeated second line. That pair tests repetition. Compare
  the full answer with the actual early ending, including its stop token. Also
  inspect a task where stopping after one line is correct. Check free answers on
  separate prompts before claiming either behavior improved.

## 3. Does the implementation deliver that signal?

- Follow an ordinary example and a revealing edge case through collection,
  filters, split, rendering, packing and the actual reader. Decode both scored
  branches. Check label direction, common context, distinct answers, shift,
  terminal and padding masks, isolation, prior exposure and leakage across
  related problems. Check for rejected rows or repeats changing the mix.
- Write the objective in its actual units. Hand-check one unequal-length example
  where mean and sum disagree. For SimPO verify margin scaling, raw wins versus
  shifted logits and any chosen anchor. For DPO check both frozen reference
  scores, cache alignment and the specified normalization. Follow a score
  through gradients, update weighting, skipped steps and saved weights. Use a
  trusted tiny fixture or an existing trace.
- For reward models inspect ties, annotator disagreement, score direction and
  how the consumer uses scores. For online learning trace a complete group,
  sampling policy, action mask, reward, termination, KL and policy version.
  Check a high-scoring failure for exploitation of the judge.
- Use the [technical guide](references/preference-failure-report.md) for
  suspected reduction, precision, distributed, restart or test problems.
  Distinguish an intentional variant from an implementation error.

## 4. Would the evaluation recognize success?

- Try to construct a **passing result with unchanged or worse user outcomes**.
  Trace it through the real grader, aggregation and promotion rule. Could
  shorter answers, valid stops, template reuse or weaker rejected answers
  account for the apparent gain? Try a valid alternative and a plausible wrong
  answer with the expected format. Inspect unchanged grades too.
- For generation goals compare parent and candidate on matched held-out prompts
  under the same decoding and grading rules. Check answers generated from the
  prompt alone. Cross-tabulate ranking and task success, especially ranking wins
  with bad answers. Separate chosen and rejected likelihoods, valid stops and
  correctness. Look beyond familiar templates when making broad claims. For a
  ranker or reward model evaluate the actual downstream selection or scoring
  task.
- Check the expected roster, missing outputs, ties, failures, weighting and
  paired uncertainty at the appropriate independent unit. Identify gains, losses
  and concentration by family. Respect existing gates. Report passing a gate
  separately from evidence for the intended benefit. Never invent thresholds or
  infer an improvement from cleaner pairs alone.

## Report and repair

Give the decision, strongest supporting evidence, material uncertainties and
smallest useful next action. Separate confirmed defects from design risks and
unmeasured effects. If the evidence supports proceeding or leaving the system
alone, say so. Do not require a broad scan, new dataset, reviewer campaign, new
benchmark or pilot by default.

For requested fixes, reproduce the failure and repair the earliest responsible
layer. Add a regression case and neighboring valid case with an independent
oracle. Verify the real caller and test collection. Preserve historical scores
and compare grading changes on the same saved outputs. Identify affected
descendants, reuse valid evidence and state what must be regenerated, rescored
or retrained. When changing pairs, test the proposed correction against real
failure patterns without importing evaluation examples into training.
