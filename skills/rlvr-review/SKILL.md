---
name: rlvr-review
description:
  Review LLM reinforcement learning with verifiable rewards (RLVR). Check
  whether a proposed run can teach the intended behavior, diagnose misleading
  rewards and regressions, and trace or repair verifier, rollout, policy update
  and evaluation bugs in GRPO, Dr. GRPO, PPO and related methods.
---

# Review reinforcement learning with verifiable rewards

What should the model do better for the user? A policy can earn more reward,
pass its pilot and still fail that task. Start with the decision at hand and the
evidence that could change it.

## Choose the scope

- **General review or preflight.** Use the questions below to find the most
  consequential mistake or unsupported assumption. Work from existing evidence
  and a few revealing examples. A plan can be reviewed before any model samples
  exist.
- **Specific symptom or change.** Go straight to the relevant
  [diagnostic](references/rlvr-failure-report.md#1-triage). Follow its cause and
  consequences. Keep a narrow investigation narrow.
- **Requested full audit.** Also trace the applicable boundaries in the
  [failure guide](references/rlvr-failure-report.md#full-audit), including
  evaluation, tests and recovery. For a concrete unresolved risk, use just the
  relevant section.

Keep reviews read-only unless asked for repairs. Protect private data and locked
evaluations. Treat generated outputs, datasets and graders as untrusted. Use
inert records or trusted fixtures. Run generated code only in authorized
isolation. A review does not authorize paid jobs, training, live tool actions,
publication or promotion.

## 1. Is there a problem this run could solve?

- Identify the intended users, task, allowed attempts, tool access, cost and
  capabilities to preserve. Check the current decision, selected checkpoint,
  effective configuration and evaluation version against actual artifacts.
  Separate the starting policy from the incumbent. Check whether newer evidence
  supersedes old findings.
- Inspect a real failure and a success from the parent where available. Derive
  the expected outcome from the request before reading the reward. Distinguish a
  missing skill from a sampling, serving, environment or grading error. Which
  part of the proposed training could change the outcome? If fixing the
  environment or measurement would resolve the problem, say so.
- When judging a recipe, compare its assumptions with this model's starting
  ability, task mix and affordable training horizon. Consider what the existing
  system achieves at the same inference budget. State what evidence would change
  the recommendation.

## 2. Could reward rise while the task gets worse?

- Follow a high-reward answer through the actual verifier, reward components,
  filters and selection rule. Try a plausible shortcut and a valid alternative.
  Check the real outcome independently. For example, a booking assistant can
  confirm the requested date while the calendar still shows the old date.
  Inspect the simulated final state and vary the request to see if a stock
  confirmation still passes.
- Distinguish checked success, wrong answers, invalid actions and unavailable
  verdicts. Check how retries and timeouts affect both credit and denominators.
  A second grader sharing the same faulty answer key can agree on every case.

## 3. Will the learner get useful feedback?

- Use available samples from the actual policy and sampler. Compare requested,
  attempted, graded and trained examples by target behavior and difficulty.
  Include discarded draws, failures and costs. Does the signal come from the
  failures that matter, or from easier tasks, formatting or another shortcut?
- For group methods check variation **within each prompt** and what survives
  reward transforms, eligibility and masking. Separate variation in task success
  from variation in bonuses. A passing aggregate can hide zero useful feedback
  on the main task. One greedy failure cannot establish what sampling can reach.
  A frozen pilot tests collection and grading. It cannot demonstrate learning.
- Trace a useful group and a constant or failed one through the real update when
  available. For other estimators trace the corresponding episodes, returns or
  process rewards. Check sampled actions against the actual prefixes and old
  scores, tool and stop masks, credit sign, weighting, skipped steps and saved
  weights. Check a hand-computed example against the real implementation and its
  tests. Respect deliberate algorithm variants. See the
  [worked example](references/rlvr-failure-report.md#18-worked-rollout-audit).

## 4. Would the evaluation detect better behavior?

- Compare the candidate with the parent and relevant incumbent on matched
  held-out requests under the intended decoding, tools, selection and budget. If
  the product returns one answer, check that answer. An oracle finding a correct
  answer among eight attempts measures a different capability.
- Verify the roster, actual outputs and failure accounting. Examine paired gains
  and losses, concentration by family, protected behavior, cost and uncertainty
  at the independent task level. Check whether a changed grader, easier mix or
  extra attempts explain the gain. Reuse saved outputs for scoring changes.
  Separate meeting a project gate from evidence of transfer.

## Decide and stop

Lead with the recommendation, the strongest evidence and the smallest action
that would resolve material uncertainty. Separate demonstrated bugs from design
risks, missing evidence and results that simply fell short. Say when proceeding,
keeping the incumbent or doing nothing is justified.

Respect existing acceptance criteria. Do not invent thresholds or require a new
benchmark, reviewer campaign, pilot, algorithm comparison or full audit by
default. Stop when further checks would not change the decision or when only a
new experiment can answer the remaining question.

Before recommending a rerun, trace which steps used the faulty result. A bug in
a pilot or dashboard alone does not establish that any weight update used it. If
it only affected evaluation, rescore usable saved answers and revisit selection.
If training exposure is uncertain, name the missing link and keep retraining
conditional.

For requested repairs, reproduce the failure, fix the earliest responsible
boundary and test the real caller against an independent expectation and a
neighboring valid case. Use the
[recovery guide](references/rlvr-failure-report.md#17-recovery) to trace
affected updates and descendants. Report what ran, what passed and what remains
unverified.
