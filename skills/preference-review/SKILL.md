---
name: preference-review
description:
  Review, diagnose, and repair LLM post-training preference steps such as SimPO,
  DPO, reward modeling, and online preference learning. Use for audits,
  regressions, or fixes involving pair and label quality, training dynamics,
  checkpoint comparisons, transfer from ranking to generation, promotion or the
  tests that establish correctness.
---

# Preference review and repair

Follow the user’s scope. For a review, report findings without editing. For a
repair, reproduce, fix and verify the affected paths, including the tests and
evaluators themselves. A broad stage review includes upstream inputs and
downstream consumers even when the loss looks correct. Keep unrelated stages and
user changes intact.

Use the [failure report](references/preference-failure-report.md) as a
diagnostic guide. Start with its first-checks table and use the numbered
sections below as needed. See Section 13 for a worked example of diagnosing
incorrect DPO scores after a cache reload. Check the live checkout and effective
run configuration before relying on defaults.

## Get the evidence for the decision

For a run diagnosis, data quality audit or full review, use the
[quality audit](references/quality-audit.md) and its
[local tools](scripts/audit_preferences.py). A narrow code question may only
need a fixture. Do not require training artifacts for an unrelated check.

1. Inventory the authorized local evidence first. Read manifests and verify
   identities and contents. Distinguish training pairs from SFT demonstrations,
   scores from generations, and summaries from individual results.
2. **Stop at a missing dependency and ask the user.** Name the exact run,
   artifact or fields, what they decide, what you already have and a smaller
   safe substitute. Request a path or an in-place export. Wait before doing the
   dependent work. Continue independent checks. Never assume missing evidence is
   unavailable or silently substitute a different parent, run or split.
3. Keep a private record of supplied paths, digests, completed checks, pending
   requests and limitations. On resumption verify new evidence and rerun
   affected analyses. If evidence was never recorded or cannot be shared, bound
   the claim and specify the minimum instrumentation for the next run.

For a full review, test simple label shortcuts, diversity and leakage, compare
the parent and available checkpoints on the same pairs, and check whether
ranking gains transfer to independent generation. Report what improved on each
branch, failed stops, lost capabilities and uncertainty. Record which checks
remain untested. Keep raw examples local and out of version control.

## Establish what ran

- Identify the intended behavior, failing claim, parent, method and variant,
  dataset and split, selected checkpoint, metric and decision rule. Separate
  design intent, code behavior and evidence from an actual run. Trace
  configuration through overrides, dispatch, worker, resume and export. Look for
  a skipped stage, ignored flag or stale artifact. See Sections 1 and 10.
- Write the per-example objective with units, sign, masks, reductions, gradient
  paths and update denominator. Name each policy, reference, judge and baseline
  and when it changes. Distinguish intentional variants from defects. For a new
  method derive cases from its own equation.
- Prioritize data corruption, leakage, wrong gradients, invalid comparisons and
  bad promotion decisions. Treat a tuning hypothesis as an experiment until
  there is evidence. Use local fixtures where possible. Keep costly training,
  remote execution and changes to published artifacts within the user’s
  authorization.

## Trace the affected path

For a full review cover each applicable step. For a targeted issue follow it far
enough in both directions to establish cause and impact.

1. **Trace one real example or a minimal faithful fixture.** Follow both
   branches or the complete rollout group from source and labels through split,
   rendering, packing, persisted bytes, reader and batch order. Decode the
   actual scored targets with positions and counts. Check common context,
   orientation, distinctness, stops, leakage and branch isolation. Reconcile
   rejected and scheduled rows by reason and source. See Sections 2–3.
2. **Check scores independently.** Compare a standalone, high-precision forward
   and hand calculation with the production path. For SimPO use the
   unequal-length fixture in Section 4.2. Test absolute γ vs γ/β, raw win vs
   shifted margin and the optional chosen anchor. For DPO compare both reference
   branches, sums vs means, unchanged reference after an update and live vs
   shuffled cached rows. See Sections 4–6.
3. **For feedback and online methods**, verify reward and judge behavior on
   known outcomes, action alignment, policy version, sampler replay, group
   membership, clipping, KL, termination and zero-signal behavior. Keep
   proposal, reward, policy and independent evaluation distinct. See Sections
   7–8.
4. **Follow one update.** Compare values, gradients, trainable parameter
   changes, optimizer state and logged metrics. Check uneven microbatches and
   ranks against one logical batch, skipped updates and uninterrupted vs resumed
   execution as applicable. See Sections 9–10.
5. **Reconstruct evaluation.** Start from the expected roster, join raw results
   by stable IDs and recompute eligibility, ties, failures, weighting, paired
   uncertainty and promotion independently. Check that generation, grading,
   reports and the next stage use the intended artifacts. Distinguish held-out
   pair ranking from generated quality. See Section 11.
6. **Audit the tests.** Check collection and actual imports, fixture realism,
   independent expected values, failure assertions and production wiring. Try to
   make a plausible defect pass. Use Section 12’s matrix and boundary cases.

## Repair and verify

- Capture a minimal failing example or a direct contradiction with the intended
  contract. Locate the first incorrect transformation. Prefer a regression test
  that fails there before changing the implementation. If the test is wrong,
  establish the correct expectation independently.
- Fix the cause and its consumers. Update affected schemas, cache identity,
  metrics, evaluation and test coverage together where needed. Preserve valid
  variants. Avoid hiding failures through dropped cases, relaxed gates or
  regenerated snapshots.
- Rerun the reproducer, a neighboring valid case and relevant integration
  suites. Check the result through a real caller. Use Section 12.3 to identify
  invalid descendants and the earliest clean restart point. Distinguish verified
  code fixes from results requiring new data, rescoring or retraining.
- Lead with consequential findings or fixes. Give file and symbol or line,
  triggering conditions, observed vs expected behavior, evidence and impact.
  State what ran, what passed, remaining uncertainty and which previous claims
  or artifacts can still be trusted. If no defect is confirmed, describe
  coverage and gaps.
