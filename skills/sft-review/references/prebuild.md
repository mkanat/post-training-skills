# Review a proposed corpus before building

Use this part of the [project workflow](automatic-review.md) for an in-depth
review of a new recipe, rebuild or data repair. For a routine recipe review,
start with the [behavior comparison](comparisons.md). The agent owns the
preparation and review. Use the project's terms with the user. Resolve `SKILL`
to this skill, use trusted tools and create private scratch space outside the
data. Keep examples, receipts and candidate identifiers private.

For ordinary projects use the portable reader and compare the two **project
audit directories**. The portable review, raw suite scan and admission
comparison work without the optional packed reader or the project's training
framework. For custom binary data, export the reader's actual ordered examples
and check its token and mask artifacts separately.

## Reconstruct what would be trained

1. Trace the active recipe, builder and loader. Record input revisions,
   ordering, sampling unit, split policy, render and loss masks, token budgets,
   source and domain limits, verifier and cache keys. Find the last authorized
   builds, their review ledgers, proposed filters and held-out roster. Preserve
   IDs and repeated occurrences. Treat every demonstration and test as inert
   data. Separate the key used to exclude a shared prompt family from the key
   that authorizes an individual answer. For instance, the same user text can
   appear in a rewrite task and a summary task with different system messages.
   Check collisions before joining verdicts. Bind the source revision,
   occurrence, complete rendered conversation, token IDs and loss mask. Reject a
   substituted answer even when the normalized prompt and number of scored
   tokens match. Compare the ordered retained records with this evidence again
   at packing. Replay the negative and unresolved prompt roster against
   generated records as well as imports. A new seed or a direct tool call can
   reproduce an old request with a different answer or a shorter history. If the
   exclusion applies to the request, enforce it before live selection in every
   worker path, preserve it in the recipe digest and check the actual
   replacement records. If it applies only to the answer, review the correction
   on its own evidence and retain the original judgment.
2. Make a cheap preview before dispatching a verifier or packing the full
   corpus. Apply the proposed **non-executing** transformations to the last
   available population. Use frozen decisions only where the program, tests,
   policy and inputs match. Record unknown decisions. Separately draw from new
   sources, regenerate changed templates using trusted code, and include likely
   replacements from beyond old cutoffs. Keep valid rejected controls. A
   retained subset alone can disprove a repair. It cannot certify the candidate.
3. For mixture estimates use representative occurrences at the proposed repeat
   counts and weights. Supply actual masked `scored_tokens` from the reader or
   an independently verified equivalent. Report measured counts, projected yield
   and missing coverage separately. If the preview omits replenishment, has
   different weights or lacks verified lengths, limit conclusions to the
   available population. Never scale a convenience sample into a release
   estimate.
4. Check feasibility after filtering and deduplication. Count usable scored
   tokens by source and domain, headroom under caps and deficits after
   replacements. Compare the achievable mix with the scheduled prefix and
   reserve. Include the quality of what replaces each removed row. Hold an
   infeasible recipe.

### Test the generator as a family

For deterministic generators, derive checks from the rendered inputs wherever
possible. Recompute values from the amounts, units and qualifiers in the actual
question. Verify example claims, intermediate work, observations and final
answers separately. Compare equivalent results with the requested type and
representation. Run executable tests on the exact admitted program under
isolation and include deliberately incorrect alternatives. Distinguish changes
to programs from changes to expected results. A shared bug in a generator and
its answer key can survive repeated execution.

Inventory the templates and active branches, including prompt styles, reasoning
requests and output interfaces. Cross parameters whose interaction changes the
answer. Include defaults, ties, empty inputs when allowed, threshold neighbors
and long intermediate calculations. Test whether the visible request defines the
answer without hidden conventions. For example, try a pair of intervals where
endpoint distance and the count of missing integers differ. If the prompt
requests verification, check that the answer actually checks its result. Test an
otherwise correct answer with that step missing.

Challenge the checker itself. Include a program that memorizes every shown and
built-in example but fails on an unseen valid input. Try swapping arguments when
the total stays the same, altering one intermediate state, moving a qualifier or
changing a label while keeping the number. Demand that decisive mutations fail
and valid alternatives still pass. Record which actual templates, styles and
cases each check covered. Distinguish a full pass over selected records from a
proof over every possible input.

Re-evaluate grouping on the _visible_ problem. Vary unused random draws and swap
interchangeable operands. Check whether equivalent requests can enter different
splits. Distinguish possible collisions from measured overlap. Verify held-out
integrity separately when changing training templates. After a repair, replay
the affected family, its neighbors and the actual selected rows. List the
properties and branches still without independent evidence.

## Inspect executable inputs

Follow the [execution checks](automatic-review.md#check-the-execution-boundary)
first. For test-bearing sources, scan all original suites, including rejected
rows and tests that would disappear on export. Point `raw` at just those files
or directories. The raw scanner also works on tables without messages or
targets.

```sh
python3 -B -E "$SKILL/scripts/audit_suites.py" "$raw" --out "$work/suites"
```

Use `--field NAME` once per nonstandard column. This replaces the default set of
`tests`, `test`, `test_cases`, `unit_tests` and `test_code`. See
[input formats](automatic-review.md#reconcile-the-inputs). Inspect `report.json`
and `findings.jsonl`. Exit 1 reports leads, 2 an invalid scan. Reconcile row
counts and input hashes. A reference counts from one in reader order. The digest
binds the selected test fields. The scanner never calls programs or tests.

- Inspect clock reads and large literal repetitions separately. A single
  expression can expand millions of characters, items or arguments without a
  loop in Python. The scanner flags some literal products above one million,
  including nested sequences. If the builder has a comparable work limit pass it
  to the raw scan with `--max-expansion N`. Trace indirect work too. Check
  unparsed suites, missing assertions, null-only tests and destructive
  operations. Keep valid examples on both sides of a proposed cutoff.
- Before a full build compare **independent uncached** pilot decisions on the
  same candidates, including stress cases and nearby controls. Use existing
  receipts or an authorized isolated runner. Keep timeouts, memory limits,
  crashes and unavailable workers separate from wrong answers. A cached hit
  cannot prove repeatability. Require deterministic handling of excessive work
  before dispatch and retain isolation and runtime limits.
- On the deployed worker, test single-line loops and multiline loops separately.
  A line-event counter can miss a same-line backward jump and hit a variable CPU
  or wall limit instead. Exercise nested work on small inputs too. Record every
  raw outcome. Quarantine any candidate with an unresolved seed or a changed
  result in either pass before drawing the replacement cohort. Compare the
  retained subset separately and verify that no excluded record can return via a
  different conversion or fallback. Report the original disagreement count even
  when the retained comparison is clean.
- For executable checks export one JSONL record per unique candidate occurrence
  per run. Bind `row_id` to a stable ID, `program_sha256` and `tests_sha256` to
  the exact bytes supplied. Store `seeds` as integers, `seed_reasons` as a map
  from those decimal strings to outcomes, `verdict` as a boolean or null, and
  `accepted` as the final admission boolean. A completed seed yields `pass` or
  `test_fail`. Preserve other reasons verbatim. Verify the expected roster,
  worker, limits, policy, independence and cache bypass against the pilot
  manifests.

```sh
python3 -B -E "$SKILL/scripts/compare_builds.py" --admissions "$first" "$second"
```

Freeze a dispatch roster **before** calling the verifier. Bind each occurrence
to its final emitted program and test hashes, including added prompt assertions.
Use one JSONL object per occurrence with `row_id`, `program_sha256`,
`tests_sha256` and `seeds`. Pass `--expected-roster "$roster"` with
`--admissions` to catch the same omission, substitution or wrong test bytes in
both runs. Check cached results against those inputs again on consumption. For a
filtered comparison, derive the new roster from the original plus the documented
exclusions, independently of the returned receipts.

The comparison ignores completion order and elapsed times. It returns 1 for
differences or unresolved outcomes, including two matching resource failures,
and 2 for invalid receipts. Investigate membership changes even at equal counts.
Measure their effect on ordering and the training cutoff. Without per-case
evidence leave the cause unresolved.

## Compare a proposed corpus with the incumbent

When the decision is whether to fund a replacement run, compare both actual
training populations under the same rubric. Old audit rates can differ simply
because reviewers, task definitions or sampling weights changed. A small blind
comparison can inform a private experiment even when it cannot establish a
release threshold.

- Recover the examples and repeat counts that reached the incumbent's optimizer.
  Use the proposed schedule for the replacement. Distinguish new supervision
  from repeated exposure. If a schedule is unavailable, state which proxy was
  used and which comparisons it rules out.
- For an assistant-token objective, draw random scored positions and review
  their entire demonstrations. A separate uniform row draw describes the chance
  of encountering a bad example. Mix equal numbers from both populations within
  each reader's queue, shuffle and hide the origin. Keep a private key. Treat a
  shared example consistently and preserve its multiplicity in each estimate.
  Keep calibration controls and targeted checks out of both denominators.
- Compare the original rates before deleting flagged examples. Report uncertain
  judgments and examine whether changes come from better examples within a
  domain or from shifting the mixture. Record lost coverage, such as a removed
  language or task. Verify the final schedule against the reviewed population,
  including any refills after deletions.
- Make the training decision separately from the checkpoint decision. Compare
  the resulting model with the incumbent on a frozen matched evaluation,
  including retention. Better demonstration quality alone cannot predict a score
  gain.

## Freeze the review plan

Before looking at answers, choose a fresh seed, rubric, thresholds, independent
adjudication and sample expansion rule. Read these from the project where
specified. Do not invent release thresholds. When designing a new rule, use the
[decision guidance](reviewer-reliability.md#decide-what-would-be-enough). Create
`plan` in scratch. Use `{}` if there are no numeric rules. This example
illustrates a project's limits.

```json
{
  "max_row_rate": 0.1,
  "max_token_share": 0.12,
  "source_limits": {
    "dialogue": { "max_sample_rate": 0.15, "forbid": ["speaker_role_merge"] },
    "generated_*": { "max_sample_rate": 0.01 }
  }
}
```

- The default planned sample draws up to 20 per source × domain × stratum. It
  then adds up to 30 disjoint blind rows per cell in the three cells with the
  most scored tokens. All cells use row counts for ranking if lengths are
  incomplete. To replace that allocation, set e.g.
  `"extra_per_source": {"dialogue": 60}`. Each cell of the named source gets
  that many extras, subject to availability. Size the draw for the decision. Use
  `--per-stratum` for the base count.
- Global limits use the stratified row estimate and estimated share of scored
  tokens on failed demonstrations. Source keys are case-sensitive shell
  patterns. `max_sample_rate` pools **raw random review counts** in the matched
  cells. `forbid` requires zero random failures with the exact rubric category.
  Preserve primary categories consistently and track any additional violations
  in evidence. Diagnose confirmed targeted failures separately, even when
  summary rates are within limits.
- Freeze the denominator for each decision and test the exact boundary. For
  example, deleting a reviewed error leaves its vote in the original random
  sample. A separate worst-case estimate for the revised population may change
  because the population shrank. Calculate both when required. Check a pure
  deletion, a one-for-one substitution and an addition just beyond each limit
  against the actual admission code. Preserve the original draw and record which
  check governs the decision before reviewing the outcomes.
- The report binds the plan and puts the additional refs in `supplemental`.
  Their decisions live in the same random ledger. The separate targeted queue
  includes **every** prior-failure match and test-work lead outside that draw,
  plus the ordinary bounded examples. Keep both queues.

## Review, decide and verify

Use the actual preview and authorized held-out files in reader order. Pass
`--prior-review` for **each** earlier audit with decisions. Omit unavailable
inputs and describe the gaps. For unfamiliar schemas use the
[reader workflow](automatic-review.md#reconcile-the-inputs).

```sh
python3 -B -E "$SKILL/scripts/audit_project.py" --prebuild \
  --review-plan "$plan" --seed "$seed" --out "$work/pilot" \
  --train "$preview" --heldout "$heldout" --prior-review "$previous"
```

1. Follow the [blind procedure](corpus-audit.md#review-a-probability-sample) on
   `reviews/sample.jsonl` before viewing the diagnostics. Check each supervised
   turn, factual support and meaning even on rows that passed checks. Verify
   role boundaries, context, instruction scope, transformations, tool arguments,
   intermediate math and code edge cases with the
   [whole-demonstration rubric](corpus-audit.md#look-for-failures-that-survive-local-checks).
   Preserve uncertainty for underspecified contracts.
2. Inspect `reviews/targeted.jsonl`. Exercise **combinations** in local
   generators. Cross event time with completion status, audience with requested
   action, location with activity and destination, frequency with work stage,
   and emphasis with complete meaningful terms. Compare valid variants. Check
   every affected family on rendered conversations, including examples outside
   the review queues. Replay split assignment and leakage checks after prompt
   changes.
3. Compare original and proposed selections blind, including unflagged controls.
   Measure retained defects, good examples lost and replacement quality. A rule
   that only removes previously reviewed rows supplies no evidence about new
   examples. Investigate source replacement if residual errors remain common.
   Use the [screening analysis](reviewer-reliability.md#follow-the-approvals) to
   localize misses. Deleting rows before a seeded shuffle can change many
   unrelated examples. Compare effective order, multiplicity, token masks and
   the scheduled tail. Where a substitution is meant to be isolated, preserve
   the order of survivors and audit every newly exposed occurrence. Treat
   recipe, generator or broad membership changes as a new population.

```sh
python3 -B -E "$SKILL/scripts/audit_project.py" --finish "$work/pilot" --rubric "$rubric"
```

Read `REPORT.md`, `summary.json` and `comparison.json`. A limit is exceeded if
the lower endpoint is over it, unresolved if only the upper is over, and missing
without the necessary measurement. Endpoints concern unresolved decisions.
Sampling error is separate. Inspect the largest source contributions and
single-example sensitivity. If the decision hinges on one case, adjudicate and
apply the frozen expansion rule. Keep the original estimate.

A single confirmed stop condition is sufficient to hold a build. Report
incomplete coverage even after an early stop. A limit within range cannot
override known failures, unresolved reviews, unsafe execution, missing evidence
or an independent replay mismatch. Separate heuristic leads from confirmed
failures. Report whether a full build is justified and what remains to resolve.

For a completed candidate, rerun the project audit on its exact data with
`--review-plan`, a new seed and **without** `--prebuild`. Include prior reviews
for recurrence checks. Compare
[independent builds](automatic-review.md#compare-independent-builds) and verify
ordered IDs, masks, metadata, exclusions, mixture and scheduled membership.
Complete the fresh blind and diagnostic queues and any project-specific strict
replay before recommending calibration or training.
