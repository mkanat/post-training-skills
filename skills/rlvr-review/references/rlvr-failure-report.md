# Failure modes in LLM reinforcement learning with verifiable rewards

A field guide for designing, auditing, repairing and recovering RLVR runs.

RLVR describes the **source of feedback**. An environment, executable check or
other independently checkable rule scores an outcome or step. GRPO, REINFORCE
and PPO describe ways of updating a policy. One can use any of them with a
broken verifier. A perfect verifier can also feed a broken estimator. Check
both, then check whether evaluation could tell the difference. This report
covers online and replayed RLVR, including multi-turn, tool and mixed reward
settings. Upstream training enters through the starting policy and data lineage.
Preference optimization is a separate review.

Use this guide selectively. Each section suggests probes for a particular
failure. Choose one that distinguishes the leading explanations. The examples
and thresholds illustrate particular contracts and carry no authority over the
project. Research links support specific methods or observations.

## Navigation

- [1. Triage](#1-triage) — common symptoms and first discriminating tests
- [2. Experiment](#2-experiment) — success criteria, parent, configuration and
  pilot
- [3. Tasks](#3-tasks) — distribution, contamination and solvability
- [4. Verifier](#4-verifier) — trust, adjudication, extraction and failures
- [5. Domains](#5-domains) — math, code, proofs, structured answers, grounding,
  tools and modalities
- [6. Reward](#6-reward) — composition, shaping, hacking and credit
- [7. Trajectories](#7-trajectories) — tokens, masks, context, stopping and
  environments
- [8. Behavior](#8-behavior) — sampling, replay, asynchronous policy lag and
  importance weights
- [9. Groups](#9-groups) — GRPO family, baselines, filtering and effective
  signal
- [10. Updates](#10-updates) — ratios, clipping, reduction and alternatives
- [11. Critics](#11-critics) — returns, PPO, GAE and process supervision
- [12. Regularization](#12-regularization) — KL, entropy and exploration
- [13. Execution](#13-execution) — gradients, distributed training, numerical
  and systems bugs
- [14. Operations](#14-operations) — observability, provenance, stop, restore
  and rerun
- [15. Evaluation](#15-evaluation) — measurement, uncertainty, comparison and
  promotion
- [16. Tests](#16-tests) — independent oracles, fault injection and regression
  suite
- [17. Recovery](#17-recovery) — decide which artifacts and claims survive a
  repair
- [18. Worked rollout audit](#18-worked-rollout-audit) — budget arithmetic,
  pilot checks and replay

## Full audit

For an explicit end-to-end audit, follow a real success and a failed or
uninformative attempt across these boundaries. Keep their peers, IDs, policy
versions and costs aligned. Use a trusted small fixture for a path missing from
the records. Identify which conclusions depend on the fixture.

- [Experiment and tasks](#2-experiment). Check the intended behavior, parent,
  effective worker settings, independent splits, difficulty, exclusions and
  actual budget. Distinguish a plan, a sampling pilot and a completed update.
- [Grading and reward](#4-verifier). Challenge a high score independently.
  Exercise correct, near-miss, malformed and unavailable cases through the live
  code path in isolation. Verify status, reward, retries and inclusion.
- [Collection and replay](#7-trajectories). Align prefixes, selected targets,
  behavior scores, tool spans, termination and policy versions. Compare frozen
  replay with the actual sampling transforms before attributing a difference to
  learning.
- [Estimator](#9-groups). Write down the actual loss, baseline, normalization,
  clipping, reference and reuse. Recompute group statistics or returns and
  bootstrap masks before slicing. Check signed gradients, unequal lengths and a
  second update against independent expectations.
- [Execution and operations](#13-execution). Compare full and unevenly
  partitioned updates, including actual parameter changes. Probe empty,
  zero-signal and nonfinite cases, collective decisions, skips, accounting,
  interruption, resume and export where applicable.
- [Evaluation](#15-evaluation). Rebuild a paired report from raw attempts.
  Challenge a nominal win with unchanged user outcomes. Trace the checkpoint
  decision, regressions and uncertainty.
- [Tests](#16-tests) and [recovery](#17-recovery). Check the real caller,
  independent oracle and what the test runner actually executes. Distinguish
  local checks from accelerator, distributed and production coverage. Identify
  the first affected artifact and any decisions that still depend on it.

## 1. Triage

**Start here.** Identify the decision and the earliest point where the observed
behavior diverged from the intended one. For run forensics preserve the resolved
job, checkpoint identities, raw attempts, peers, token scores, verdicts and
counters where available. Keep private data access-controlled. For a proposal
use [experiment design](#2-experiment).

| Symptom                                       | First check                                                                                       | How to separate causes                                                                                                                                   |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reward rises, independent success stalls      | Blindly rescore a stratified sample, including the highest rewards, with stricter held-out checks | Compare extracted answers with raw outputs. Split by length, domain, format and verifier version. If rescoring agrees, hold decoding and task mix fixed. |
| Every reward is zero                          | Feed a known valid response through the live serialization and scorer                             | A failed positive control suggests parsing, stale gold or infrastructure. If it passes, measure parent success at several sample budgets.                |
| Reward is high, learning is flat              | Count mixed groups, distinct trajectories and nonzero-advantage actions                           | All-correct groups, cloned samples and empty masks can look identical in mean reward. Check actual parameter deltas too.                                 |
| Loss is zero on the first step                | Inspect gradients on a mixed group                                                                | Centered advantages can cancel in the scalar while producing a valid gradient. A detached numerator can produce the same scalar.                         |
| Ratios drift before update one                | Teacher-force the frozen actor on recorded IDs at identical prefixes and sampling transforms      | Locate the first mismatch by turn and position. Compare unbatched, padded, cached and production execution.                                              |
| NaN, sudden clipping or exploding KL          | Find the first nonfinite tensor or extreme log ratio before reduction                             | Check singleton variance, empty rows, mask leakage, stale workers, precision, gradient scaling and schedule in that order where applicable.              |
| Longer outputs, fewer solves per hour         | Plot length, truncation, entropy and reward separately for correct and wrong answers              | Compare fixed-budget success and the actual per-token coefficients. Test for a format bonus, lost EOS or deadline bias.                                  |
| Performance changes with GPU count            | Replay a saved global batch under unequal partitions                                              | Compare group membership, numerators, counts, gradients and updates. Then examine sampler seeds and task assignment.                                     |
| Improvement appears only after restart        | Compare next inputs, counters, moments, reference and evaluator against uninterrupted execution   | Repeated easy tasks, reset guards, wrong weight loads and stale caches can mimic recovery.                                                               |
| Local tests pass, production fails            | Run the same bounded fixture through the real entry point with the effective payload              | Identify bypassed wrappers, device-only branches, mocks, remote image drift and swallowed worker failures.                                               |
| Offline scores improve, users see regressions | Evaluate the exact exported model with deployment template, tools and budget                      | Separate selection bias, serving mismatch, lost general skills and a genuinely misaligned objective.                                                     |

Prioritize containment of unsafe execution, leaked evaluation material,
corrupted state or clearly wrong gradients. Preserve the last trustworthy
boundary. Distinguish **confirmed defects** (a reproducible violation),
**risks** (a plausible path needing a probe) and **recipe choices** (a trade-off
to evaluate). A changed metric after an ablation does not by itself establish a
bug.

## 2. Experiment

**Start here.** State the intended user-visible outcome, sampling budget, task
population, accepted failures and current selection rule. Find comparable parent
results. If an earlier pilot used a different policy or task generator, identify
what it can still establish. When adopting a published method, check the
starting capabilities, reward range, group size, generation cost and when the
reported gain appeared. Compare with the resources available here.
[Tülu 3](https://arxiv.org/abs/2411.15124) situates RLVR in a staged pipeline.
[Spurious Rewards](https://arxiv.org/abs/2506.10947) reports model-dependent
improvements even under misleading feedback. A rising benchmark alone cannot
validate the feedback path.

| Mistake                                     | Probe and repair                                                                                                                                                                                                                                                     |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Optimizing whatever is easiest to check     | List requirements the verifier ignores, including costs, side effects and instruction fidelity. Add independent tests or restrict the claim to what is measured.                                                                                                     |
| Treating every task as verifiable           | Obtain an external witness or oracle. Mark ambiguous tasks separately. A model's confidence, fluency or self-critique cannot certify correctness.                                                                                                                    |
| Comparing to a different parent             | Resolve checkpoint content, architecture, vocabulary, special IDs, adapters, merge status, context extension and prompt format. Check frozen logits and held-out generation before training.                                                                         |
| Loading partial weights silently            | Inspect missing and unexpected keys, tensor shapes, tied weights, active adapter and trainable parameter groups. Fail incompatible loads unless the migration is explicit and tested.                                                                                |
| Running the wrong stage or recipe           | Trace config file through overrides, planner, serialized payload, worker defaults and constructed loss. Test a nondefault value end to end. Reject unknown modes, nonfinite coefficients and impossible combinations.                                                |
| Confusing units                             | Reconcile prompts × samples, generated actions, replay passes, optimizer updates and devices. Check local vs global batch, per-turn vs per-episode caps, time vs step schedules and whether pilot work counts.                                                       |
| Using a short pilot as a full-run guarantee | Identify the sampled tasks, missing strata, tail lengths, throughput and costs. A frozen pilot cannot validate updates or restore. Seek stronger evidence only for a risk that changes the decision.                                                                 |
| Starting below the reach of exploration     | Check the verifier on a known success. Inspect parent outcomes, valid formats and usable feedback by difficulty. If successes are scarce, distinguish a hard task from an unlikely format, bad sampler or inadequate budget before recommending a curriculum change. |
| Confounding recipe changes                  | Hold data, seeds, total generation, scoring and evaluation constant where possible. Report both equal-compute and equal-update comparisons when filtering or sequence length changes.                                                                                |
| Choosing success after seeing results       | Find the original metric, protections, budget and stopping rule. Mark post hoc findings as exploratory. When asked to design a run, agree on the criteria before selection.                                                                                          |
| Assuming every upstream change is benign    | Check inherited memorization, reward-specific formatting, context capability, refusal behavior and domain regressions. Record upstream provenance and isolate RLVR's incremental effect.                                                                             |

## 3. Tasks

**Start here.** Split by the independent source of variation before generating
variants. Compare requested, sampled, verified, retained and trained
distributions. Check raw records and the exact prompt bytes that reach the
actor.

| Mistake                                         | Probe and repair                                                                                                                                                                                                                                                             |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Train/test overlap survives exact deduplication | Group paraphrases, translations, variants of a template, shared source files, generators, test fixtures and solution families. Search normalized prompt and answer overlap, then manually adjudicate near matches. Use held-out families or time slices for transfer claims. |
| Leakage through indirect channels               | Inspect retrieval indices, demonstrations, tool responses, file mounts, verifier messages, evaluation caches and generator seeds. Exclude held-out items from curriculum and grader tuning. Label unknown pretraining exposure honestly.                                     |
| Shipping gold to the policy                     | Serialize only public fields. Use a private sentinel and assert absence from tokens, tool-visible metadata, feedback and retries. Check answer-coded IDs, length cues and sort order.                                                                                        |
| Wrong task paired to a valid label              | Join by unique stable task, variant and attempt keys. Assert coverage and cardinality after shuffle, distributed gather, retries and filtering. Deliberately permute one stream.                                                                                             |
| Broken synthetic generation                     | Independently solve a random sample and boundary parameters. Reject undefined arithmetic, contradictory constraints, missing dependencies, impossible world states and trivial shortcuts. Keep generator version and seed.                                                   |
| Incomplete or stale gold                        | Look for multiple valid answers, ambiguous instructions, outdated facts, locale differences or a changed environment. Version gold with the task, allow equivalent witnesses and remove unresolvable items.                                                                  |
| Prompt loses constraints                        | Compare rendered and tokenized tasks after chat wrapping, truncation, escaping and media preprocessing. Reserve enough context for actions and observations. Count dropped tasks by source.                                                                                  |
| Duplicate-heavy or skewed sampling              | Count unique source families and exact repeats per rank and epoch. Check replacement, shard padding, drop-last, worker reseeding and resumed cursors. Define intentional mixture weights and verify realized frequencies.                                                    |
| Curriculum follows noise                        | Smooth difficulty estimates with sufficient observations. Hold back a fixed panel. Audit feedback loops where noisy or easy tasks displace informative ones. Restore curriculum state on resume.                                                                             |
| Selection depends on runtime                    | Compare fast and slow completions before dropping timeouts or late arrivals. Preserve missingness by task and length. Bound retries and avoid filling every gap with the fastest domain.                                                                                     |
| Synthetic generator becomes its own judge       | Use independent reference generation, metamorphic tests and human spot checks. Vary templates, constants and task presentations. Check for a shared faulty library.                                                                                                          |
| Undocumented inputs prevent reproduction        | Retain content fingerprints, split manifests, filters, licenses and access constraints. Redact sensitive examples and prevent logs or caches from exposing private data.                                                                                                     |

## 4. Verifier

**Start here.** Feed the production verifier a correct solution, a plausible
near miss, an empty response, a contradictory response, a malformed response and
a simulated infrastructure failure. Verify the final reward **and** the reason.
Check both false acceptance and false rejection.
[Verifier fuzzing](https://arxiv.org/abs/2606.01066) and
[systematic verification error](https://arxiv.org/abs/2605.02909) motivate
structured tests beyond random label flips.

| Mistake                                                 | Probe and repair                                                                                                                                                                                                                        |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Conflating verdicts                                     | Distinguish verified success, attempted failure, invalid model output, unresolved gold and infrastructure failure. Keep raw reason and eligibility separate from the numeric mapping. Reject unknown states.                            |
| Fail-open branches                                      | Exercise exceptions, nulls, empty checks, timeouts, partial output, nonzero exit, malformed result objects, NaN and strings such as `"false"`. Require positive evidence that every mandatory check ran and passed.                     |
| Treating outages as negative examples                   | Inject service failure independent of output. Attribute candidate resource violations under the task rules separately from backend outages. Bound retries, quarantine unresolved work, record coverage and recompute group eligibility. |
| Giving the actor unlimited free retries                 | Track original attempt IDs, retry cause, cost and side effects. Retry the same verification input for transient faults. A new generation is another draw. Never keep just the best retry silently.                                      |
| Parsing a convenient substring                          | Specify extraction scope, precedence, delimiters and multiplicity. Test a correct intermediate answer followed by a wrong final, repeated final markers, quoted examples, prompt echo, trailing prose and partial last fields.          |
| Normalization changes meaning                           | Round-trip minus signs, Unicode lookalikes, invisible characters, spaces, escaped delimiters, case, thousands separators and decimal commas. Canonicalize only equivalences the task permits.                                           |
| Both parse failures compare equal                       | Validate the reference independently at ingestion. Give parse failure a distinct type. Empty sets, null values and valid zero answers need explicit handling.                                                                           |
| Restricting valid solutions to one surface form         | Include alternate derivations, equivalent values, allowed orderings, formatting and language variants. Track semantic correctness separately from any requested syntax.                                                                 |
| Unbounded work or untrusted code in the grader          | Bound bytes, nesting, computation, output and wall time. Parse data with a constrained grammar. Use an approved isolated runner for executable artifacts. Reject unsafe fallback paths.                                                 |
| Batch-dependent judgments                               | Run the same response alone, twice, in a permuted batch, concurrently and after failure. Eliminate global state, shared temporary names, mutable gold and nondeterministic ordering.                                                    |
| Cache returns another verdict                           | Key by full relevant input including task/gold, raw answer, checker, environment, tests, options and seed. Include history for stateful tools. Change each dimension independently and require the correct miss.                        |
| Silent join or reduction errors                         | Count submitted, returned, unique, retried, discarded and scored IDs. Refuse duplicate or unexpected results and truncating joins. Test a late result arriving after cancellation.                                                      |
| Passing production and eval through the same blind spot | Share the intended contract where appropriate. Add a separate stronger oracle, audited examples or blind adjudication that does not reuse the questionable extractor. Preserve benchmark-specific rules.                                |
| Monitoring only overall agreement                       | Compute accepted-but-wrong and rejected-but-correct counts by domain, difficulty, length, reward band and version. Sample rejects as well as accepts. Weight enriched audit strata back to the target population.                       |

For example, 990 correct rejections and ten false accepts give 99% overall
accuracy and **zero** trustworthy positives. Report precision among rewarded
outputs and recall among independently valid solutions with raw denominators. If
either denominator is zero, mark that quantity unmeasured. Reaudit after the
policy shifts. The actor actively searches the verifier's error distribution.

## 5. Domains

Apply the relevant subsections to both reward and evaluation. Keep fixtures that
isolate one semantic difference at a time.

### Math and symbolic answers

- **Number extraction.** A match for 2 inside 12, a year from the prompt, a step
  index or an unfinished box can earn accidental credit. Parse the specified
  answer span completely. Test nested fractions, scientific notation, negative
  zero, leading decimals and multiple answers.
  [Math-Verify](https://github.com/huggingface/Math-Verify) illustrates
  extraction and comparison as separate decisions.
- **Tolerance.** Decide exact versus approximate grading from the task. Test
  just inside and outside an explicit absolute/relative rule, including near
  zero, large magnitude and opposite signs. Reject unintended infinities, NaNs
  and overflows before comparing. Avoid coercing large integers through floats.
- **Lost semantics.** Check dimensions, unit conversion, currencies, percent
  versus fraction, precision, valid ranges, branch choices, ordered tuples
  versus sets, multiplicity, inequalities and open endpoints. A correct scalar
  can still be the wrong answer.
- **Invalid simplification.** Preserve assumptions, variable bindings and
  excluded points. For instance, cancelling a factor may erase a hole in the
  domain. Numeric spot checks can miss exceptional values. Require the level of
  proof the task claims and classify unknowns explicitly.
- **Reasoning claims.** A final-answer check admits guesses and invalid
  intermediate steps. If reasoning validity matters, verify steps or
  certificates independently and report outcome-only accuracy separately.

### Code and formal proofs

[HumanEval](https://github.com/openai/human-eval) warns about untrusted
execution. [EvalPlus](https://arxiv.org/abs/2305.01210) shows why passing
limited tests can overstate correctness.

- **Weak tests.** Include edge sizes, duplicates, boundary signs, malformed
  inputs where specified, performance limits and invariants. Validate the
  reference, known bad solutions and small mutants. Hidden randomized tests need
  recorded seeds. Cross-check the generator against an independent oracle.
- **Wrong program under test.** Freeze the task scaffold and entry point. Test
  completion versus whole-file modes, indentation, code fences, imports,
  multiple definitions, helper name collisions and whether the expected function
  was called. Ensure tests are discovered and assertions enabled.
- **Untrusted verdict.** A printed success message, exit code alone or a
  candidate-supplied report cannot certify the checks. Keep the controller and
  expected outputs outside candidate control. Validate the full result protocol,
  number of tests and status of every required case.
- **Unsafe execution.** Use a qualified disposable isolation boundary with no
  credentials, production mounts or unnecessary network, enforced CPU, memory,
  process, disk, output and time limits, and cleanup of descendants. A Python
  subprocess or restricted globals alone provide insufficient isolation. Test
  containment with benign fixtures. Do not execute untrusted samples directly
  during review.
- **Flaky or stateful evaluation.** Reset filesystem, random state and
  interpreter between independent cases as specified. Compare cold and warm
  workers. Distinguish compilation errors, timeouts, resource exhaustion and
  harness crashes. Normalize environment versions across train and eval.
- **Proof checker accepts a different theorem.** Pin imports, toolchain,
  assumptions and original statement. For Lean or similar systems, verify the
  exact declaration in a clean environment, inspect dependencies for
  placeholders or unapproved axioms, enforce allowed declarations and check
  elaboration completed. A successful build of an unchanged or vacuous file is
  insufficient.
- **Partial rewards from compilation alone.** Log syntax, compilation, passed
  test fraction and full correctness separately. Make the incentive for a
  complete solution explicit. Test trivial stubs against genuine partial
  solutions.

### Structured output, instructions and grounding

- **JSON coercion.** Consume exactly one allowed object, detect duplicate keys
  before conversion, check required and extra fields, distinguish booleans from
  integers and strings from numbers, cap depth and reject nonfinite numbers.
  Test nested arrays, escapes, null, empty values and unknown tool names.
- **Instruction checks.** Fix how words, lines, characters, case, negation and
  tags are counted. Check conjunctions and forbidden content outside tags.
  Reject vacuous compliance such as an empty response satisfying only negative
  constraints. Keep strict and relaxed scores separate.
- **Grounding.** Verify that cited sources were available in this episode,
  identifiers resolve and cited passages support the actual claims. Measure
  unsupported extra claims and missing required evidence. Include unanswerable
  tasks, plausible distractors and swapped documents. Test whether a closed-book
  shortcut scores equally well.
- **Multimodal tasks.** Match media IDs, order, crops, frame timing,
  orientation, coordinate systems and preprocessing across rollout, replay and
  scoring. Preserve media token positions but exclude injected features from
  sampled actions. Shuffle or blank the media as a diagnostic for leakage.

### Tools, games and live environments

[τ-bench](https://arxiv.org/abs/2406.12045) motivates checking world state and
repeated reliability. [Search-R1](https://arxiv.org/abs/2503.09516) illustrates
interleaved model actions and retrieved observations.

- **Trusting narration.** Check actual calls, argument types, preconditions,
  authorized sequence, terminal state and prohibited side effects. A correct
  final string can conceal an unwanted extra operation. Compare state diffs,
  including unaffected records.
- **Shared mutable worlds.** Clone a clean initial state per independent
  trajectory. Test two identical tasks concurrently with different actions.
  Reset caches, tool memory, user simulator and random streams. Never let a peer
  inherit a solved state.
- **Tool loops or retries.** Count invalid calls, duplicated effects, total
  turns, actions, context, spend and latency. Bound loops and make retries
  idempotent. Distinguish attempted from committed actions and record partial
  failures.
- **Privileged observations.** Separate model-emitted calls from trusted tool
  results. Prevent forged results, hidden answer leakage and instructions in
  retrieved content from controlling the evaluator. Replay recorded observations
  exactly.
- **Simulator shortcuts.** Pin API and simulator versions, snapshot external
  dependencies when feasible and validate transfer on independent scenarios. In
  self-play, vary opponents, roles and initial positions. Check draws, timeouts,
  sign conventions and cycles against fixed opponents as well as the latest one.

## 6. Reward

**Start here.** Make a table of raw components, transforms, weights,
eligibility, aggregation and final reward for a fully correct, partially
correct, wrong, malformed, truncated and unavailable case. Rank them. Repeat
after normalization and filtering. Check which actions actually receive credit.

| Mistake                                                    | Probe and repair                                                                                                                                                                                                                                                                       |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wrong sign, scale or range                                 | Test reward versus cost conventions, percentage versus fraction, clipping, default penalties and integer casts. Assert finite floating values before and after combination. Test the highest and lowest reachable totals.                                                              |
| Formatting dominates correctness                           | Compare a perfectly formatted wrong answer to every acceptable correct variant. Gate or cap bonuses where correctness takes precedence. Track format-only success and solve rate among parseable outputs.                                                                              |
| Rewarding inactivity                                       | Compare abstention, early EOS, empty output and timeout with honest attempts. Distinguish appropriate refusal from evasion. Include negative and unanswerable cases.                                                                                                                   |
| Farming partial credit                                     | Repeat a correct step, tool call, citation or test. Check if duplicates, long chains or easy subgoals can beat task completion. Reward unique progress and verify terminal success.                                                                                                    |
| Missing component changes the scale                        | Specify whether unavailable checks invalidate the sample or change the active weights. Test all-missing rows. Avoid silent NaN skipping or treating missing evidence as success.                                                                                                       |
| Noncommuting transformations                               | Compare normalizing each component then summing with summing then normalizing. Verify scope, epsilon and order of clipping, shaping, whitening and centering. A constant prompt bonus vanishes under group centering.                                                                  |
| Reward applied at every token by mistake                   | Reconstruct total reward for the same outcome at two lengths. A terminal scalar can weight many score gradients without being added repeatedly to the return. Check discount and step indices.                                                                                         |
| Changing the optimum unintentionally                       | Test reward order under long versus short valid paths. For potential shaping, verify discount, boundary potentials and terminal handling. An arbitrary length penalty changes the task.                                                                                                |
| Optimizing a learned or model-judged component as if exact | Audit against independent labels. Reverse presentation order, remove model identity and vary verbosity, position and formatting. Pin judge version, rubric and decoding. Track disagreement separately from verifiable outcomes. See [judge biases](https://arxiv.org/abs/2306.05685). |
| Reward changes mid-run                                     | Tag every rollout with scorer and environment revisions. Rescore a fixed bridge set under both versions. Avoid mixing incomparable scores within a baseline or comparing unbridged curves.                                                                                             |
| Secretly optimizing evaluator quirks                       | Review top-reward outputs, surprising wins, short successes and high-frequency failures throughout training. Challenge with held-out variants and independent checks. Track verifier success minus audited success.                                                                    |

[Gaming verifiers](https://arxiv.org/abs/2604.15149) documents a concrete gap
between task intent and what passes. When a shortcut appears, preserve a minimal
counterexample, fix the missing semantic condition, add both a negative and a
legitimate neighboring positive, then rescore old outputs. A blacklist of the
observed string rarely closes the underlying gap.

## 7. Trajectories

**Start here.** Print a tiny, sanitized token ledger with position, token ID,
source, attention visibility, action flag, target, behavior log probability,
turn and stop reason. Compare the rollout record, packed training row and
evaluation prompt.
[Chat template guidance](https://huggingface.co/docs/transformers/chat_templating)
explains how control tokens can be duplicated.

For a causal decoder with full IDs
`[BOS, prompt, call, observation, answer, EOS, PAD]`, suppose call, answer and
EOS were sampled. The shifted arrays should be

```text
input       BOS   prompt   call   observation   answer   EOS
target      prompt call    obs    answer        EOS      PAD
action      0      1       0      1             1        0
old score   -      l_call  -      l_answer      l_eos    -
```

Here `obs` denotes the observation token. The observation is visible when
predicting the answer. The actor gets no direct loss for predicting the
observation. EOS is scored only if the contract treats it as a sampled action. A
forced delimiter has a different origin.

| Mistake                                           | Probe and repair                                                                                                                                                                                                                 |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Off-by-one or double shift                        | Trace logits at position t to target t+1. Check the first completion token, final sampled token and every transition across an injected span. Verify whether the model API shifts labels internally.                             |
| Attention mask used as loss mask                  | Separate context visibility, padding, segment boundaries and sampled actions. Exclude prompts, teacher hints, tool returns, forced tokens and padding from policy gradients unless an explicit auxiliary objective applies.      |
| Replay no longer represents generation            | Preserve original IDs and action provenance. Decode/re-encode can merge boundaries, remove special tokens or alter whitespace and invalid byte sequences. Keep stripped text for display separate.                               |
| Padding changes predictions                       | Test unequal prompts alone and batched with both padding conventions the implementation supports. Check last valid logits, position IDs, cache lengths and EOS equal to PAD. Derive validity from lengths or provenance.         |
| Packed examples attend to each other              | Compare each row with an isolated forward. Reset attention, positions, sequence offsets and return recursion at the intended boundaries. Change an earlier unrelated example and require later scores to agree.                  |
| Compact gather out of order                       | Check row-major versus time-major flattening, sorted lengths, inverse permutation, repeated indices, chunk tails and vocabulary partitions. Assert one old score, target and advantage per selected action.                      |
| Accidental broadcasting                           | Assert shapes before arithmetic. A vector of length B combined with a B-by-1 tensor can create a B-by-B loss. Test B greater than one, unequal lengths and coincident dimensions.                                                |
| Context overflow                                  | Budget prompt, template, tool results and actions separately. Distinguish total context from new tokens. For sliding windows, replay the actual visible prefix and positions for each action.                                    |
| Wrong termination                                 | Distinguish sampled EOS, multi-token stops, forced stop, tool termination, horizon, cancellation and service failure. Test first-token EOS, embedded delimiters, no stop, stop across chunks and exactly-at-cap cases.           |
| Truncation scored as success or universal failure | Specify if a complete answer at cap is valid. Track overlong, unfinished and externally interrupted cases separately. Compare exclusion, failure or soft penalties according to the recipe. Check denominator and group effects. |
| Partial episode retained silently                 | Validate turn transitions, accumulated budgets, completeness, alignment after tool calls and episode identity after compaction. Discard or handle incomplete groups under an explicit policy.                                    |
| Empty action row                                  | Detect before division, exponentiation and reduction. Investigate its origin. Test all-empty, one-empty and valid neighbors. A clamped denominator may conceal an upstream error.                                                |

## 8. Behavior

**Start here.** Name four distributions at a fixed prefix. Let b be what
actually sampled the action, o the frozen old policy used by the update, p the
differentiable current policy and q an optional reference. Record which
distributions include temperature, masks and other processors. They may coincide
initially. Their roles differ.

1. Freeze a version and teacher-force its **recorded actions** with identical
   conditioning and transforms. Compare per-token log probabilities and ratios
   with b wherever equality is intended. Inspect the first discrepancy,
   quantiles and worst case. Establish tolerances from a trusted precision
   baseline.
2. Independently check that b describes the sampler. For a tiny known
   distribution compare empirical frequencies and stored scores after
   transformations. Two paths can agree on the same wrong raw logits.
3. Step once on a mixed fixture. Confirm p changes, saved b and o scores remain
   immutable, and a frozen q is unchanged. A second minibatch from that rollout
   can legitimately have non-unit ratios.

| Mistake                                       | Probe and repair                                                                                                                                                                                                                                                                  |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logging a different distribution              | Check temperature division, repetition penalties, blocked tokens, top-k, top-p, min-p, grammar constraints and renormalization in order. Distinguish logits, probabilities, log probabilities, cumulative scores and per-action values.                                           |
| Assuming support that sampling removed        | If b assigns zero mass where the target has positive mass, sampled importance weighting cannot recover those actions. Align sampling with the estimator or describe and test the restricted objective. Greedy decoding and beam winners are not ordinary stochastic policy draws. |
| Treating search-selected outputs as raw draws | Account for best-of-N, reranking, rejection, tree expansion, branch sharing, early exit and stopping after success. Preserve all attempts and selection rules. Test selection effects on weights and reported budgets.                                                            |
| Generating clones                             | Check generator state across prompts, ranks, workers, retries and resumes. Use distinct reproducible streams for independent samples. Measure duplicate IDs and exact response duplication separately from low entropy.                                                           |
| Stale engine                                  | Tag actual weights, adapters and rollout version. Verify synchronization on every replica, including cache invalidation, partial transfers and speculative decoding. Probe logits after refresh. A version field alone proves little.                                             |
| Different train and inference numerics        | Compare uncached versus cached, eager versus compiled, single versus batched, training versus eval mode, dropout, precision, quantization, routing and tensor parallelism. Check long contexts and rare tokens. Preserve gradients when using deterministic model mode.           |
| Invalid old policy                            | Store detached immutable scores or reconstruct with the correct frozen snapshot. Check shared storage and updates during collection. Recomputing old scores from the live actor each epoch silently resets the ratio.                                                             |
| Unbounded policy lag                          | Measure age in successful updates, version and wall time. Bound queues, define stale handling, tag partial generations across refreshes and drain incompatible work after restore. Check slow-domain exclusion.                                                                   |
| Double or missing off-policy correction       | Derive the target measure. For matching support, p/b = (p/o)(o/b) per action. Distinguish a frozen correction from a live surrogate. Do not multiply p/b by o/b again. Per-token factors alone do not correct the prefix distribution.                                            |
| Importance weight degeneracy                  | Inspect log-weight tails, discarded mass and effective sample size `(sum w)^2 / sum(w^2)` for nonnegative weights with nonzero denominator. Compare before and after truncation. Clipping, self-normalization and rejection introduce trade-offs.                                 |
| Missing replay provenance                     | Preserve prompt, engine, transform stack, stop reason, score precision, action mask, group, verifier, age and reuse count. If b cannot be recovered, avoid claiming an exact on-policy update.                                                                                    |

See [AReaL](https://arxiv.org/abs/2505.24298) for asynchronous design and
[training-inference mismatch](https://arxiv.org/abs/2609.32444) for the
distinction between sampler and learner probabilities. Bounded staleness and
importance weighting address different problems.

## 9. Groups

**Start here.** Log group IDs, task identity, policy version, requested and
actual size G, raw rewards, valid lengths, advantages and the reason for any
dropout. Reconstruct at least one group by hand **before** splitting it into
replay microbatches.

For group rewards r, let m be their mean and s their population standard
deviation. Common choices include centered `A_i = r_i − m` and standardized
`A_i = (r_i − m)/(s + ε)`. Some implementations use a sample standard deviation,
a batch scale or a different epsilon placement. Record the exact convention.
[DeepSeekMath](https://arxiv.org/abs/2402.03300) introduced GRPO.
[Dr. GRPO](https://arxiv.org/abs/2503.20783) examines difficulty and length
effects.
[TRL's GRPO documentation](https://huggingface.co/docs/trl/en/grpo_trainer)
illustrates how implementations vary.

For rewards `[1,0,0,0]`, m = 1/4, s = √3/4. Centering gives
`[.75,−.25,−.25,−.25]`. Population standardization ignoring epsilon gives
`[√3,−1/√3,−1/√3,−1/√3]`. A leave-one-out baseline gives `[1,−1/3,−1/3,−1/3]`. A
separate all-one group should give zero under each of these centered rules.

| Mistake                                         | Probe and repair                                                                                                                                                                                                                                                        |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Grouping by batch position                      | Permute completions and interleave identical-looking prompts from different worlds. Require invariant advantages after undoing the permutation. Key by actual sampling event, task and version.                                                                         |
| Local slice masquerades as a group              | Verify all peers are colocated or reduce sufficient statistics by global group identity before slicing. Test a group crossing rank and microbatch boundaries. Avoid rank-local ID collisions.                                                                           |
| Dropped peers bias survivors                    | After invalid rows, retries or deadlines, check group cardinality and selection mechanism. Rebuild the valid group or discard it consistently. Failed attempts that count as wrong must stay in the declared population.                                                |
| G = 1 or zero variance                          | Reject unsupported sizes. Guard before sample variance or leave-one-out division. For uniform centered groups, return finite exact zeros. Tiny floating residuals divided by epsilon can manufacture signal.                                                            |
| Integer or low-precision rewards                | An integer cast after centering can turn ±0.5 into zero. Inspect the actual dtype at both ends. Accumulate moments stably and test near-constant fractional scores.                                                                                                     |
| Global centering replaces relative credit       | Shift one group's rewards by a constant. Other groups should remain unchanged for a group-local rule. A shared scale can deliberately couple groups. Test the intended invariants.                                                                                      |
| Ignoring self-inclusion                         | For G > 1, leave-one-out advantages equal G/(G−1) times group-centered advantages. With independent draws and a fixed-size unnormalized baseline, self-inclusion scales the expected score gradient by (G−1)/G. Variable G or nonlinear scaling changes the comparison. |
| Length or task difficulty overwhelms reward     | Plot contribution by group variance, length, domain and correctness. Small-variance standardization can amplify noise. Compare raw centering, within-group scaling and batch scaling at matched compute.                                                                |
| Dynamic sampling hides collapse                 | Count tried and kept groups, tokens and wall time by stratum. Bound refill loops and test no-eligible-group behavior. Filtering all-equal groups changes the denominator and possibly the prompt distribution.                                                          |
| Zero advantage mistaken for zero total gradient | Inspect KL, entropy, critic and auxiliary terms. Separate no eligible actions, constant rewards and cancellation in the scalar loss. Track optimizer steps actually taken.                                                                                              |

For independent binary successes with probability u, the mixed-group probability
is `1 − u^G − (1−u)^G`. At u = .5 and G = 4 it is .875. At u = .01 it is about
.0394. Compute per task before averaging. A batch half impossible and half
trivial has average success .5 and no mixed groups. Correlated samples,
continuous rewards and filtering require direct measurements. More samples per
prompt also mean fewer distinct prompts under a fixed budget.

**Which differences can teach the intended behavior?** Suppose four answers are
all correct, but a formatting bonus produces scores `[1, 0.95, 0.95, 1]`. A
centered estimator can reinforce the formatting. A loss that selects positives
at exactly one and negatives at exactly zero has no negative example here. Both
runs could report the same fraction of groups with varying raw scores. For a
correctness goal, count groups with different task outcomes, then check which
distinctions the actual loss keeps. If the format itself is the intended
behavior, evaluate it directly. For a critic or process reward, inspect the
corresponding returns or steps.

## 10. Updates

**Start here.** State the objective as a numerator, denominator, sign and
gradient path. Define the action set, group statistics, old scores, coefficient
schedule and any other losses. Trace the expression to the optimizer, including
every wrapper division.

For the usual tokenwise clipped surrogate on sampled actions, let
`ρ = exp(log p − log o)`. With detached advantage A, maximize
`S = min(ρ A, clamp(ρ,L,U) A)`. A minimizer uses the negative of the reduced S.
L and U are **bounds**. An API taking epsilon widths instead expects `1−L` and
`U−1`. [PPO](https://arxiv.org/abs/1707.06347) motivates this surrogate.
Clipping does not impose a hard limit on parameter or probability changes.

| A   | ρ   | S at bounds .8 and 1.2 | Derivative of −S with respect to log p |
| --- | --- | ---------------------- | -------------------------------------- |
| +1  | 1.5 | 1.2                    | 0                                      |
| −1  | 1.5 | −1.5                   | +1.5                                   |
| +1  | .5  | .5                     | −.5                                    |
| −1  | .5  | −.8                    | 0                                      |
| +1  | 1   | 1                      | −1                                     |

These are partial derivatives before reduction, other terms and the log-softmax
Jacobian. Use points away from kinks for finite differences.

| Mistake                                                  | Probe and repair                                                                                                                                                                                                                                       |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Ratio inverted, logs divided or probabilities subtracted | Compare scalar and gradient to the table. Check natural-log units, old-score detach, clipping before versus after advantage multiplication and minimization sign.                                                                                      |
| Zero gradient from detaching p                           | Inspect autograd through selected scores, distributed gathers, checkpointing and fused loss. In a single on-policy pass `exp(lp − stopgrad(lp))` can be one with nonzero derivative. Literal one loses that derivative.                                |
| Gradients flow into labels                               | Freeze old and reference scores, returns, rewards, importance corrections and advantages where prescribed. Check for aliasing, trainable baselines and accidental gradients through common trunks. Keep the intended dependence of KL or entropy on p. |
| Mistaking ratio outliers for suppressed gradients        | Log both fraction outside bounds and fraction where the clipped branch blocks a gradient, split by advantage sign. Count valid actions explicitly. Do not infer a trust region from one number.                                                        |
| Using a different reduction                              | Let B count included responses, n_i their action counts and H a fixed action budget. Compare `sum_i(mean_t S_it)/B`, `sum_it S_it / sum_i n_i` and `sum_it S_it / (B H)`. Check empty, filtered and constant groups against the specification.         |
| Normalizing by prompt or padded length                   | Change only padding or an excluded observation. Verify the denominator is unchanged. Changing H can rescale gradients even for unchanged actions. Revisit learning rate, clipping and relative regularizer scale.                                      |
| Over-reusing rollouts                                    | Trace minibatch order, shuffled epochs, actual steps per collection and old snapshot lifetime. Check drift on later uses and whether a guard sees the worst minibatch. Tune reuse with measured lag.                                                   |
| Combining objectives accidentally                        | Write each reduction separately for task, KL, entropy, value and auxiliary terms. A token mean and a sequence mean have different relative weights as lengths change. Test toggling each term in isolation.                                            |

**Reduction oracle.** Two responses with 1 and 3 actions have per-action S
values `[1]` and `[−1,−1,−1]`. The mean of row means is 0, token mean is −.5 and
fixed H = 4 gives −.25. Negate for a loss. A same-length fixture cannot
distinguish several of these mistakes.

### Check the actual algorithm family

| Recipe                                                 | Specific confusion to rule out                                                                                                                                                                                                                                                     |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| REINFORCE and [RLOO](https://arxiv.org/abs/2402.14740) | For an outcome score, check the sum of sampled log probabilities, detached return and action-independent baseline. Exclude the current sample in a leave-one-out baseline. Do not require a critic or PPO clipping.                                                                |
| GRPO and Dr. GRPO                                      | Check both advantage scaling and length reduction. Removing standardization alone does not implement a fixed-denominator recipe. Identify optional KL and local variants explicitly.                                                                                               |
| [DAPO](https://arxiv.org/abs/2503.14476)               | Check asymmetric upper/lower widths, dynamic sampling, token-level normalization and overlong handling separately. An overlength penalty and a loss mask can interact or eliminate the intended signal.                                                                            |
| [GSPO](https://arxiv.org/abs/2507.18071)               | Check sequence-level clipping and the length-normalized ratio `exp(mean_t(log p − log o))` over selected actions for the basic variant. Neither the arithmetic mean of token ratios nor their unnormalized product gives this value. Verify any token-gradient variant separately. |
| Unclipped, smooth or importance-weighted variants      | Derive the actual derivative, including any detached weights, temperature, soft gates and sign dependence. Test near 1 and in each tail. Do not retrofit PPO invariants to an intentionally different estimator.                                                                   |
| Multi-sample success or search objectives              | Define whether the target is one good response, at least one among k, a selected winner or repeated reliability. Derive credit for duplicate successes and shared branches. An ordinary per-sample reward can optimize a different quantity.                                       |

## 11. Critics

Use this section for PPO with a value head, actor-critic variants, bootstrapped
truncation or dense process rewards. A critic-free outcome method can skip
value-specific checks. See [GAE](https://arxiv.org/abs/1506.02438),
[PPO implementation details](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
and [process supervision](https://arxiv.org/abs/2305.20050).

At action t, V_t predicts from the state **before** that action. Write
`δ_t = r_t + γ b_t V_{t+1} − V_t` and `A_t = δ_t + γ λ c_t A_{t+1}`. Here b
allows bootstrapping, c allows continuation within this trajectory. Both vanish
for true terminal transitions. An artificial time cut can allow bootstrapping
from the final observation while ending the recursion. A horizon that defines
task failure has different semantics.

- **Index and credit.** Put terminal reward on the final eligible action once.
  Skip injected observations as actions while preserving the next actual state.
  Decide whether discount advances per token, turn or environment step. Verify a
  multi-turn trajectory with intervening zero rewards.
- **Leaking returns.** Reverse-scan each segment independently. Test padding,
  adjacent episodes, terminal versus timeout and a last nonterminal state with a
  large value. Avoid bootstrapping from the next reset prompt.
- **Wrong target.** For standard GAE returns, construct the detached target from
  raw advantages plus old values before policy-only whitening. Save old values
  for clipped value loss. Test λ = 0 and λ = 1. Do not normalize the target
  twice.
- **Critic consumes the future.** Perturb later answers or gold. Earlier values
  should remain unchanged. Check causal masks, reward features and whether the
  value head reads the right token at a boundary.
- **Training imbalance.** Inspect value bias, held-out residuals, explained
  variance when defined, value clipping, loss scales, actor and critic gradient
  norms, shared parameter ownership, warmup and optimizer schedules. Verify that
  actor gradients do not optimize advantages through V.
- **Process reward errors.** Align labels to steps, exclude information
  unavailable at that step, distinguish incremental progress from cumulative
  success probability and avoid counting the same terminal outcome twice. Test
  repeated and reordered steps, a locally valid dead end and a lucky final
  answer.
- **Learned process checker.** Validate independently on current rollouts,
  including incorrect prefixes and alternate valid solution paths. Log reward by
  step count. A sum of bounded step scores can still favor arbitrarily long
  traces.

**Hand check.** Two actions, rewards [0,1], old values [.2,.4], true terminal, γ
= λ = 1 give deltas [.2,.6], advantages [.8,.6] and targets [1,1]. With λ = 0
the advantages equal the deltas. For a one-action time cut with reward 0, V =
.2, next V = .7 and γ = 1, the bootstrapped delta is .5 versus −.2 for terminal
failure.

## 12. Regularization

**Start here.** Label every quantity with distributions, direction, sampled
prefixes, estimator, units and whether it contributes a gradient. A dashboard
called “KL” is ambiguous. See
[KL estimator analysis](https://arxiv.org/abs/2512.21852) and
[entropy dynamics](https://arxiv.org/abs/2505.22617).

- **Old versus reference.** On samples from b, the mean of `log b − log p`
  estimates KL(b ∥ p) at sampled states. It can be negative in a finite sample.
  It does not measure distance to a stage-entry reference q. Check whether a
  divergence guard and the training penalty use different quantities.
- **Direction and sign.** At a fixed prefix, exact KL(p ∥ q) is
  `sum_v p_v (log p_v − log q_v)`. A maximized task objective subtracts a
  positive penalty. A minimized loss adds it. Check support, vocabulary
  alignment, summation over the full vocabulary and nonnegativity up to
  rounding. Swapping p and q changes the answer.
- **Value versus gradient.** Under p, with common support and x = log p − log q,
  both x and `exp(−x) − 1 + x` have expectation KL(p ∥ q). Directly
  differentiating x on fixed sampled actions gives an expected score gradient of
  zero under p. The derivative of the full expectation also involves the
  sampling distribution. Derive the intended surrogate, including detach and
  weighting, and compare gradients to a tiny enumerated example.
- **Different sampling measure.** Samples from stale b, truncated decoding and
  filtered completions alter expectations. Exact vocabulary KL at visited states
  still uses the visited prefix distribution. Do not claim it integrates all
  trajectories.
- **Double payment.** Search reward shaping, return computation and direct loss
  for the same penalty. Check whether normalization changes its weight. If the
  coefficient is zero, test that no unnecessary reference computation or
  accidental penalty remains.
- **Moving reference.** Fingerprint the reference at stage entry, after an
  optimizer step and after resume. Check tied tensors, adapter disable/restore,
  dropout, optimizer membership and reload order. A deliberately updated
  reference needs an explicit schedule and checkpoint state.
- **Controller instability.** Check units per action versus sequence, target
  direction, update frequency, global aggregation, bounds and resume state. High
  measured divergence should strengthen a conventional negative-feedback
  penalty. A controller can react to stale or noisy measurements.
- **Entropy confusion.** Distinguish distribution entropy from negative log
  probability of a sampled token, raw logits from transformed sampling and
  actual diversity from repeated wording. Inspect by position, length, task and
  correctness. Verify the bonus sign and gradient. Increasing temperature can
  mask a collapsed policy.
- **Exploration collapse.** Inspect early EOS, repetitive loops, duplicate
  groups, unique successful strategies and pass curves. Compare a fixed parent
  on the same tasks. Examine step size, reuse, clipping, filtering and grader
  artifacts before changing exploration. No universal entropy floor or KL
  coefficient applies.

**Two-token oracle.** For p = (.75,.25), q = (.5,.5), KL(p ∥ q) = .75 log(1.5) +
.25 log(.5) ≈ .130812. KL(q ∥ p) ≈ .143841. The derivative of the first with
respect to the first policy logit is .1875 log(3) ≈ .205990. Equality alone
cannot test direction or sign.

## 13. Execution

**Start here.** On exactly the same global batch compare a single-process
full-precision update with microbatched, distributed and optimized paths. Keep
stochastic inputs fixed. Check gradients before clipping, optimizer state and
parameters after the step. Comparing only normalized loss misses an extra
gradient division.

### Reduction and synchronization

Let each rank have a differentiable local numerator N_j and a detached eligible
count D_j accumulated over all its microbatches. For a global mean the gradient
is `sum_j grad(N_j) / sum_j D_j`. If the reducer **sums**, divide once by total
D. If it **averages** across W replicas, scale the local numerator by W / total
D before its gradient is averaged, or apply the equivalent adjustment afterward.
Account for any accumulation framework division. Verify custom communication
hooks and effective process groups against
[PyTorch DDP behavior](https://docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html).

Example scalar numerator gradients 2 and 9 with counts 1 and 3 give 11/4 = 2.75.
Averaging local means gives 2.5. Averaging gradients then dividing by four gives
1.375. A correct global metric can coexist with either wrong gradient.

| Mistake                          | Probe and repair                                                                                                                                                                                                 |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Counting the wrong unit          | Specify included responses, actions, groups or fixed slots. Count constant groups if the objective includes them even when their policy numerator vanishes. Handle a globally empty denominator explicitly.      |
| Dropping the last partial window | Test uneven accumulation, tail batches and interrupted generation. Clear stale gradients between windows. Reconcile consumed tasks with applied updates and skipped rows.                                        |
| Deadlock on local exceptions     | Coordinate validation failures, early exits, OOM, deadline and nonfinite decisions across ranks before incompatible collectives. Test one empty rank and one failing rank under a bounded timeout.               |
| Missing gradients on idle ranks  | Match reducer expectations for unused parameters and zero contributions. Ensure collective order and synchronization even with different valid lengths. Check no-sync scope and the final flush.                 |
| Mixing parallel axes             | Count each data example once. Exclude tensor/pipeline replicas from sample counts. Verify global vocabulary log-softmax, target gather, sequence boundaries, cross-shard norm and sharded optimizer restoration. |
| Clipping per microbatch or shard | Unscale mixed-precision gradients once per update, finish accumulation and prescribed global normalization, compute the true global norm, then clip as specified. Check all ranks make the same step decision.   |
| Skipping only backward           | A zero gradient can still allow momentum or weight decay to move parameters. Test all-zero signal with populated optimizer state. Distinguish a legitimate regularizer-only update from a skipped one.           |
| Counters advance inconsistently  | Track collection, consumed tokens, successful updates, scaler skips and schedule units independently. Test a skip between valid steps and resume across it.                                                      |

### Numerics and optimizer

- **Silent overflow.** Use stable log-softmax, sufficiently wide log differences
  and reductions. Check logits, selected scores, rewards, variances, ratios,
  losses, norms, parameters and moments for finiteness. A clamp after exp may be
  too late. Avoid multiplying masked infinities by zero. Select valid entries
  before unsafe operations.
- **Precision loss.** Test tiny variance, extreme logits, long sequences, large
  counts and near-equal policies. Use appropriate accumulation types. Compare
  mixed precision and quantized paths to a high-precision oracle with justified
  tolerances. Do not silence a failing replay test by globally loosening it.
- **Scaler misuse.** Check consistent scale during accumulation, overflow
  detection after communication, optimizer skip, scale update and scheduler
  alignment. Avoid applying both wrapper and manual unscaling.
- **Wrong parameters.** Check train/eval mode separately from requires-grad,
  optimizer construction order, frozen layers, tied weights, duplicate groups,
  LoRA targets, quantized base, EMA and parameter deltas. Confirm the sampler
  and exported model use the trained weights.
- **Bad schedule.** Plot actual learning rate per group, warmup, decay, epsilon,
  weight decay, effective batch, gradient norm and update-to-weight ratio.
  Validate step zero, last step, truncated run and resume. Inspect optimizer
  implementation differences before copying hyperparameters.
- **Optimized kernels change meaning.** Compare fused and dense losses,
  activation checkpoint recomputation, compiler graph changes, padding, MoE
  routing, dropout RNG, KV caches and chunk sizes including a final short chunk.
  Verify backward and a second step.
- **Only average memory tested.** Stress the longest prompt plus generation,
  longest tool return, largest group, KL reference, optimizer initialization,
  worker refresh, checkpoint and evaluation overlap. Track live tensors,
  retained graphs and queue growth. Retry OOM only at a clean boundary with
  equivalent reduction.
- **Throughput conceals waste.** Separate attempted/accepted actions, useful
  groups, verification latency, queue wait, communication, recomputation and
  idle ranks. Measure cost per independent success. Count rejected and replayed
  work honestly.

## 14. Operations

**Start here.** Identify the exact attempt, immutable inputs, last committed
update and selection status. Preserve evidence before changing files. Treat
“process exited successfully”, “training completed”, “checkpoint is valid” and
“model was promoted” as separate claims.

### What to log and reconcile

| Stream       | Minimum useful evidence                                                                                                              | Common misleading shortcut                                                                           |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| Identity     | Run, attempt, parent, code and dirty diff, resolved config, dependencies, data and grader fingerprints, topology, hardware and seeds | Reusing a display name or mutable path as identity                                                   |
| Collection   | Prompt/group/sample IDs, version, age, sampling transforms, length, stop, turn, worker, retries and costs                            | Reporting only completions that reached the learner                                                  |
| Verification | Verdict counts by reason, raw components, eligible rows, invalids, outages, latency and audit disagreements                          | Dropping invalids from denominators without disclosure                                               |
| Signal       | All-wrong, all-right, mixed and missing groups, advantage quantiles, unique responses and eligible actions                           | Treating reward variance across prompts as within-group learning signal                              |
| Update       | Per-step numerator, denominator, entropy, ratio tails, clipping, named KL, norm, LR, scaler, counters and skip reasons               | Averaging local means, logging only the last minibatch or reporting skipped loss as an observed zero |
| Result       | Checkpoint hash, eval panel and decoder revision, completeness, scores, uncertainty, gate decisions and cost                         | Evaluating an older export or promoting a partial report                                             |

Log both aggregate and per-domain or difficulty slices. Keep stable denominators
over time, raw counts behind rates, timestamps and monotonic event IDs.
Deduplicate retries. Distinguish cumulative counters from interval values.
Redact private prompts, credentials and test material. Use a small
access-controlled replay sample with enough provenance to reproduce failures.

### Failure and restore drills

1. **Incomplete snapshots.** Persist model and adapters, optimizer moments,
   scheduler and scaler, reference identity, per-rank RNGs, sampler and task
   cursors, curriculum, guard windows, controllers, policy version, successful
   step, spend, environment version and eligible pending work or its explicit
   discard rule. An inference export rarely contains enough to resume.
2. **Torn publication.** Stage all shards and metadata, verify integrity and
   completeness, then publish a committed manifest or pointer. Inject failure
   before and after publication. Test truncated files, stale object-store
   listings, relative paths across attempts and concurrent writers. Keep a
   known-good boundary.
3. **False continuity.** Validate input lineage on restore, including data
   exclusions, tokenizer, reward, code, action budget, group recipe and
   schedule. Treat incompatible changes as a documented fork. Repartition or
   reject unsupported world-size changes. Check RNG stream reuse and task
   duplication.
4. **Replay after interruption.** Interrupt before step, between minibatches,
   after step and during evaluation. Compare next task IDs, samples, old scores,
   updates, moments and counters with an uninterrupted control. Reconcile
   external side effects and charges even if training rolls back. Discard
   incompatible in-flight samples.
5. **Guard never fires.** Inject stale versions, nonfinite scores, sustained low
   signal, excessive drift and verifier outage. Verify window fill, reset,
   threshold equality, consecutive counts, collective stop, reason, last good
   pointer and export eligibility. Check a healthy negative control and a
   restart mid-streak.
6. **Unsafe automatic recovery.** Bound retries, wall time, tokens and cost
   including verification and evaluation. Stop on repeated deterministic
   failure. Avoid resuming indefinitely from the same broken checkpoint or
   promoting a rollback as a newly trained model.
7. **Wrong artifact served.** Reload the exact candidate in a fresh process.
   Check template, tokenizer, adapter merge, dtype, sharding, context settings,
   generation defaults, tools and fixed-prefix logits. Evaluate the delivered
   representation if conversion changes behavior.

## 15. Evaluation

**Start here.** Use paired, independently held-out tasks with equal inference
conditions. Compare to the starting model for the effect of training and to the
deployed model for replacement decisions. Recompute a small report from raw
attempts without the production aggregator. Separate verifier pass rate, actual
task success, resource use and reliability. See
[evaluation practice](https://arxiv.org/abs/2412.03700) and
[RLVR pass-curve analysis](https://arxiv.org/abs/2504.13837).

| Mistake                                  | Probe and repair                                                                                                                                                                                                                                                                     |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Evaluating on training feedback          | Keep fixed development and untouched confirmation panels. Separate generator families, prompts, answer keys, tools, private tests and reviewer decisions. Repeatedly selecting on a test panel turns it into development data.                                                       |
| Evaluating a different model             | Hash loaded weights and adapters. Check stage, attempt, rollback, export format, eval mode and tokenizer. Compare fixed-prefix scores to the selected snapshot. Prevent evaluation from mutating training RNG, model mode, caches or optimizer.                                      |
| Unequal inference budget                 | Match templates, system prompts, few-shot examples, tool access, temperature, top-p, stop rules, context, attempts, total generated tokens and time. Where budgets intentionally vary, report a curve and costs. Include parent with the same search strategy.                       |
| Wrong answer passed to benchmark         | Check prompt echo removal, chat wrappers, generated-only decoding, special tokens, final extraction, task IDs and benchmark revision. Run official fixtures or compare against a trusted independent scorer. Document deviations.                                                    |
| Stronger verifier used only for one side | Rescore both sides identically. For learned judges randomize and swap order, blind identity, measure ties, repeatability and disagreement with independent checks. Evaluate unparseable judgments explicitly.                                                                        |
| Dropped failures create wins             | Reconcile expected cases × draws with unique terminal records, including empty outputs and invalid responses. Report service failures separately. Block unsupported comparisons on incomplete panels or report explicit bounds.                                                      |
| Bad shard merge                          | Test duplicate IDs, missing rank, padding duplicates, completion order, conflicting task metadata and mixed checkpoint versions. Validate exact ID sets before pairing. Reduce counts before rates.                                                                                  |
| Macro/micro confusion                    | Define whether tasks, domains, sources, draws or tokens get equal weight. A 1/1 domain plus a 0/9 domain yields 50% domain macro and 10% pooled. Report slices and sample counts. Empty cells are unmeasured.                                                                        |
| Unpaired or pseudoreplicated uncertainty | Pair by task and condition, cluster related variants by source and resample independent clusters preserving paired outcomes. Recompute the entire statistic including weights for each resample. Distinguish uncertainty across tasks, sampling seeds and independent training runs. |
| Selection bias                           | Record sweep size, interim looks, restarts, failed seeds and checkpoint choice. Use separate selection and confirmation, multiple-run replication and suitable corrections for repeated claims. A single-run task interval cannot quantify training variance.                        |
| Confusing significance with usefulness   | Report absolute paired changes, intervals, wins/losses/ties, practical thresholds and possible regression sizes. Small panels or zero observed failures may leave large risks unresolved.                                                                                            |
| Ignoring regressions                     | Check important rare tasks, instruction following, appropriate refusal, side effects, latency and previously mastered skills against the project's requirements. Surface losses even when the average passes. Distinguish advisory concerns from binding gates.                      |
| Faulty promotion logic                   | Exercise equality, sign for lower-is-better metrics, percent versus percentage points, NaN, missing cells, minimum counts, absent baseline and conflicting gates. Require evidence for every required criterion. Preserve the decision inputs.                                       |

### Choose the metric that answers the question

For n independent, identically distributed attempts on a task, c correct, and 1
≤ k ≤ n, the usual
[HumanEval pass@k estimator](https://arxiv.org/abs/2107.03374) is

```text
1 − C(n − c, k) / C(n, k)
```

Use zero for the numerator combination when n−c < k. For n = 4, c = 2, pass@1 is
.5 and pass@2 is 5/6. The plug-in expression `1 − (1−c/n)^k` gives .75 for k = 2
and answers a different finite-sample calculation. Use a stable product or
combination implementation. Report the number of eligible tasks and handle n < k
explicitly. Smaller n caused by stopping at first success invalidates a naive
fixed-n comparison.

- **At least one success** assumes an oracle can identify it for the pass
  metric. **Best-of-k selected success** evaluates an actual selector including
  its mistakes. **Majority vote** depends on answer normalization and
  tie-breaking. **All k correct** measures repeatability. **Greedy accuracy**
  need not equal stochastic pass@1.
- For adaptive search, correlated branches, retries or heterogeneous draws,
  evaluate repeated complete procedures under fixed budgets. Do not reinterpret
  a search tree as independent samples. Count verification calls and hidden
  selection costs.
- Compare pass@1 and larger budgets, unique tasks solved, newly solved versus
  lost tasks and strategies. Improved concentration on existing solutions can
  help users without establishing a new capability. Neither observed zero base
  successes nor a single high-k curve proves impossibility.
- Audit random and disagreement samples blindly. If m out of N planned binary
  cases remain unresolved and s are confirmed successes, full-panel success lies
  between s/N and (s+m)/N when N > 0. Show sensitivity to missing outcomes
  rather than silently shrinking the denominator.

## 16. Tests

**Start here.** A good regression test fails under the old behavior for the
right reason, passes after repair and still rejects a neighboring wrong
behavior. Use the production entry point for the failing path and a simpler
independent oracle for expected values. Keep tiny deterministic fixtures in the
ordinary test suite. Separate device, distributed and sandbox integration checks
when required.

| Layer         | Minimal challenge                                                                       | Observable assertion                                                                                                                                                        |
| ------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Config        | Nondefault budget, group size and coefficient plus an invalid mode                      | Values arrive unchanged at the sampler, loss and evaluator where intended. Invalid config fails before expensive work.                                                      |
| Data          | Shared family across splits, shuffled labels and duplicate IDs                          | Leak or mismatch is detected. Legitimately repeated prompts retain separate group IDs.                                                                                      |
| Verifier      | Known positives, near misses, malformed, contradictory, timeout and unavailable         | Correct status, reason, reward and inclusion at the worker boundary. No unexpected execution or vacuous passes.                                                             |
| Tools         | Two independent worlds, a failed call, repeated call and injected result                | Correct state, no cross-talk, right budget and no gradients on environment tokens.                                                                                          |
| Token path    | Section 7 ledger with unequal padding and actual tokenizer                              | Original sampled IDs, shifts, masks and old scores align. Changing padding has no effect.                                                                                   |
| Behavior      | Known categorical sampler plus frozen replay and stale version                          | Frequencies match the declared transformed distribution within sampling uncertainty. Aligned replay passes and wrong-version data fails or follows the declared correction. |
| Group         | Section 9 vector, independent constant group, singleton, permutation and split          | Correct finite advantages and exact eligibility. No mixing or accidental local baseline.                                                                                    |
| Policy        | Section 10 table, mixed lengths, sparse indices and frozen reference                    | Scalar, derivative, selected-token order, denominator and stop-gradient boundaries agree.                                                                                   |
| Critic and KL | Sections 11 and 12 numeric cases                                                        | Terminal handling, returns, KL direction, sign and gradients match an independent calculation.                                                                              |
| Reduction     | Section 13 unequal counts, empty rank and tail accumulation                             | Same gradient and update as full batch. Nonfinite on one rank causes consistent handling without hanging.                                                                   |
| Optimizer     | Valid step, zero signal with momentum, overflow, valid step                             | Right parameters change. Counters, scaler and moments follow the actual skip semantics.                                                                                     |
| Lifecycle     | Two collections, multiple updates, forced interruption, resume and bad shard            | Next inputs, state, guards, reference, exported artifact and total spend reconcile.                                                                                         |
| Evaluation    | Four attempts with two correct, unequal cells, missing/duplicate IDs and a failed floor | Correct metrics, uncertainty unit and promotion result. Impossible or incomplete comparisons are visible.                                                                   |
| End to end    | Tiny solvable environment with one objectively better action                            | From a fixed mixed batch the intended action becomes more probable with a small isolated gradient step. Check held-out variants and known-bad controls.                     |

### How test code creates false confidence

- **Same bug twice.** Expected values computed by the production helper,
  snapshots regenerated on failure and mocks that supply already-correct masks
  skip the contested logic. Hand-label a ledger or use independent enumeration
  and a dense forward.
- **Degenerate fixtures.** Equal lengths, all-one rewards, batch size one, no
  actual step, identical references, zero KL coefficient, no padding and a
  single worker leave many branches indistinguishable. Pick values that force
  different answers.
- **Weak assertions.** Shape, finite loss, nonzero gradient, a returned path or
  an exit code alone prove little. Assert sign, scale, values, gradient
  recipients, state changes, reason and artifact contents. Check both success
  and rejection.
- **Broken numerical checks.** Use double precision and central differences away
  from clipping kinks. Hold sampled actions, old scores and detached targets
  fixed. Compare with absolute and relative tolerances and disallow unexpected
  nonfinite equality.
- **Stochastic flakiness.** Fix random streams for deterministic parity. For
  distributional tests use enough samples, calibrated error bands and
  independent replications. Avoid requiring monotone improvement from every
  noisy update.
- **Mocks hide integration errors.** Verify fake interfaces against real
  serialization, async ordering and failure protocols. Include at least one
  small path through actual packing, model, scoring, update and reporting where
  feasible. Use only trusted fixtures in local execution.
- **Tests never execute.** Confirm collection counts, parametrization,
  skip/xfail reasons, dependencies, device selection, CI targets, timeouts and
  worker exit codes. Ensure subprocess exceptions reach the parent. Rerun
  without cached results where relevant.
- **Fixing the test to accept the bug.** Establish expected semantics from the
  contract and an independent counterexample. In an isolated copy, try swapping
  rewards, shifting a mask, reversing a ratio, changing a denominator or
  dropping a failed case. Confirm the relevant test fails. Keep the regression,
  discard the mutation.

## 17. Recovery

**Start here.** Find the first affected artifact and first update that consumed
it. Follow dependency edges through replay, optimizer moments, curriculum, early
stopping, checkpoint selection, downstream runs and published metrics. Preserve
old evidence and version corrections.

| Defect boundary                                                     | What can survive                                                                              | Recovery and verification                                                                                                                                                        |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Display-only aggregation                                            | Weights and raw records if training and selection used independent correct values             | Rebuild metrics, audit alerts and replace misleading claims. Check that no controller read the display value.                                                                    |
| Eval-only scoring or join                                           | Candidate weights and valid saved generations                                                 | Rescore both sides if raw attempts and identities are complete. Otherwise regenerate matched evals. Rerun selection and gates.                                                   |
| Feedback from eval into selection or training                       | Checkpoints before the first affected decision                                                | Recompute decisions. If the training path changed, fork before the first affected action. Repeated adaptive use may require a new confirmation panel.                            |
| Held-out contamination                                              | Potentially useful weights with limited claims                                                | Quarantine exposed panels. Evaluate on independently held-out families. Retrain on a clean split if the design requires exclusion or the original comparison must be reproduced. |
| Wrong verifier, reward, groups or trajectories before any update    | Correctly identified raw attempts if policy, environment and sampling eligibility still match | Rescore, rebuild groups, check support, replay and selection. Regenerate missing or invalid samples under the intended policy.                                                   |
| Wrong gradient, stale behavior or corrupted optimizer after updates | Last verified clean training boundary including state                                         | Restore or restart, invalidate dependent caches and queued work, rerun the affected interval and re-evaluate descendants. Rescoring cannot undo applied updates.                 |
| Broken restore or export                                            | Last independently validated snapshot                                                         | Reconstruct only proven state, fork on uncertainty and compare fresh reload with a control. Re-export and evaluate the actual deliverable.                                       |
| Unsafe grader or exposed private data                               | Evidence retained under appropriate controls                                                  | Contain execution, restrict access and follow the project's incident process. Requalify the boundary with trusted fixtures before reuse.                                         |

### Worked investigations

**A. Reward jumps after a parser change.** Keep outputs fixed and cross-score
old and new actor samples with both parser versions and an independent
adjudicator. If both actors gain only under the new parser, inspect
disagreements such as a correct intermediate number followed by a wrong final.
Test a legitimate alternative spelling too. Repair extraction, replay the four
cells and trace whether invalid positives reached gradients. If they did, the
new scores repair measurement only.

**B. Mixed groups vanish after scaling out.** On a fixed collection with rewards
[1,1,0,0], two local shards [1,1] and [0,0] each yield zero centered advantage.
The full group gives [.5,.5,−.5,−.5]. Check global IDs, sharding and timing of
normalization. Co-locate groups or compute their statistics across shards, then
compare gradients and effective denominators with one process. Increasing G
cannot repair the incorrect reduction.

**C. A checkpoint wins only on the dashboard.** Suppose the parent solves 8/10
and the candidate reports 8/8 after two timeouts disappear. Recover all ten
expected IDs. If both timeouts are candidate failures the result is 8/10. If
infrastructure failed, the full result is between 8/10 and 10/10. Resolve the
missing attempts under the declared protocol before promotion. Check whether the
same timeout filter entered training.

A repair report should state the evidence, affected versions and uncertainty,
the change, tests actually run and skipped, what must be rescored or retrained
and the remaining decision. A passing local regression does not establish that a
historical run was clean.

## 18. Worked rollout audit

Suppose users need a support agent to **correct a delivery address**. A frozen
sampling pilot meets the project's requirement for groups containing both a
success and a failure. Does that justify a longer training run?

| Pilot task         | All correct | Mixed | All wrong |
| ------------------ | ----------: | ----: | --------: |
| Look up an address |          32 |    32 |         0 |
| Correct an address |           0 |     0 |        64 |

The aggregate is 32/128, enough for this example's 25% rule. Every mixed group
comes from lookup. With centered binary rewards the update receives no direct
contrast on corrections. First check that a valid correction changes the
simulated state and earns credit. If so, inspect the failed attempts for a
shared obstacle, such as an omitted tool in the prompt. Changing the optimizer
cannot restore a missing tool. If the tools work but the model rarely succeeds,
a simpler correction task might yield a useful contrast. Test that explanation
before scaling. A pilot cannot tell us whether a trained checkpoint already
improved.

Suppose training did run. On 100 matched held-out requests the candidate gains
12 lookups and loses four corrections, with everything else unchanged. The
eight-point aggregate win hides a loss on the behavior that motivated training.
Report the actual gate result separately. If the product goal was lookup alone
and correction performance stayed intact, the same pilot distribution could be
appropriate. Interpret the evidence against the goal.

### Reconcile the job

Consider a run with four data-parallel ranks, equally sized prompt groups and a
fixed action budget per response. Treat these numbers as an example. Calculate
the corresponding quantities for the active recipe.

| Quantity                                                  | Expected before interruption or skips                                                                   |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| 512 prompts, 16 per collection, 4 draws per prompt        | 32 collections, 64 trajectories per collection, 2,048 trajectories overall                              |
| Two global minibatches per collection                     | 64 update opportunities. At 4 ranks each minibatch has 2 groups per rank.                               |
| 1,024 action budget and 32 global responses per minibatch | Fixed Dr. GRPO denominator 32,768 per full update, even if generation ends early                        |
| 8 pilot batches and minimum mixed fraction .25            | 128 pilot groups. At least 32 mixed groups for the aggregate gate, with complete untruncated collection |
| `kl_coeff = 0`                                            | No reference penalty. The old-to-current diagnostic can still trigger a guard.                          |

Check the unrounded fraction against the gate, including its equality rule.
Compare pilot and training prompts, sampler, exclusions, verifier, retry policy
and actual budget. Trace the resolved worker payload through collection,
optimizer steps and the saved checkpoint before attributing a result to RL.

### Follow a trajectory

1. **Reassemble the collection.** Join each prompt and its four draws by ID.
   Shuffle verifier completion order. A missing or delayed result must not
   inherit a neighboring response's reward. Distinguish a genuine zero reward
   from an unavailable verdict.
2. **Reconstruct the update.** For rewards [0, 1, 1, 0], the centered advantages
   are [−0.5, 0.5, 0.5, −0.5]. Dividing by the population standard deviation
   without an epsilon would give [−1, 1, 1, −1]. Check the declared variant
   before splitting groups across microbatches. A split into [0, 0] and [1, 1]
   with local centering would erase the entire signal.
3. **Replay actions.** Compare the stored behavior log probabilities with an
   independent forward on the sampling snapshot. Align target IDs, masks and old
   scores across tool observations and the final stop. Check both minibatches
   before applying any update. After the first step, the current policy can
   legitimately differ from the sampler on the second minibatch.
4. **Account for normalization.** With the fixed denominator above, 32 responses
   averaging 100 scored actions still use 32,768 as the denominator. Dividing by
   3,200 instead multiplies the gradient of the same numerator by 10.24. Verify
   the reduction on unequal lengths, a rank with no signal and a partial
   collection under the intended tail policy.
5. **Test recovery and evaluation.** Interrupt at a supported boundary. Compare
   the next task IDs, behavior version, reference, optimizer state and counters
   with an uninterrupted run. Regrade a fixed held-out panel with an independent
   verifier and examine successful and failed outputs before attributing weak
   gains to the optimizer.
