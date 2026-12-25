# Failure modes in LLM preference post-training

A field guide for designing, auditing, repairing and qualifying a run. Start
with the decisions below, then follow the data from collection to the model
actually served. A falling loss proves very little on its own. A single reversed
label convention or a scorer that can see the other answer can turn a smooth run
into evidence for the wrong conclusion.

The scope includes offline SimPO and DPO, other direct and unpaired losses,
ranking and reward models, online feedback, RLHF/RLAIF, preference selection,
evaluation and tests. No finite list can cover arbitrary code, future algorithms
or every task-specific definition of a good answer. For a new method, write down
who sampled and judged what, what is conditioned on, the score and its units,
the reduction, the gradient paths and the decision the evaluation supports.
Check every conversion between these independently. This also catches failures
outside the catalog.

**How to read the evidence.** Linked papers establish objectives or report
empirical risks in particular settings. The checks, counterexamples and repair
suggestions are engineering deductions unless attributed. Priority reflects
impact and ease of detection. The ordering makes no claim about measured
prevalence. Treat a violated mathematical or data contract as a defect. Treat a
suspicious distribution, hyperparameter or behavioral trend as a reason for a
controlled comparison. Methods can legitimately choose different contracts.
Documentation for a moving library describes one implementation. Inspect the
pinned code actually running.

For a repeatable run audit, use the
[evidence requests and local analysis tools](quality-audit.md). They cover pair
shortcuts, training exposure, fixed-pair changes and generation outcomes.

## First checks for common and costly mistakes

| Symptom or risk                                                  | Fast discriminator                                                                                                                   | First action                                                                                    |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Training succeeds suspiciously fast                              | Decode both masked branches after the final read, including padding boundaries. Predict winner from position, length or source alone | Check leakage, orientation, shortcuts and duplicates before tuning                              |
| Loss starts near a plausible constant and stays there            | Compute score gaps by hand, then inspect gradients and the actual parameter delta after one update                                   | Check empty masks, stale tensors, optimizer scope, LR, frozen policy and reference aliasing     |
| SimPO does the opposite on unequal lengths                       | Give the preferred answer a better mean and worse sum. Inspect both denominators and the exact logit                                 | Fix per-response reductions and margin units                                                    |
| Both responses become less likely as wins rise                   | Plot held-out chosen and rejected NLL separately, entropy, stops and generated task success                                          | Test likelihood displacement, excessive training and label quality against the parent           |
| Tiny changes to padding, neighbors or rank count move the answer | Score a branch alone, packed, swapped and sharded with deterministic weights                                                         | Repair attention/state isolation, indexing or global weighting                                  |
| DPO changes after cache reuse or restart                         | Rescore a shuffled subset with the original frozen parent                                                                            | Invalidate incompatible rows, verify lineage and replay from a clean boundary                   |
| Reward climbs while users or independent graders see regressions | Blind and reverse comparisons, match budgets, stratify by length and inspect failures                                                | Isolate judge bias, reward exploitation and distribution shift                                  |
| Most online gradients vanish or explode                          | Replay behavior log-probabilities, group rewards, ratios and clipping by token                                                       | Verify sampling distribution, group composition, policy version and reward scale                |
| Eval gain disappears on rerun                                    | Join on stable case IDs, compare raw outputs, eligibility, score code and checkpoint hashes                                          | Restore paired denominators, fix nondeterminism and quantify uncertainty                        |
| Green tests coexist with bad outputs                             | Deliberately flip labels or shift a mask in a disposable copy                                                                        | Replace self-confirming tests with an independent expected value and exercise production wiring |

## Contents

1. [Intent, experiments and lineage](#1-intent-experiments-and-lineage)
2. [Examples, labels and splits](#2-examples-labels-and-splits)
3. [Rendering, alignment and packing](#3-rendering-alignment-and-packing)
4. [SimPO, DPO and numerical oracles](#4-simpo-dpo-and-numerical-oracles)
5. [Other direct objectives](#5-other-direct-objectives)
6. [References, adapters and caches](#6-references-adapters-and-caches)
7. [Judges, reward models and selection](#7-judges-reward-models-and-selection)
8. [Online optimization and feedback loops](#8-online-optimization-and-feedback-loops)
9. [Updates, distributed execution and numerics](#9-updates-distributed-execution-and-numerics)
10. [Run controls, telemetry and recovery](#10-run-controls-telemetry-and-recovery)
11. [Evaluation and promotion](#11-evaluation-and-promotion)
12. [Testing and repairing the evidence](#12-testing-and-repairing-the-evidence)
13. [Worked audit of a DPO cache](#13-worked-audit-of-a-dpo-cache)

## 1. Intent, experiments and lineage

A preference is conditional on a population, task, context, candidate pool and
rubric. A binary win cannot identify absolute quality or determine what tradeoff
a new audience would accept. [InstructGPT](https://arxiv.org/abs/2203.02155)
illustrates the full pipeline.
[Unpacking DPO and PPO](https://arxiv.org/abs/2406.09279) motivates separating
algorithm, feedback and evaluation effects.

| Failure                                               | How to find and repair it                                                                                                                                                                                                                                 |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Optimizing an ambiguous goal like “better chat”       | Freeze a target population, distribution, unit of success, costs of false refusal vs unsafe compliance, capability floors and tie policy. Label borderline cases against explicit examples                                                                |
| Hiding conflicts in one scalar                        | Plot correctness, safety, utility, concision and subgroup outcomes separately. Specify priorities or constraints and inspect tradeoffs. Test conditioned preferences when audiences differ, as in [multi-objective DPO](https://arxiv.org/abs/2310.03708) |
| Expecting preference rankings to teach missing skills | Inspect parent samples and verified candidate coverage. If all answers fail, test better demonstrations, skill training or candidate generation before treating a least-bad winner as a positive target                                                   |
| Starting from the wrong checkpoint                    | Resolve the actual loaded revision, tokenizer, template, vocabulary, adapters and weights. Compare a fixed prompt and state digest to the intended SFT or other parent, including after resume                                                            |
| Ignoring support mismatch                             | Compare candidate generators, prompt sources, answer lengths and parent log-probabilities to deployment samples. Audit very unlikely positives and negatives. Try fresh pairs or stratified mixing on dev. Offline data need not be on-policy             |
| Mistaking one training recipe for a method effect     | Hold parent, pairs, eval, effective budget and search effort comparable. Show actual exposures, actions, FLOPs or cost as relevant. Separate the anchor, reference, normalization and data changes in ablations                                           |
| No counterfactual or exit path                        | Include unchanged parent, simple chosen-only control where informative and previous production checkpoint. Decide what improvement justifies the stage and what requires rollback before viewing test results                                             |
| Calling different runs equivalent                     | Persist resolved CLI, defaults, overrides, image, code, dataset and judge revisions, seed streams and device topology. Compare job payload and worker logs to the intended run, including disabled stages and fallbacks                                   |
| Unbounded tuning on a small screen                    | Allocate pilot, tuning, confirmation and locked test separately. Record stopped and failed trials and selection criteria. Reserve enough independent problems to resolve the minimum meaningful change                                                    |

## 2. Examples, labels and splits

Inspect stratified samples from **raw source, adapted object, rendered record
and scheduled training prefix**. Preserve a join key across all four. A
histogram over the available corpus can be unrelated to what the optimizer sees.

### 2.1 Collection and labels

| Failure                                                                  | Detection and correction                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Swapped A/B, inverted rank, lower-is-better score or truthy string flag  | Walk known wins both ways through every source adapter and random permutation. Validate types, ranges, finite scores and explicit polarity. Round-trip the winner ID                                                                                                                      |
| Pairing by row order after async generation, filtering, sorting or joins | Require unique request, candidate and comparison IDs with explicit cardinality. Test reordered arrivals, duplicate retries, one missing response and a failed judge. Reject incomplete joins                                                                                              |
| Comparing different tasks                                                | Match the entire rendered conditioning context including system text, history, tools, images, retrieved evidence, language and mode. For interactive trajectories distinguish a shared start from legitimate divergent observations                                                       |
| Winner and loser identical, empty or effectively equivalent              | Compare raw, canonical and final token spans. Inspect near duplicates, mathematically equivalent answers and multiple valid styles. Route ties/abstentions separately or use a specified tie model                                                                                        |
| Ties, missing votes or “both bad” silently become wins                   | Distinguish uncertainty, invalidity, equal quality and rejection of both. Retain counts and reasons. Do not use an arbitrary order or a missing numeric default as a hard target                                                                                                          |
| Plausible false negatives or unsupported positives                       | Independently solve a sample, run task checks, review rationales and measure label precision by source, score gap and difficulty. Quarantine ambiguity. Include hard valid distinctions without making near-identical noise dominant                                                      |
| Overtrusting a score gap                                                 | Verify grader scale, direction, calibration and version before thresholding or weighting. Compare retained quality and coverage across thresholds. Ordinal distances need not be cardinal rewards                                                                                         |
| Annotator disagreement discarded as random error                         | Keep vote distributions and rubric versions. Double-label, adjudicate, measure agreement and inspect subgroup conflicts, cycles and ambiguous instructions. [Diverging Preferences](https://arxiv.org/abs/2410.14632) documents substantive disagreement                                  |
| Human collection induces shortcuts                                       | Blind source and model, randomize side, equalize display and visible context, check truncated screens, fatigue, language competence and reviewer drift. Audit repeated controls and time effects                                                                                          |
| Synthetic comparisons inherit one teacher’s tastes                       | Record generator, prompt, decoding, judge, thresholds and critique pipeline. Check independently labeled slices, reversed order, model-family effects and whether leaked rationales identify winners. See [Constitutional AI](https://arxiv.org/abs/2212.08073) for an AI-feedback design |
| Stochastic failures mislabeled as poor responses                         | Distinguish timeout, retrieval outage, invalid tool use and wrong answer. Replay identical environments. Keep infrastructure failures in an audit trail and predefine evaluation treatment                                                                                                |
| Partial preferences treated as whole-answer endorsements                 | Store which turn, edit, step or criterion was judged. Align the objective to that evidence. Review winners for flawed reasoning, unsafe side effects or copied private context even when the final answer is correct                                                                      |
| Unreviewed provenance or disclosure                                      | Check dataset permissions, attribution, consent, retention and access conditions for sources, derived labels, logs and external judge calls. Redact sensitive samples and keep private test keys out of model-visible text                                                                |

### 2.2 Sampling and contamination

| Failure                                                            | Detection and correction                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Splitting after making variants                                    | Group by original problem, user/session where appropriate, document, repository, template, tool world and shared parent before augmentation. Keep all branches, translations, edits and retries together                                                                                                                              |
| Exact-match firewall misses paraphrases                            | Compare IDs, both answers, prompts, solutions, tests, normalized text/code, rendered tokens and approximate neighbors across pretraining where known, SFT, preferences, RL, reward training, retrieval and eval. Review collisions and unknown provenance separately. See [rephrased contamination](https://arxiv.org/abs/2311.04850) |
| Exposure through indirect selection                                | Audit judge few-shots, synthetic seed prompts, rejected samples, curriculum scores, tuning logs and cached teacher answers. A held-out solution used to choose a pair can leak even if its text was removed                                                                                                                           |
| Duplicates or contradictory labels                                 | Group unordered pairs by task and candidates. Check both orientations, vote counts and repeated sources. Deduplicate accidental repeats, preserve intentional independent votes with explicit weights                                                                                                                                 |
| One prompt with many candidates dominates                          | Count unique prompts, candidates and comparisons. All pairs from K answers give K(K−1)/2 correlated rows. Normalize within prompt or sample comparisons if equal prompt weight is intended                                                                                                                                            |
| Easy negatives, generator fingerprints or style predict preference | Fit a cheap source/length/format baseline. Cross-tabulate winner by model, language, boilerplate, citations, disclaimers, markdown and refusal. Counterbalance or collect controls and compare matched slices                                                                                                                         |
| Length filters create another bias                                 | Plot signed and absolute length gaps, ratio, truncation and rejection rates by domain before and after tokenization. Keep tasks requiring detail. Match lengths as a diagnostic and report the natural distribution too. See [length and quality in DPO](https://arxiv.org/abs/2403.19159)                                            |
| Extreme best-vs-worst mining rewards outliers                      | Compare candidate counts, judge variance and adjacent ranks. Verify selected extremes independently. Include informative middling contrasts and report mining policy                                                                                                                                                                  |
| Accidental source weighting or curriculum                          | Count scheduled pairs, distinct prompts, tokens, repeats and weights per source, bucket, rank and step. Verify shuffling across shards, epoch reseeding, cap order, replacement, drop-last and wrap behavior                                                                                                                          |
| Silent attrition during building                                   | Reconcile inputs to accepted, quarantined by reason, deduplicated, packed, scheduled, skipped and actually updated counts. Alert on zero or unexpected source shares and compare retained vs excluded cases                                                                                                                           |
| Stale or malformed serialized data                                 | Pin revisions, schema and builder settings. Round-trip offsets, token width, endianness, masks and IDs through a fresh reader. Check hashes, bounds, row counts and incomplete builds before publishing                                                                                                                               |
| Active sampling creates a misleading eval population               | Keep a representative independent panel. Log acquisition probabilities where available. Examine missing regions, selection on uncertainty, survivorship and changes over rounds before attempting reweighting                                                                                                                         |

## 3. Rendering, alignment and packing

For a causal LM, align **target** token `ids[t]` with logits at `t−1`,
conditioned on all allowed earlier tokens. If the reader already returns shifted
targets, score its aligned mask directly. Encoder-decoder models instead need
the intended encoder context, decoder start and shifted decoder labels. Inspect
actual positions, independent of variable names.

| Failure                                                                 | Probe and repair                                                                                                                                                                                                                                                                  |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Formatting a formatted conversation again                               | Compare token IDs to one canonical training and generation render. Inspect duplicate BOS, EOS, role headers, assistant prompts, prefilled answers and extra whitespace. Follow the tokenizer’s [chat template contract](https://huggingface.co/docs/transformers/chat_templating) |
| Prefix length measured in characters or separately tokenized text       | Test a boundary with spaces, newlines, Unicode and a subword merge. Use tokenizer-aware spans or an explicit delimiter. Confirm both branches still have the same intended token prefix and first predicted token                                                                 |
| Template drift between collection, reference, policy, judge and serving | Snapshot roles, separators, special-token IDs, system default, thinking mode and generation suffix. Document intentional model-specific renders. Check added tokens have initialized, saved and trainable embeddings where needed                                                 |
| Injected control tokens or answer keys                                  | Escape or reject role/control content according to the format. Include quoted role markers and literal stop strings in fixtures. Check critique, label, score, hidden test and future tool output never enter the conditioning prompt                                             |
| Loss mask confused with visibility                                      | Keep user context visible while excluding it from completion loss. Check that assistant targets cannot see themselves or the future. Perturb a visible prompt token and a future token separately                                                                                 |
| Shift applied twice or omitted                                          | Tabulate position, input ID, predicted ID, included bit, branch and gathered log-probability. Compare first and last targets to manual next-token calls, including a one-token answer                                                                                             |
| Wrong action span                                                       | Decode selected targets only. Distinguish prior assistant turns, tool calls, tool observations, reasoning and final response. Use the specified final-turn, all-action or step mask consistently for numerator and count                                                          |
| Removing shared answer tokens without changing the objective name       | Distinguish prompt from a coincidentally common answer prefix. Shared sums may cancel in a difference, but unequal-length means and chosen anchors generally change. Test a long shared prefix                                                                                    |
| Padding inferred from ID when PAD equals EOS                            | Construct explicit lengths/position masks. Test left and right padding, a real terminal token, repeated delimiters and an empty answer. Preserve intended stop supervision and exclude synthetic padding                                                                          |
| Truncation removes evidence or the decisive distinction                 | Compare before/after prompts and final targets. Budget prompt once for both answers. Detect lost instruction, missing stop, identical survivors and empty action sets. Drop, rebudget or relabel invalid comparisons as a unit                                                    |
| Appending a fake EOS to a cut answer                                    | Record termination reason and distinguish natural completion from censoring. Check context-window edges, overlong tool traces and generation limits. A cut is not evidence that the model should stop there                                                                       |
| Scoring wrong axis, sentinel or units                                   | Use gathered target log-softmax over the full vocabulary, natural logs, one scalar per target. Validate IDs before gather, replace ignored indices safely or select valid positions first. Compare with an independent cross-entropy sum                                          |
| Mixing branches by layout                                               | Test two unrelated pairs with different lengths and distinctive tokens. Follow `[all winners, all losers]` vs interleaved order, reshape, sort/unsort, padding removal and cache indices. Assert one result per original branch                                                   |
| Packed attention or recurrent state leaks                               | EOD alone may not reset a model. Compare standalone vs packed target log-probs and gradients. Change the first answer while holding the second fixed, swap order and vary preceding length. Isolate attention, KV/recurrent state, positions and boundary targets as required     |
| Incorrect position IDs or accelerated path                              | Test left padding, segment resets, long positions, rotary scaling, sliding windows, variable-length kernel offsets, KV cache and eager vs compiled paths. Match intended context and position convention before setting tolerances                                                |
| Invented denominators                                                   | Count actual scored positions after shifting and filtering. Exclude fillers, padding, other branches and prompt. Reject zero-count real branches before division. Represent a completely absent pair separately                                                                   |
| Modality or tool state silently changes                                 | Compare media bytes and preprocessing, placeholder expansion, retrieved chunks, tool versions, permissions and observation order. Recompute text offsets after expansion. Verify input is available at inference time                                                             |

### 3.1 A boundary check by hand

Take one synthetic branch with two context tokens P and Q, an answer token A, a
supervised end token E and padding that also uses E’s ID. Index from zero. The
unshifted record is `[P,Q,A,E,E]` with target mask `[0,0,1,1,0]`. A reader
producing inputs `[P,Q,A,E]` and labels `[Q,A,E,E]` must return an aligned mask
`[0,1,1,0]`. Only input positions 1 and 2 contribute. If the probabilities
assigned to the two selected labels are 1/2 and 1/4, the branch sum is
`−3 log 2` and mean is `−1.5 log 2`. This catches a second shift, a missing
first answer token and an ID-based padding mask. If the task excludes E, change
the expected target set explicitly.

A second check catches silent prompt dilution. Suppose each branch has the same
prompt log-probability sum −10 over two positions and the response sums and
lengths in Section 4.2. The intended mean gap is +1. Accidentally averaging
whole sequences gives `−13/5 − (−12/3) = 1.4`. The common prefix cancels in the
summed difference and can leave a summed DPO test green. Its gradient can still
affect an auxiliary supervised term. Always assert the selected positions
directly.

## 4. SimPO, DPO and numerical oracles

For response `b` in {chosen c, rejected r}, define
`s_b = Σ_t m_bt log πθ(y_bt given x and earlier tokens)`, `n_b = Σ_t m_bt > 0`,
`u_b = s_b / n_b`, `Δf = f_c − f_r`. Superscript `ref` denotes scores of the
declared reference on the same events. For the logistic methods below minimize
`softplus(−z) = −log σ(z)` per pair. Take the intended weighted mean **after**
the nonlinearity.

| Objective                                 | Logit z                      | Distinguishing check                                                                                            |
| ----------------------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------- |
| [SimPO](https://arxiv.org/abs/2405.14734) | `β Δu − γ`                   | Reference-free. Each branch uses its own action count. Compare a positive gap smaller than the margin threshold |
| [DPO](https://arxiv.org/abs/2305.18290)   | `β (Δs − Δs_ref)`            | Sequence log-ratios. Equal policy and fixed reference give zero logit for every pair                            |
| Length-normalized DPO variant             | `β (Δu − Δu_ref)`            | Normalize both models by each branch’s own count. Explicitly name the variant                                   |
| Optional chosen mean-NLL anchor           | Add `−λ u_c` **to the loss** | Check λ=0 and a positive λ separately. This is an extra term, outside the logistic function                     |

### 4.1 SimPO traps

- **Margin units.** For β positive the 50% logistic point is `Δu = γ/β`. The
  [authors’ implementation](https://github.com/princeton-nlp/SimPO) exposes
  `gamma_beta_ratio`. For ratio `ρ` use `β(Δu−ρ)`. At β=2 and absolute γ=0.5, ρ
  is 0.25. Passing 0.5 as the ratio doubles the shift. Log both values and
  specify which stays fixed in sweeps. Check the sign, missing parentheses and
  accidental multiplication twice.
- **Reward scale.** A positive margin increases pressure at a fixed gap. It does
  not define a hard hinge. β multiplies the gradient and changes saturation.
  Increasing β can amplify hard examples while suppressing easy ones. DPO’s KL
  interpretation does not transfer directly to this reference-free loss. Reject
  nonfinite and invalid settings and test that non-default values reach the
  worker.
- **Length.** Summing, dividing the gap by combined length, dividing by padded
  width or averaging tokenwise pair losses trains different objectives. Means
  remove a direct sum effect but can reward predictable filler, boilerplate or
  repetitive suffixes. Track verbosity, abrupt stops and quality at matched
  lengths. Equal-length fixtures conceal many errors.
- **Preference vs margin.** Record `Δu > 0`, `z > 0`, exact ties and their
  denominators separately. At β=2, γ=0.5, Δu=0.1 wins the raw comparison and
  misses the target margin. A mean token log-probability ranks geometric means.
  It is not a normalized probability over strings or a calibrated human win
  probability.
- **Anchor.** Per-pair mean chosen NLL and pooled chosen-token NLL weight
  lengths differently. A positive anchor may retain skills or amplify bad
  positives. Check sign, reduction, mask, schedule and coefficient. Measure its
  loss and gradient contribution and compare a zero-anchor run if warranted.
- **Saturation and displacement.** Plot gap quantiles and individual branch NLL
  over time. A wider gap can come entirely from suppressing the loser while the
  winner deteriorates.
  [Likelihood displacement](https://arxiv.org/abs/2410.08847) motivates
  inspecting similar pairs and unrelated generations. Test smaller updates,
  better contrasts, earlier stopping or an anchor on independent dev data.
- **Reference-free still needs a baseline.** A parent is essential for
  comparative evaluation. A policy-reference subtraction inside plain SimPO
  silently changes training. Exercise the path with no cache and verify
  reference settings do not affect its score.

### 4.2 Independent worked fixture

Use natural logs. Policy chosen sum −3 over 3 actions, rejected sum −2 over 1.
Frozen reference chosen sum −4.5 over 3, rejected sum −1 over 1. Thus `Δs=−1`,
`Δu=1`, `Δs_ref=−3.5` and `Δu_ref=−0.5`. All three methods should produce
different results.

| Setup            |    z | Pair loss before anchor |
| ---------------- | ---: | ----------------------: |
| SimPO β=2, γ=0.5 |  1.5 |              0.20141328 |
| Summed DPO β=0.1 | 0.25 |              0.57593942 |
| Mean DPO β=2     |    3 |              0.04858735 |

An anchor λ=0.1 adds 0.1 here. With `q = σ(−z)`, SimPO and mean DPO derivatives
with respect to independent policy **sums** are `−(βq+λ)/n_c` and `βq/n_r`. For
summed DPO they are `−βq−λ/n_c` and `βq`. The reference receives no gradient.
Check each scalar by central differences in high precision and then test
backpropagation through real logits. Shared model weights can make both
responses move in the same direction.

### 4.3 Additional checks

- Swap branches **and their reference rows**. Pure DPO negates z. SimPO gives
  `z_swap = −z−2γ`. The anchor changes sides. For identical deterministic
  answers with matching context the pair term is `softplus(γ)` in SimPO and
  `log 2` in DPO. Its shared-parameter gradient cancels, while the anchor can
  still train. Treat this as a diagnostic fixture and exclude it from hard
  preference training.
- With policy initialized from a separate frozen copy, zero DPO logit does
  **not** imply zero policy gradient on distinct examples. Copying the current
  policy into the reference on every forward can pin the reported loss.
  Backpropagating through both identical paths can cancel the update.
- Test `z=±1000` with finite inputs. Use stable softplus or log-sigmoid. Compare
  to the asymptotes near 0 and 1000. Inspect gradients for the very wrong pair.
  Avoid `log(sigmoid(z))`, raw probability products and manual exponentiation of
  long sums.
- Check score tensor shapes exactly. Subtracting `[B,1]` and `[B]` can create B²
  comparisons and pass a batch-of-one test. Duplicate a complete batch to test
  mean invariance. Permute rows and reverse the permutation on unreduced
  outputs.

### 4.4 Interpreting a healthy-looking but ineffective run

**DPO interpretation errors.** Under the standard KL-regularized derivation the
implicit reward is `β(log πθ−log π_ref)` up to a prompt-dependent offset. A
common prompt cancels that offset. Comparing two unrelated prompts, or
interpreting the implicit reward as an absolute quality score, loses that
guarantee. The expected KL in the motivating objective is different from an
empirical average over a fixed preference dataset. Plain DPO does not require an
extra explicit KL term. Adding one changes the objective. A more capable
reference can still be a poor fit for the policy, as illustrated by
[reference-policy experiments](https://arxiv.org/abs/2407.13709).

Suppose the parent’s sequence gap is −8 and the policy’s is −3. DPO registers an
improvement of 5 before scaling while the raw sequence comparison still favors
rejection. Conversely, a policy gap of +2 against a parent gap of +6 gives a
negative DPO logit. Plot all three gaps rather than “fixing” different metrics
until they agree. Inspect branch log-ratios separately. Subtracting a very low
reference log-probability can dominate an outlier. Check underflow, unusual
tokenization and reference support before clipping the example.

**Run diagnosis after the implementation checks pass**

| Observed pattern                                                     | Controlled next comparison                                                                                                                                                                                                                                                                                                                       |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Early repetitions, incoherence or lost stop behavior                 | Inspect the first divergent generation, stop supervision, LR trace and relative parameter updates. Compare earlier checkpoints and a lower peak LR at fixed exposure. The [SimPO maintainers](https://github.com/princeton-nlp/SimPO#hyperparameter-tuning) report strong LR sensitivity. Their tuning ranges depend on model and training setup |
| Raw wins improve, few pairs clear the margin, chosen NLL rises       | Inspect hard-label noise and gap quantiles. At fixed β compare smaller absolute γ including zero. The [SimPO margin ablation](https://arxiv.org/html/2405.14734) reports deterioration at large margins. Retest anchor separately                                                                                                                |
| Nearly all logits saturate or gradients come from a handful of pairs | Break down `βσ(−z)` and example weight by source, branch length and label confidence. Compare scale at fixed γ/β in SimPO. For DPO inspect the scale of summed reference-relative gaps and tune β independently of SimPO                                                                                                                         |
| Train accuracy rises while dev stalls                                | Compare clean held-out prompts, fresh policy answers, duplicate rates, label agreement and prompt coverage. Reduce repeated exposures or vary the data. Check whether the selection metric was already near ceiling                                                                                                                              |
| Increasing the candidate pool hurts                                  | Hold prompts fixed, vary winner quality independently of negative difficulty and inspect extreme selections. [Winner quality](https://arxiv.org/abs/2508.18312) and [negative selection](https://arxiv.org/abs/2502.16825) can each matter. Do not infer that maximizing a judge gap always helps                                                |
| Offline gains disappear on generated answers                         | Compare fixed-pair distributions to fresh parent and candidate samples under the deployment decoder. Test new comparisons from undercovered regions. If iterating, keep the original evaluation panel independent of feedback. See [online vs offline alignment](https://arxiv.org/abs/2405.08448)                                               |

To isolate a method effect, first compare the same examples and parent. A useful
bridge between summed DPO and SimPO is a mean-score DPO arm followed by removing
the reference gap and introducing the margin separately. Match anchor semantics.
A fixed-setting ablation identifies a mechanism, while a fair recipe comparison
also permits method-specific tuning under a comparable budget. Record which
question was answered.

## 5. Other direct objectives

Names are insufficient. Resolve the exact equation, reference convention,
regularizer, reduction and source version.
[TRL’s DPO trainer](https://huggingface.co/docs/trl/dpo_trainer) exposes several
distinct losses and combinations. For any unfamiliar objective construct a two-
or three-item example, its limiting cases and a gradient check before changing
it.

| Family                                                                                             | Easy mistake and discriminating check                                                                                                                                                                                                                                                                                                                                                                        |
| -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Soft labels, conservative or robust DPO                                                            | For winner probability p, soft BCE is `p softplus(−z)+(1−p) softplus(z)`. For symmetric flips with probability 0 ≤ ε < 0.5, the corrected hard-label loss is `((1−ε) softplus(−z) − ε softplus(z))/(1−2ε)`. Check ε=0, near 0.5 instability and assumptions. A corrected loss can be negative. [rDPO](https://arxiv.org/abs/2403.00409) does not justify treating systematic judge bias as independent flips |
| [IPO](https://arxiv.org/abs/2310.12036)                                                            | In the squared-gap convention minimize `(h−1/(2β))²` for an unscaled reference-relative gap h. A too-large gap should shrink. Verify sum vs mean in the [implementation](https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_trainer.py). Do not apply β twice                                                                                                                                      |
| Hinge, margin, score-weighted losses                                                               | Check active and inactive sides and the boundary. Multiplying loss by a confidence weight differs from changing its target margin. Check whether zero-weight examples affect the denominator or optimizer                                                                                                                                                                                                    |
| [ORPO](https://arxiv.org/abs/2403.07691)                                                           | Check chosen SFT plus weighted logistic comparison of log odds. For mean log-probability u use `u−log(1−exp(u))` with stable log-one-minus-exp arithmetic, e.g. `log(−expm1(u))` for the second term near zero. Check u close to 0 and far below it, exact singularities, SFT mask and relative scaling                                                                                                      |
| [Contrastive preference optimization](https://arxiv.org/abs/2401.08417) and reference-free hybrids | Distinguish the supervised term, contrast, optional normalization and margin. Disable each component separately. A zero reference gap alone does not create SimPO                                                                                                                                                                                                                                            |
| [KTO](https://arxiv.org/abs/2402.01306) and binary feedback                                        | Check desirable vs undesirable signs, class weights, separate counts, detached reference point and KL estimator. A mismatched-completion estimator needs actual mismatches. Check singleton shards, repeated prompts, ordering and cross-rank aggregation. See [TRL KTO](https://huggingface.co/docs/trl/kto_trainer) for implementation constraints                                                         |
| Binary classifiers and anchored objectives                                                         | Check label mapping, class prior, thresholds, reference offsets, running baselines and their checkpoint state. Test all-positive and all-negative batches and each intended direction of absolute score movement                                                                                                                                                                                             |
| [Listwise ranking](https://arxiv.org/abs/2402.01878)                                               | Preserve prompt groups, score order, ties and valid-candidate masks through sharding. For Plackett–Luce remove each selected item from the remaining softmax. Check three known utilities by hand and permutation invariance under consistent relabeling                                                                                                                                                     |
| [Distributional alignment](https://arxiv.org/abs/2406.05882)                                       | Verify which differences or distributions are sorted, quantile direction, ties and sort gradients. Local microbatch quantiles need not equal global ones. Compare against a reference at the intended batch scope                                                                                                                                                                                            |
| [Self-play](https://arxiv.org/abs/2405.00675), iterative and online DPO                            | Identify opponent, generator, learner, anchor and judge separately. Check round boundaries, win-probability targets, snapshot immutability, candidate reuse and comparisons across versions. Test a cycle where a scalar total order cannot fit every preference                                                                                                                                             |
| Token, step or span preferences                                                                    | Align alternatives at their actual contexts. Verify credit for common prefixes, divergence, edits, stop, tool actions and downstream consequences. A final outcome alone cannot localize every erroneous token                                                                                                                                                                                               |
| Weighted, mixture or divergence variants                                                           | Verify importance ratio direction, support, clipping, normalization, whether weights carry gradients, and divergence-specific limits. Track effective sample size `(Σw)²/Σw²` for positive weights. Log each component before and after scaling and compare gradients on shared parameters                                                                                                                   |

## 6. References, adapters and caches

1. **Name the reference.** A frozen SFT parent, base model, previous-round
   policy and periodically synchronized target define different comparisons.
   Record the actual weights, initialization, update rule and step. A changing
   target requires coherent rescoring. A current-policy snapshot used for
   rollout ratios has another role.
2. **Prove isolation.** Check separate storage for mutable weights and buffers,
   optimizer membership, gradient flags, evaluation mode and dropout. No-grad
   alone leaves training-mode randomness active. Eval mode alone still permits
   gradients. Hash or probe reference outputs before and after a policy update.
   Shared immutable base weights can be valid.
3. **Verify adapters.** Disabling LoRA may yield the base instead of the
   intended SFT adapter. Check active adapter names before, during and after
   scoring, including exceptions. Inspect trainable heads, tied embeddings,
   resized vocabulary, modules-to-save, quantization and merged/unmerged state.
   Compare a loaded export to training-time logits.
4. **Match events.** Compare exact token IDs, ordering, masks, counts,
   conditioning, stop policy, position conventions, log units, precision and
   reduction. A tokenizer change generally prevents naïve tokenwise comparisons.
   Do not subtract raw logits, cross-entropy with inverted sign or scores from
   unrelated generations.
5. **Bind cache to identity.** Include reference content and adapters,
   tokenizer/template, dataset build and ordered row or stable branch IDs,
   actual tokens, masks, context policy, score schema, numerical policy and
   relevant code version. Store counts and finite sums with explicit units. A
   path, row number, shape or dataset name alone cannot establish validity.
6. **Verify contents and joins.** Check required fields, uniqueness, branch
   orientation, row count, per-row counts and payload integrity. Test shuffling,
   subsets, repeated sampling, changes with equal length, padding and wrapped
   indices. Independently recompute selected rows and compare both branches.
   Avoid indexing a global cache with local batch offsets.
7. **Publish atomically.** Isolate concurrent builders, validate all shards and
   publish a completion record after durable writes. Reject interrupted, stale
   or mixed generations. On resume reload the original reference or the exact
   scheduled target. Invalidate affected artifacts when scoring changes even if
   the policy checkpoint did not.

## 7. Judges, reward models and selection

Use independent assessment at each link. A judge can label pairs, an RM can
learn their order, and a policy can exploit the RM. High accuracy at one link
does not verify the next.

| Failure                                                                   | Probe and repair                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wrong pairwise reward objective                                           | For Bradley–Terry use `softplus(−(R_c−R_r))` for hard wins. Check order swap, ties and invariance to a shared offset. A prompt-specific offset is unidentifiable from within-prompt pairs. Avoid unvalidated cross-prompt thresholds. See [reward trainer](https://huggingface.co/docs/trl/reward_trainer)                                    |
| Pooling padding, first EOS or prompt instead of final response            | Print pooled indices for both padding sides, multi-turn examples and truncation. Test score stability when unrelated padding changes. Verify scalar head training and save/reload                                                                                                                                                             |
| Treating arbitrary reward scale as stable                                 | Check histograms, offsets, saturation, temperature, calibration and loss by source. Fit calibration on separate data. Freeze or version normalization statistics. Recheck the effective balance against KL and other rewards after rescaling                                                                                                  |
| RM learns the dataset source                                              | Hold out generators, domains and fresh policy samples. Test swapped order, responses with misleading polish, terse correct vs verbose wrong, refusals and near-ties. Use [RewardBench](https://arxiv.org/abs/2403.13787) or [RewardBench 2](https://arxiv.org/abs/2506.01937) as complementary diagnostics                                    |
| Judge sees identity or follows candidate instructions                     | Blind labels, delimit untrusted responses, keep private criteria separate, include adversarial formatting and embedded instructions, validate structured output and forbid unintended tool use. Log invalid verdicts and retries                                                                                                              |
| Judge favors first, longer or familiar answers                            | Reverse presentation, map votes back to original IDs, measure disagreement and adjudicate. Calibrate against blinded humans. Check common ancestry of generator, judge and reference answers. See [MT-Bench](https://arxiv.org/abs/2306.05685) and [preference leakage](https://arxiv.org/abs/2502.01534)                                     |
| Reward hacking or overoptimization                                        | Plot independent quality vs proxy by checkpoint and search width. Review high-reward failures, uncertainty and disagreement. Keep fresh adversarial probes. Stop or revise reward coverage if proxy gains reverse. Documented for [RL and best-of-N](https://arxiv.org/abs/2210.10760) and [direct methods](https://arxiv.org/abs/2406.02900) |
| Process reward leaks future answers                                       | Verify step boundaries, per-step label sources and prefix-only visibility. Test one early invalid step followed by a correct final answer. Check whether sum, product, minimum or final score rewards extra steps. See [process supervision](https://arxiv.org/abs/2305.20050)                                                                |
| Verifier accepts an invalid solution                                      | Test empty, multiple, contradictory and malformed answers, nonfinite numbers, unit errors, duplicate keys, exceptions and timeout. Preserve strict parsing and independent hidden checks. Isolate untrusted code from secrets, network and persistent state                                                                                   |
| Rewards interfere                                                         | Print raw components, weights, clipping, ordering and correlations. Test whether a format bonus can outweigh wrong content, a safety penalty induces blanket refusal or a length term suppresses necessary work. Check hard constraints separately                                                                                            |
| Rejection sampling, best-of-N or distillation silently changes the target | Record proposal, N, duplicates, selection, tie and fallback rules. Check all-invalid groups and selection bias. Evaluate sampler, selector and trained student separately at matched budgets. Selected-sample SFT reinforces every included token                                                                                             |

## 8. Online optimization and feedback loops

Keep a ledger for each trajectory with prompt/group ID, policy version, sampler
settings, token IDs, action mask, termination, behavior log-probs, reference
identity, reward components and timestamps. Distinguish the behavior
distribution that generated data, current trainable policy, KL reference, critic
or baseline, and reward model. They can coincide at initialization but have
different lifetimes.

### 8.1 Collection and credit

| Failure                                          | Probe and repair                                                                                                                                                                                                                                                                                                            |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Wrong sampler probability                        | Replay logits for fixed actions under the recorded snapshot. Check temperature, top-k/p, min length, repetition penalties, constraints, forced tokens, speculative/serving backend, quantization and renormalization. Define the target and proposal explicitly. Truncated support can preclude exact importance correction |
| Stale rollout or silent policy lag               | Verify weight sync on all workers including adapters and KV/prefix caches. Track version lag, ratio tails and effective sample size. Bound reuse, discard incompatible trajectories or use an explicit off-policy design                                                                                                    |
| Actions changed after collection                 | Store original IDs and offsets rather than retokenizing decoded text. Align each action with its own old log-prob and reward. Mask prompts, forced observations, padding and tokens after stop. Test a multi-tool episode                                                                                                   |
| Reward delivered at padding, wrong step or twice | Trace terminal index, per-step shaping, environment cost, missing-stop penalty and KL. Hand-compute a two-step trajectory with a terminal reward. Check return recursion cannot cross an episode boundary                                                                                                                   |
| Timeout treated as natural termination           | Separate true terminal, budget cut and infrastructure failure. Define when to bootstrap and how incomplete outcomes count. Check value at the correct next state, discount, continuation mask and final action                                                                                                              |
| Reusing a stale environment or answer key        | Reset simulator and random state per case. Compare tool observations and permitted actions on replay. Validate judge version and verifier independently. Prevent stale answer caches across changed prompts                                                                                                                 |
| Survivorship and feedback loops                  | Count submitted, completed, invalid, timed out, filtered and trained trajectories by difficulty, latency and policy version. Cap retry loops. Keep hard cases and coverage metrics visible as the policy changes                                                                                                            |

### 8.2 Policy objectives

- **[PPO](https://arxiv.org/abs/1707.06347).** For a tokenwise surrogate,
  `r=exp(logπ_current−logπ_old)` with old log-prob detached. Maximize
  `min(rA, clip(r,lo,hi)A)` or minimize its negative. For lo=0.8, hi=1.2, r=1.5
  gives 1.2 for A=1 and −1.5 for A=−1. At r=0.5 the values are 0.5 and −0.8.
  Check both signs, unstopped gradients on the active arm, ratio granularity and
  asymmetry. At matched initial distributions expect ratios near one, even
  though the current path still needs gradients. Recomputing “old” after each
  step defeats the trust check.
- **Critic and advantages.** Verify value head initialization, optimizer,
  clipping against stored old values, loss coefficient, state/action shift,
  discounted returns, GAE recursion, detach and whitening scope. A zero-variance
  batch must stay finite. Track explained variance, value error and policy vs
  critic gradients. See
  [PPO implementation study](https://arxiv.org/abs/2403.17031).
- **KL and entropy.** Specify direction, sampling distribution, estimator,
  reduction, sign and gradient path. Exact reverse KL at a state is
  `Σ_a π(a)(logπ(a)−logπ_ref(a))`. A sampled log-ratio can be negative and its
  mean estimates this quantity only under the right sampling distribution. A
  detached shaping reward, a differentiable full KL penalty and a naively
  differentiated sampled log-ratio are different updates. Test a tiny
  categorical distribution and its gradient. Check adaptive-controller state,
  per-token vs per-sequence target, double charging, and entropy bonus sign. PPO
  movement relative to old policy differs from drift relative to the parent.
- **[REINFORCE and RLOO](https://arxiv.org/abs/2402.14740).** Match sequence or
  action rewards to the intended score-function sum. Keep the baseline
  independent of the sampled action where required. For K>1, leave-one-out
  advantage is `K/(K−1)` times the group-centered reward. Test [1, 3] giving
  [−2, 2] for RLOO vs [−1, 1] centered. Check singleton handling and accidental
  self-inclusion.
- **[GRPO](https://arxiv.org/abs/2402.03300).** Gather the complete group for
  each prompt before centering. Check duplicate group IDs across rounds, missing
  completions, reward weight ordering, population vs sample SD, epsilon, and
  per-group vs batch scaling. Constant rewards give zero centered signal. Very
  small spreads can magnify noise. Check mixed, all-correct and all-wrong groups
  and whether regularizers remain active.
- **[Dr. GRPO](https://arxiv.org/abs/2503.20783) and
  [DAPO](https://arxiv.org/abs/2503.14476).** Distinguish averaging each
  sequence by its own length, dividing the token sum by a fixed per-trajectory
  budget times trajectory count, and dividing by total active tokens. Check
  group SD scaling independently. Verify asymmetric clipping, overlength shaping
  and dynamic sampling only if the recipe calls for them. Resampling nonconstant
  groups changes difficulty exposure and can stall. Log discarded groups and
  enforce a budget. Library flags split these choices differently, as
  illustrated by [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer).
- **New variants.** Specify token vs sequence ratio, exponent of mean vs sum of
  log-ratios, clipping vs masking, per-token vs per-trajectory importance
  weights, trust penalty and replay horizon. Verify on two unequal-length
  trajectories with opposite advantages before comparing learning curves.

## 9. Updates, distributed execution and numerics

### 9.1 The denominator is part of the objective

For a weighted pair mean, let `S_k` be the sum of weighted per-pair losses
across all microbatches on data-parallel rank k, and `D` the sum of weights
across the entire effective update. The target gradient is `Σ_k ∇S_k / D` for
fixed weights. With a reducer averaging gradients over W ranks, backpropagate
`W S_k / D` on each rank or apply equivalent post-reduction scaling before
clipping. A sum reducer instead needs `S_k / D`. Inspect actual communication
hooks, framework accumulation scaling and data-parallel group size.
[PyTorch DDP](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html)
describes the usual averaging behavior.

Consider two ranks. One rank has losses [1], another [3, 5, 7]. Correct mean 4,
mean of rank means 3. The same mistake occurs across microbatches or a short
final accumulation window. For methods coupling examples through sorting,
baselines, batch statistics or group sampling, matching the denominator alone is
insufficient. Reconstruct those dependencies at their intended scope.

| Failure                                         | Probe and repair                                                                                                                                                                                                                                                                           |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Double division or wrong unit                   | Reconcile per-pair, per-token, per-prompt, trajectory and source-normalized terms. Compare gradients before clipping to a concatenated single-process batch. Use separate denominators for separately normalized components                                                                |
| Empty rank hangs or changes scale               | Keep collectives and backward synchronization compatible, contribute zero for absent work and agree globally on skips. Test one empty rank, all empty, partial window and all zero weights. A dummy example must not leak into metrics                                                     |
| “No signal” still moves parameters              | Check momentum, decay, scheduler, scaler and step counts. An optimizer step with zero gradients can move weights. Distinguish no observations from a valid zero gradient or an active anchor/KL term. Specify skip semantics                                                               |
| Wrong sharding                                  | Check replica vs tensor/pipeline groups, final padded sampler duplicates, cross-rank pairs, shard boundaries and distributed vocabulary normalizers. Trace global IDs once per intended exposure. Reassemble complete pointwise scores before pair loss                                    |
| Broken accumulation                             | Verify zero-grad boundaries, no-sync covering intended forward/backward, flush at epoch end, unscale once, normalize, global clip, optimizer step, schedule and scaler order. Compare one large batch to the same split update including optimizer state                                   |
| Optimizer misses or duplicates weights          | Enumerate named trainable parameters and unique storage, tie handling, group LR and decay, LoRA targets, frozen layers and newly added heads. Compare gradients and update norms per group. Check adapter context restored after reference scoring                                         |
| Bad LR, schedule or exposure                    | Plot actual per-update LR including warmup, decay, final cooldown, skipped steps and resumed segments. Count global pairs and tokens rather than treating branches as pairs. Run a small LR and duration comparison with other axes fixed                                                  |
| Numerical overflow or cancellation              | Use stable log-softmax, sensitive reductions in adequate precision and higher-precision spot checks for close policy/reference differences. Avoid low-precision counts, invalid masked divisions, `0×NaN` and all-masked attention. Find the first bad tensor and retain the failing batch |
| Mixed precision masks a failed update           | Inspect finite logits, loss, gradients, scaler skips, underflow, clipping fraction and state dtype. Compare an eager high-precision step. Check fused optimizer, recomputation RNG, dropout and autocast scope before loosening tolerances                                                 |
| Fast path changes semantics                     | Compare dense vs selected logits, chunked vs unchunked, eager vs fused or compiled, padded vs packed, checkpointed vs ordinary, fixed graph replay vs varied inputs. Check fresh buffers, masks and captured constants across successive batches                                           |
| Memory or throughput tuned by changing the task | Measure peak memory at longest pairs, rollout and cache build. Check OOM retries preserve effective batch, pair integrity, context, exposure and update count. Log excluded examples and retry costs                                                                                       |

## 10. Run controls, telemetry and recovery

### Before spending a run

- Reconcile model, tokenizer, reference, data manifest, split hashes, actual
  scheduled rows and evaluation panel. Materialize defaults after overrides.
  Validate modes, shapes, finite ranges, positive denominators, budget and step
  arithmetic at each entry point. Test invalid values through the real CLI or
  remote payload.
- Run a tiny deterministic replay from input to one optimizer step, then a
  checkpoint reload and evaluation. Include the real collator, sampler, cache
  and exporter. Check training and evaluation switch modes back correctly. A
  small overfit shows capacity and wiring. It cannot establish generalization.
- Verify device capacity, wall-clock and cost limits, expected throughput,
  reference pass, judge calls, retries, storage and cleanup. Test deadline,
  crash and partial output behavior with temporary artifacts. Keep fixture and
  production identities distinct.

### During training

| Record at update and checkpoint boundaries                                                                                                       | What can go wrong unnoticed                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| Attempt, parent, step, optimizer step, elapsed time, policy version, data cursor, hashes and seed                                                | A restarted segment retrains rows, logs out of order or silently starts a different experiment |
| Unique prompts, branch counts, weight sums, action tokens, pads, source mix, drops and retries                                                   | Apparent speedup comes from lost supervision, repeated easy rows or a shrinking denominator    |
| Pair loss, anchor and regularizer separately, chosen/rejected NLL, signed gap quantiles, reference gaps, target attainment, ties and length bins | Mean loss hides a long tail, sign inversion, one-sided collapse or margin saturation           |
| LR, norm before and after clip, update-to-weight norm, finite checks, scaler, memory and throughput                                              | A frozen layer, clipped-every-step run, overflow or zero LR looks stable                       |
| Rewards by component, valid terminations, action lengths, KL, entropy, advantages, clip rates, policy lag and group yield                        | The policy exploits a checker, repeats itself, collapses to one style or stops exploring       |
| Held-out ranking, generated examples, verified scores, safety, refusal, raw capability and cost vs parent                                        | Optimizing a proxy erodes the capability needed in production                                  |

Aggregate sufficient statistics across ranks. Avoid unweighted means of means or
averages of local quantiles. Report sample counts and missing data per slice.
Log units, orientation, stage, training vs evaluation mode, and whether values
are measured before or after the update. Use stable IDs with access-controlled
traces. Treat missing required telemetry as missing evidence. Never silently
fill it with zeros or infer completion from the last line of a log.

### Resume, publication and rollback

| Failure                                          | Test and repair                                                                                                                                                                                                                                                       |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Partial checkpoint mistaken for a full resume    | Verify model, buffers, adapters, optimizer groups and moments, scheduler, scaler, RNG per rank, sampler epoch and cursor, accumulated gradients if mid-update, baseline, KL controller, critic, reference and pending rollouts. Prefer committed optimizer boundaries |
| Stage transition confused with continuing a run  | Test fresh optimizer/schedule when required at entry vs restored state mid-stage. Preserve the intended parent and reference on retries. Reject incompatible objective, data, tokenizer, world-size or schema changes unless explicitly migrated and verified         |
| Restart replays, loses or reshuffles examples    | Compare uninterrupted N steps with K plus reload plus N−K, including next IDs, masks, LR, optimizer state, RNG, metrics and weights. Pin worker seeding and prefetch behavior. For nondeterministic paths specify tolerances and invariants                           |
| Torn writes, stale volumes or concurrent writers | Use attempt-specific locations, checksums, durable commit and fresh-reader verification before success markers. Simulate a missing shard, wrong digest and interrupted save. Verify downstream stages consume only complete matching outputs                          |
| Wrong artifact promoted                          | Compare the evaluated checkpoint digest to the exported and loaded candidate. Re-run canaries after adapter merge, quantization, tokenizer packaging, generation config or serving-engine changes. Verify disabled or losing stages cannot become a downstream parent |
| No way to reverse a decision                     | Preserve last known-good parent and provenance, rejected attempts and reason codes. Define rollback conditions and verify fallback resolution. Never overwrite original evidence with repaired results                                                                |

## 11. Evaluation and promotion

### 11.1 State the question

| Question                                   | Suitable observation                                                                             | Common mistaken inference                                 |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| Does the model rank fixed candidate pairs? | Held-out fraction with positive declared score gap, ties and denominator                         | This proves better free generation                        |
| Did the training contrast improve?         | Change in raw or reference-relative score and objective components on fixed pairs                | A DPO implicit reward is the same as the raw policy score |
| Does the RM predict preferences?           | Independent rank accuracy, proper scoring rules for probabilistic labels, calibration and slices | This guarantees safe optimization against the RM          |
| Does the generated answer solve the task?  | Verified pass@1 or declared attempt budget, tool outcomes and strict constraints                 | A high judge score compensates for incorrect execution    |
| Which output do target users prefer?       | Blinded randomized paired comparisons with explicit ties and rater population                    | One model judge is ground truth for every audience        |
| Should this checkpoint replace its parent? | Paired gains, protected floors, uncertainty, operating cost and export parity                    | A best training checkpoint or aggregate win is sufficient |

### 11.2 Score and generation integrity

- **Identity.** Bind panel, case and group IDs, content, eligibility rules,
  expected answers, seeds, rubric, model and decoding configuration to each
  result. Check the same parent is not loaded for both sides. Compare a known
  differentiating case. Reject mismatched cached baseline reports even if row
  counts match.
- **Likelihood scorer.** Check full-sequence vs completion-only interfaces,
  actual prefix IDs, response offsets, first/last and stop tokens, no padding,
  nonempty distinct candidates, finite scores, tie rule and branch orientation.
  Recompute by token from a separate forward path. Compare teacher-forced scores
  to the training path only for the same definition.
- **Metric direction.** Report raw `Δu`, summed sequence likelihood, DPO
  implicit gap and shifted margin by name where relevant. A common fixed raw
  metric can compare policies trained with different losses. A fresh DPO parent
  compared against itself has all reference-relative ties. That is a poor
  baseline for raw ranking ability.
- **Generation parity.** Freeze sampling or greedy mode, prompts, native
  templates, thinking and tool budgets, temperature, top-p, penalties, seeds,
  stop strings, context window, max new tokens, number of attempts, retries,
  retrieval and environment. Log effective defaults, truncations, invalid stops
  and timeouts. Compare cached, batched and serial decoding including
  early-finished rows.
- **Parsing.** Score only generated content. Test prompt echo, duplicated
  answers, partial solutions, empty response, alternate correct forms, Unicode,
  units, precision, JSON schema, extraneous text and failure-to-stop. Keep
  strict and relaxed judgments distinct. Inspect raw traces for both false
  passes and false failures.
- **Attempt budget.** Compare like for like. For n exchangeable samples with c
  successes and n≥k, the usual pass@k estimator is `1−C(n−c,k)/C(n,k)` with
  impossible numerator combinations treated as zero. Do not score a selected
  best-of-many run as single-sample pass@1. Report selector cost and failures.
- **Judge controls.** Repeat blinded comparisons with reversed order. Record
  A/B, tie, invalid and abstention separately and map IDs back. Report raw
  results alongside any
  [length-controlled estimate](https://arxiv.org/abs/2404.04475). Length can be
  part of quality. A statistical adjustment does not replace task checks.
- **Diversity and drift.** Slice by language, source, domain, difficulty, length
  difference, context, turn count, generator, mode and risk. Include unseen
  domains, adversarial prompts, benign lookalikes, underspecified questions,
  calibration, sycophancy, over-refusal, repetition and diversity across
  samples. Compare retained general abilities and base language modeling.
  [RLHF generalization and diversity](https://arxiv.org/abs/2310.06452)
  motivates tracking both.

### 11.3 Reconstruct the decision from raw rows

1. Start from the frozen roster so that missing files are visible. Validate one
   expected result per case/attempt, no unknowns or duplicates, same group and
   task metadata, and explicit exclusions. Distinguish response failure from
   lost infrastructure results. Show coverage for each policy. A comparison on
   survivors alone can select easier cases.
2. Verify weighting. For 1 win of 1 in A and 0 of 9 in B, micro accuracy is 10%
   and equal-domain macro is 50%. Empty domains are undefined. Specify handling
   of ties, abstentions and eligibility before scoring. With 6 wins, 2 ties and
   2 losses, strict wins are 60%, half-tie credit 70%, decisive-only wins 75%.
3. Compute per-case candidate minus parent outcomes, then aggregate according to
   the declared estimand. Independently resample **paired groups** such as tasks
   or users when their variants share information. Preserve strata and weights
   as specified. Recompute the entire statistic in each replicate. For
   independent binary pairs inspect discordant counts and consider an exact
   paired test. Few clusters, rare failures and zero observed variance need
   special caution.
4. Separate uncertainty across prompts, judges, sampling randomness and training
   seeds. More prompts cannot certify stability across training seeds. Report
   point estimates, denominators, confidence intervals and practical thresholds.
   Repeated looks, multiple metrics and best-of-many checkpoint selection
   inflate apparent gains. Preselect the primary comparison or account for
   selection and confirm on fresh data.
5. Exercise the promotion code at equality, just above and below floors, with
   missing cells, nonfinite statistics, stale parents, tiny samples, negative
   gains and protected-domain regressions. Verify percentage points vs relative
   changes and lower-is-better metrics. An inconclusive interval is insufficient
   evidence for either improvement or equivalence. Use an explicit
   noninferiority rule where required.
6. Lock the final test, record access and preserve raw outputs. If feedback from
   it affects development, disclose that dependence and use independent
   confirmation for new claims. Verify promotion, fallback, downstream lineage
   and served behavior agree with the decision.

## 12. Testing and repairing the evidence

A test can faithfully encode the same bug as production. Derive expectations
from the intended behavior, ideally at a different abstraction level. Check what
would fail if the implementation were wrong.

### 12.1 Regression matrix

| Layer            | Adversarial fixture and expected evidence                                                                                                                                                                                                                                     |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source to reader | Two source conventions, shuffled IDs, reversed score scale, duplicate, tie, missing value, different histories and a near duplicate across splits. Assert explicit retention or rejection reasons and disjoint group sets                                                     |
| Rendering        | One short answer, unequal lengths, shared prefix, prior assistant, multi-token delimiter, Unicode, real EOS equal to PAD and exact slot boundary. Hand-label predicted IDs and masks before calling production code                                                           |
| Model scoring    | Fix tiny nonuniform logits with one known high token per position. Compute `target_logit − logsumexp(row)` independently. Change masked target labels without changing inputs. Loss must stay fixed. Changing visible prompt input may legitimately change the answer score   |
| Isolation        | Compare the second branch alone and after two different first branches. Check target values and parameter gradients with dropout controlled. Equal lengths alone miss position leakage                                                                                        |
| Objective        | Use Section 4’s unequal-length values, near-margin win, identical and swapped pairs, extreme logits, anchor on/off and distinct references. Compare loss, logit, individual branch derivatives and reduction. Check invalid shapes, modes, counts, NaNs and absent references |
| References       | Train one step. Verify policy change and frozen reference invariance. Shuffle cache rows, change one mask with unchanged count, swap branches, edit parent digest, simulate partial write and compare live vs cached results                                                  |
| Optimization     | Use actual trainable weights and production optimizer. Overfit a small consistent set. Check a deliberately wrong pair has a corrective gradient. A single shared-parameter step need not improve every pair. Inspect state after clipping and skipped steps                  |
| Distributed      | Compare single vs two ranks and uneven accumulation with an empty rank, final partial window and zero global signal. Check IDs, pre-clip gradients, update, optimizer state and logged numerators/counts                                                                      |
| Online           | Use two groups with known rewards, one constant, unequal actions, early stop, invalid response, tool observation and forced token. Check old-policy replay, advantage, clipping, KL and reward index by hand                                                                  |
| Recovery         | Interrupt between durable steps. Verify next batch and state match uninterrupted execution. Inject stale reference, data, method, panel or tokenizer and require an explicit mismatch path                                                                                    |
| Evals and tests  | Make one candidate win, one lose, one tie, one malformed and one missing. Swap sides, reorder and duplicate IDs, flip lower-is-better metric, test floor equality and verify actual report and downstream choice against hand counts                                          |
| Integration      | Use temporary data through the real builder, config parser, dispatcher, worker, save, fresh load, eval and decision where feasible. Pass non-default settings that visibly change results. Test “off” skips work and preserves the correct parent                             |

### 12.2 Test defects to hunt

- A mock returns already aligned scores, bypasses the cache or replaces the
  verifier under test. Keep mocks at external boundaries and retain a small
  real-path case.
- Expected values use the production mask, loss helper, formatter, promotion
  code or a golden file regenerated by the failing code. Hand-author a tiny
  independent counterexample and record the contract behind any snapshot change.
- Assertions check shape, finiteness, a nonempty dictionary or “loss decreased”
  while polarity, denominator and reported metric are wrong. Assert values, IDs,
  direction and changes in the right state. Ensure exceptions fail for the
  intended reason.
- Uniform logits, symmetric pairs, identical policy and reference, batch size
  one, evenly split ranks and all-success panels hide defects. Make at least one
  dimension asymmetric per suspected failure.
- Random tests pass by luck. Pin input order and seed where needed, repeat
  stochastic checks with tolerances tied to precision or uncertainty and keep a
  deterministic small oracle. Avoid bitwise comparisons across unsupported
  backends.
- A skipped, uncollected, shadowed or stale test looks green. Inspect collected
  target names, imported code paths, fixture scope, cache, working directory,
  dependency versions and CI wiring. Confirm the critical test actually ran.
- Mutation check in a disposable copy when useful. Swap winner orientation,
  remove one shift, replace a mean with a sum, stale one cache key or delete a
  failed eval row. The relevant test should fail for the expected reason.
  Confirm a valid neighboring case still passes.

### 12.3 Repair radius

Trace forward from the first corrupted artifact. Preserve original evidence,
version changed schemas or semantics and recompute only affected descendants.

| First fault                                        | What may be reused                                           | What must be reconsidered                                                                                            |
| -------------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Presentation-only chart or label                   | Verified raw scores and decisions independent of it          | Regenerate display and correct interpretations                                                                       |
| Aggregation, grader or promotion                   | Complete unchanged raw generations with identity and context | Regrade, recompute paired decisions, revisit checkpoint selection and any descendants                                |
| Generation, prompt or eligibility                  | Checkpoints unaffected by that feedback                      | Regenerate matched parent and candidate outputs. If selection or training used bad feedback, follow that lineage too |
| Training data, score cache, loss, update or resume | Proven clean parent and unaffected upstream artifacts        | Rebuild bad inputs, invalidate incompatible caches, retrain from last verified clean state before relying on gains   |
| Contaminated held-out panel                        | Training artifacts may remain usable for other claims        | Quarantine compromised comparisons and confirm on untouched groups. Revisit training if exclusion was a requirement  |
| Test harness alone                                 | Production results only with independent corroboration       | Repair the test and re-establish the claim before treating past green runs as evidence                               |

## 13. Worked audit of a DPO cache

Suppose training resumes with the same weights and a shuffled sampler. The first
reported DPO loss changes. Different training examples can explain that result.
To isolate the cache, stop before the first update and score the **same two
pairs** in both orders with deterministic inference.

Use summed log probabilities, β = 0.1 and no chosen-response anchor. Each gap
below is the chosen sum minus the rejected sum. Pair A comes from Section 4.2.

| Pair | Policy gap | Frozen reference gap | Expected logit |
| ---- | ---------: | -------------------: | -------------: |
| A    |         −1 |                 −3.5 |           0.25 |
| B    |          2 |                    3 |          −0.10 |

1. **Establish ground truth.** Run the frozen reference on both branches. Save
   their individual scores, valid target counts and the actual token sequences.
   Compare against the cache builder before involving the sampler.
2. **Change only the order.** Build the cache in order A, B and read in order B,
   A. Join outputs by pair ID. The correct logit for A remains 0.25. If the
   reader assigns cached scores by position, A receives 3 as its reference gap
   and its logit becomes −0.40. B receives −3.5 and its logit becomes 0.55. The
   mean logit stays 0.075 in both orders, so an aggregate check misses the swap.
3. **Locate the first mismatch.** Compare the dataset IDs, branch orientation,
   sampled indices, worker shard offsets, cached keys and final batch order.
   Check that each ID still names the same rendered tokens and selected targets.
   Inspect the restore path as well as the fresh loader.
4. **Repair and test.** Make the association explicit through a stable key or
   verified index mapping. Bind cache identity to reference weights, rendering,
   masks and score convention. Test permutation, missing keys, duplicate keys,
   changed content under a reused ID and a partial final batch. Compare logits
   and gradients with an uncached forward.
5. **Determine impact.** If the wrong scores reached the update, locate the
   first affected step and recover from a clean boundary. If only a diagnostic
   report joined the rows incorrectly, rebuild the report and revisit any
   selection that consumed it.
