# What can go wrong in supervised fine-tuning of language models

A field guide for designing, auditing, repairing and evaluating SFT

A trainer can decrease loss, pass tests and produce a loadable checkpoint while
teaching the wrong behavior. The quickest way to find out is to follow **one
demonstration to the exact predictions it rewards**, follow **one optimizer
update across all workers**, then follow **one held-out request from the
exported model to the reported verdict**. Use independent expectations at each
boundary. A consistent mistake shared by training, evaluation and tests is
particularly hard to see.

This report covers demonstration-based learning, primarily autoregressive LLMs,
including full fine-tuning, adapters, quantization, structured chat, multimodal
inputs and distributed execution. It covers adjacent stages where they affect
the SFT claim. No finite list can enumerate arbitrary bugs, tasks or future
runtimes. The invariants and counterexamples below also test implementations the
catalog doesn't anticipate.

## How to use this report

Start with the triage table. Each numbered section gives failure mechanisms,
discriminating checks and repairs. Search for the ID in the first column. Treat
frequency as qualitative engineering judgment. The first checks prioritize
common, consequential, inexpensive-to-detect errors. There is no cross-project
incidence estimate here.

| Symptom or decision                                                          | First checks                                                                                                                  | Then inspect                                                                                                                                                                       |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Loss looks excellent immediately                                             | Decode actual targets beside their predictors. Try a different future suffix. Check the denominator and split overlap.        | [04](#04-rendering-and-tokenization), [05](#05-supervision-and-alignment), [06](#06-length-padding-and-packing), [07](#07-loss-and-reduction), [02](#02-data-integrity-and-splits) |
| Loss flat, NaN, intermittent or different on multiple devices                | Count valid shifted targets per rank. Trace a nonzero-LR update, including gradient, optimizer membership and delta.          | [08](#08-model-and-adapters), [09](#09-optimization-and-numerics), [10](#10-execution-and-distribution)                                                                            |
| Echoes user, invents roles, stops early, never stops, produces empty answers | Compare training and serving prefix IDs, first answer and terminal supervision, padding, raw stop ID and parsed visible text. | [04](#04-rendering-and-tokenization)–[06](#06-length-padding-and-packing), [12](#12-generation-and-evaluation-design)                                                              |
| Dev improves, deployment regresses                                           | Replay the same prompts on parent and exported child. Compare sampling, leakage, exposure and failure slices.                 | [01](#01-goal-and-experiment), [02](#02-data-integrity-and-splits), [03](#03-demonstrations-and-mixture), [11](#11-state-resume-and-export)                                        |
| Score jump or gate flip without obvious behavior change                      | Rescore saved outputs under one protocol, join by ID and reconcile missing rows, fixture and scorer versions.                 | [13](#13-scorers-and-verifiers), [14](#14-aggregation-and-decisions), [15](#15-tests-that-give-false-confidence)                                                                   |
| Failure after resume, compilation, packing or export                         | Reproduce the first divergence against a simple path on the same IDs, inputs, state and random draws.                         | [06](#06-length-padding-and-packing), [10](#10-execution-and-distribution), [11](#11-state-resume-and-export)                                                                      |
| Planning a run or repairing a past one                                       | Write down estimand, exposure budget and gates. Determine which evidence survives the repair.                                 | [01](#01-goal-and-experiment), [16](#16-run-control-and-recovery), [17](#17-worked-audit-of-a-fine-tuning-pipeline)                                                                |

**Calibrate the finding.** A contract violation can be proved with a
counterexample. A design risk needs an experiment. An unexplained metric change
needs paired evidence. Record the triggering configuration, expected and
observed behavior, affected artifacts and a check that would fail again if the
defect returned. Do not classify a legitimate tradeoff as a bug simply because
another training recipe differs.

## 01 Goal and experiment

| ID  | Failure and how it misleads                                                                                                                                                                                                           | Check and repair                                                                                                                                                                                                                             |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | The objective says “improve chat” but the deployment needs a particular tool protocol, latency, language or refusal behavior. Easier responses lower loss.                                                                            | Specify inputs available at request time, acceptable alternatives, output schema, stop rules, context and generation budgets. Freeze representative behavioral cases and retention gates before choosing checkpoints.                        |
| G2  | The method optimizes the wrong signal. Continued language modeling rewards corpus continuation. Training on both sides of a preference pair rewards rejected text too. A high reward label in metadata alone contributes no gradient. | Trace the actual likelihood terms. Use approved demonstrations for imitation. Keep preference or reward objectives explicit, test their signs separately, and measure at the SFT boundary before later stages.                               |
| G3  | The target depends on absent evidence, future tool results, private state, unavailable modalities or a changing database. The model learns guesses and memorized associations.                                                        | Give a reviewer exactly the model input. If the answer is underdetermined, add evidence, retrieval or a tool, teach clarification or abstention, or change the task. Test with counterfactual facts.                                         |
| G4  | Assuming every base already has the capability, context length, language coverage, license or modality interface. Conversely, dismissing a format failure as insufficient scale.                                                      | Evaluate the exact parent with compatible prompts, short skill probes, oracle evidence and simple response formats. Check usage constraints. Decide whether to change parent, data, inference or model only after locating the failing step. |
| G5  | No baseline, a weak baseline, or comparisons that mix different parents, templates, data, compute, decode limits, preference stages and scoring revisions.                                                                            | Save an unchanged parent and a prompt-only baseline. Compare under matched conditions, optionally adding a clearly labeled best configuration per system. Isolate one change or use a designed factorial experiment.                         |
| G6  | Choosing a recipe from one lucky run or copying LR, epoch count, context, assistant masking and batch size from another model.                                                                                                        | Run a small controlled sweep with matched data order and explicit budget units. Confirm on independent seeds and harder slices. Track both early and late checkpoints. Separate throughput, sample efficiency and final utility.             |
| G7  | Treating a lower training loss as improved reasoning, calibration, reliability or safety. Easy boilerplate dominates. Narrow adaptation can degrade prior behavior.                                                                   | Track free generations, hard cases, answerable and unanswerable pairs, false refusals, retention and safety probes beside loss. Consider lower exposure, earlier stopping or appropriate replay after measuring tradeoffs.                   |
| G8  | The model is trained to imitate a perfect history and deployed on its own imperfect outputs. A single early mistake moves subsequent turns outside training support.                                                                  | Compare gold-history and free-running trajectories at each turn. Replay plausible errors and teach reviewed recoveries. Avoid automatically supervising the model's own mistakes or providing future observations.                           |
| G9  | Checkpoint selection optimizes an SFT proxy that hurts a downstream stage, such as repetitive answers that leave too little candidate diversity.                                                                                      | State whether the deliverable is a standalone assistant or a parent for further optimization. Measure independent SFT behavior and, where relevant, candidate diversity and downstream utility under a matched small continuation.           |

Evidence for conditional choices includes
[comparative instruction tuning](https://arxiv.org/abs/2306.04751),
[LIMA's small curated experiment](https://arxiv.org/abs/2305.11206),
[Tülu 3's distinct post-training stages](https://arxiv.org/abs/2411.15124) and
[safety regressions after adaptation](https://arxiv.org/abs/2310.03693). None
supplies a universal data size or training duration.

## 02 Data integrity and splits

For a corpus audit, use the [repeatable workflow](corpus-audit.md) to apply
Sections 02 and 03 to a specific build, collect independent checks and estimate
defects from reviewed demonstrations.

| ID  | Failure and how it misleads                                                                                                                                                                                             | Check and repair                                                                                                                                                                                                                                                                             |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D1  | Unpinned dataset revisions, source terms, teacher model, prompts or filters. Incomplete downloads, stale caches or accidental fixture fallbacks silently change the corpus.                                             | Manifest input revisions, rights, hashes, shard lists, schema, transformation code, seeds and output counts. Verify artifacts on read. Reject unexpected empty, partial, fixture or mixed builds.                                                                                            |
| D2  | Invalid consent or use, sensitive identifiers, credentials, private transcripts or protected test material copied into training, logs or uploads. Redaction happens after tokenization or only on prompts.              | Review provenance and permitted use before processing or transfer. Minimize both sides including tool traces, remove or quarantine affected data and derivatives, recheck rendered samples. Use synthetic fixtures, access controls and bounded retention.                                   |
| D3  | Random row split separates turns of a conversation, chunks of one document, forks, translations, paraphrases, generated siblings, repeated users or equivalent problems.                                                | Define the independent unit for the intended claim. Group by lineage and appropriate entity or time **before** augmentation, chunking and packing. Keep each group together, audit group intersections and document intended interpolation.                                                  |
| D4  | Exact text checks miss reformatted benchmark items, copied solutions, prompt-only matches and templates with numbers swapped. Aggressive fuzzy filters erase legitimate shared syntax.                                  | Compare canonical prompt, answer, joint and source IDs plus near-neighbor candidates, substrings or structural fingerprints across all splits. Review both sides of the cutoff. Remove leaking families, log counts and preserve meaningful distinctions such as signs, case or indentation. |
| D5  | Leakage through few-shot examples, retrieval index, cache, test-derived generator rules, teacher demonstrations, validation-fitted preprocessing or repeated inspection of failed final cases.                          | Trace every input to generation and training. Fit learned transforms on train. Protect final items and hidden tests. Mark mined suites as development data and reserve fresh families. Unknown pretraining overlap limits claims even after SFT decontamination.                             |
| D6  | Mismatched joins, duplicate keys, ordering by filename, silently truncated zip, nulls converted to strings, default roles, swapped instruction and output, corrupted encoding or partial streaming records.             | Enforce cardinality, types, stable keys, supported roles, nonempty required fields and byte decoding. Count accepted, rejected and expanded rows per stage. Round-trip boundary records through the production reader.                                                                       |
| D7  | CSV escaping, HTML stripping, Unicode normalization, whitespace trimming, Markdown conversion, float rounding or newline handling alters meaning.                                                                       | Compare raw, cleaned and rendered examples for code, math, combining characters, multilingual text, literals and JSON. Preserve semantic bytes. Revalidate **after** transformation and deduplication.                                                                                       |
| D8  | Silent outlier removal, unsupported languages, invalid labels and failed teacher calls correlate with difficulty. Filtering raises scores by deleting hard cases.                                                       | Measure attrition by source, class, difficulty, language and length. Inspect rejection samples. Fix ingestion, supply coverage or narrow the stated population. Keep eval membership fixed across candidates.                                                                                |
| D9  | Poisoned, spammy or instruction-bearing source content becomes a trusted demonstration. Repeated boilerplate or a prolific author monopolizes updates.                                                                  | Track source concentration, rare trigger correlations and repeated spans. Preserve trust boundaries between instructions and quoted data. Quarantine suspect clusters, validate labels and compare behavior with benign perturbations.                                                       |
| D10 | Train-only transformations depend on held-out answers through a shared dedup priority, fitted normalizer, vocabulary selection or retrieval ranking. Removal of public prompts leaves their solutions in another field. | Maintain a directed lineage from raw sources to each fitted component. Use held-out information only for declared exclusion checks. Reinspect post-transform inputs and answers, including synthetic and retrieval derivatives.                                                              |

[Lee et al.](https://arxiv.org/abs/2107.06499) document duplication and overlap
in LM corpora. Their measurements motivate checks, not a universal similarity
threshold. A clean exact-hash intersection cannot certify semantic independence.

## 03 Demonstrations and mixture

| ID  | Failure and how it misleads                                                                                                                                                                     | Check and repair                                                                                                                                                                                                                                          |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M1  | Factual errors, invalid derivations with correct final answers, mislabeled refusals, wrong units or citations, code that only passes examples.                                                  | Audit stratified samples with independent references, executable checks where safe, and human adjudication of ambiguity. Test intermediate operations and conclusions separately. Correct or discard failures, then rerun checks on serialized targets.   |
| M2  | The same effective prompt teaches contradictory rules. Legitimate answer diversity is collapsed to one wording.                                                                                 | Group by rendered prefix plus relevant context. Separate true contradictions from valid alternatives. Supply the missing conditioning variable, resolve policy conflicts and grade semantically where permitted.                                          |
| M3  | Synthetic teacher artifacts include disclaimers, evaluation rubrics, hidden answers, fabricated tool returns, truncations or verbose fillers. Repeated self-generation reduces coverage.        | Record teacher, sampling and finish reasons. Verify independently of the generating model, inspect uncommon and failed cases, keep real task coverage and track diversity across generations. Exclude privileged context that deployment lacks.           |
| M4  | Generator seed parity locks operation to difficulty, answer to option position, style to language or refusal to topic. The model learns shortcuts.                                              | Cross-tabulate joint cells after filtering. Swap order, labels, evidence and numbers while holding skill fixed. Decouple random streams, balance relevant intersections and hold out combinations.                                                        |
| M5  | Only clean one-turn successes appear. No repairs, ambiguous requests, negative cases, long histories, hard distractors, missing evidence or tool failures.                                      | Map deployment paths and failures. Add demonstrations of correct recovery, clarification and safe alternatives, including realistic imperfect histories with unwanted actions masked. Test generalization to unseen variants.                             |
| M6  | Tool traces use impossible state transitions, mismatched IDs or schemas, outdated APIs, unconditional calls or final answers before observations.                                               | Replay against a deterministic mock state machine. Check arguments, types, call/result binding, retries, terminal answer and no-call cases. Separate environment observations from model actions.                                                         |
| M7  | Response style conflicts with the channel contract. Hidden reasoning is expected in visible fields, summaries are stripped, constraints and endings appear inconsistently.                      | Inspect exactly what users see. Check the requested level of explanation, format, channel delimiters and terminal actions. Use approved targets for each channel and avoid exposing private material in traces.                                           |
| M8  | Equal rows imply unequal gradient exposure. Repeating a source, oversampling it and weighting its loss multiply its influence. Long completions crowd out rare short answers under token means. | Account separately for records, unique groups, input positions, supervised tokens, scalar weight mass and repeated exposures. Estimate effective shares after all transformations. Choose weighting by the intended unit and ablate with matched budgets. |
| M9  | An intended curriculum is shuffled away, or sorted shards create an unintended curriculum. Source exhaustion, replacement, bucket tails and caps redistribute the mixture.                      | Tabulate actual scheduled and stepped shares by phase, rank and source. Test exhaustion and wrap policies on short shards. Plot first and last windows. Rebalance at the sampler or build stage and verify realized coverage.                             |
| M10 | Memorization from many passes over a narrow set, or too little exposure to learn rare actions. A larger nominal corpus can produce fewer useful updates.                                        | Plot held-out gains against cumulative unique examples and scored tokens by task. Compare seen, unseen-template and shifted cases. Change exposure, coverage or diversity with fixed evaluation before changing capacity.                                 |
| M11 | Rejection sampling accepts fluent wrong answers, only easy successes survive, or repeated attempts turn a verifier weakness into training data.                                                 | Audit accepted and rejected generations against a second standard. Track proposal count, acceptance by difficulty and per-prompt multiplicity. Bound retries and rebalance selected demonstrations.                                                       |
| M12 | One reference duplicated many times overwhelms other correct solutions. Expanding a dialogue into every prefix repeatedly supervises early turns.                                               | Count effective weights by originating prompt, solution and turn. If equal prompt contribution is intended, normalize within prompt or sample alternatives. For prefix expansion, mask earlier targets already counted.                                   |

**Worked accounting check.** If 90 short records contribute 10 supervised tokens
each and 10 long records contribute 810 each, the short records are 90% of rows
and 10% of the 9,000 scored tokens. Under an unweighted token mean their scalar
share is 10%. Actual gradient norms also depend on errors and directions. Count
after shifting and clipping to the scheduled prefix. Record any reweighting
separately.

## 04 Rendering and tokenization

| ID  | Failure and how it misleads                                                                                                                                        | Check and repair                                                                                                                                                                                                                                                        |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T1  | Wrong tokenizer revision, special-token map, normalization, byte fallback, vocabulary size or processor. Equal vocabulary sizes can hide a permutation.            | Pin the full tokenizer/processor bundle with parent and child. Compare exact IDs, control-token semantics, unknown rates and embedding/output bounds. Save sentinel encodings for ordinary, rare and reserved text.                                                     |
| T2  | Chat formatting applied twice, default system inserted only on one path, wrong role order, duplicated BOS/EOS or missing separators.                               | Render once. Compare escaped strings **and IDs** from ingestion, trainer, validation, generation and exported runtime. If the template owns specials, disable their second insertion. Check what the collator adds.                                                     |
| T3  | Training accidentally adds a new assistant prompt after the answer. Inference omits the required header or starts a new message instead of continuing a prefill.   | For each generation turn, compare the actual runtime prefix with training IDs up to the first generated token. Respect templates where the model emits the header itself. Distinguish continuation from a new turn.                                                     |
| T4  | Separately tokenizing prompt and answer changes merges at whitespace or punctuation. Character counts, UTF-8 byte counts and token offsets are interchanged.       | Examine full-string tokenization, offsets and the actual generation prefix. If one token straddles a boundary, choose a stable delimiter or a consistent segment encoding and explicit ownership. Verify the first generated token is reachable from the served prefix. |
| T5  | Matching the first literal “assistant” marker masks the wrong region. A marker tokenizes differently in context or appears inside quoted user data.                | Carry role/span metadata through rendering. Test repeated turns, quoted markers, empty content and escaped control strings. Inspect real template generation spans and reject unexpected empty or overlapping spans.                                                    |
| T6  | Added control strings split, alias unknown tokens, absorb adjacent spaces or can be injected as trusted delimiters in untrusted text.                              | Encode controls and literal content separately under the format's rules. Round-trip adversarial literals, neighboring spaces and special IDs without skipping specials. Test structural parsing in addition to decoded appearance.                                      |
| T7  | Tool definitions, JSON key ordering, whitespace, escaping, reasoning mode, locale or system policy differ between training and service.                            | Freeze the wire format and same schema version. Compare exact prefix IDs on a complete multi-turn tool loop including the continuation after a result. Test missing and multiple calls.                                                                                 |
| T8  | Multimodal placeholders drift from media order. Image expansion exceeds the sequence budget, preprocessing differs, or placeholder features become text targets.   | Check media count, order, transforms, expanded positions, modality masks and target offsets after processing. Test different sizes and missing media. Reject or resize complete units according to model requirements.                                                  |
| T9  | Response strings that begin with a common delimiter inherit a hidden forced prefix in serving. Training scores that prefix and evaluation credits it as generated. | Record which bytes come from the template, decoder constraints, model and postprocessor. Evaluate raw and assembled outputs where the distinction affects the claim.                                                                                                    |

See
[Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
and [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer). In TRL,
dataset shape and completion-only settings matter, and assistant-only masking
depends on generation spans in the effective template. Inspect the installed
version, including patches and preprocessing. A config flag alone proves little.

## 05 Supervision and alignment

For a conventional decoder-only model, logit row `t` predicts token `t+1`.
Define ownership on the target token. A model that shifts internally takes
aligned labels, with ignored positions replaced by its ignore index. A loop that
shifts externally can use `ids[:-1]`, `ids[1:]`, `owned[1:]`. Check custom or
fused loss code before choosing either. There must be exactly one time
alignment.

**A hand-computable fixture.** Assume a header supplied at inference, two
generated answer tokens, and a generated turn end. Allow the padding ID to equal
the turn-end ID. In this example the label ignore index is −100.

```text
position            0    1    2    3    4    5    6
meaning           BOS    Q  HDR    A    B  END  PAD
input ID            1    2    3    4    5    6    6
valid context       1    1    1    1    1    1    0
owned               0    0    0    1    1    1    0
aligned labels   -100 -100 -100    4    5    6 -100
external target     2    3    4    5    6    6
external weight     0    0    1    1    1    0
```

The three scored pairs are (row 2, ID 4), (3, 5), (4, 6). Moving the mask left
or right one position changes the task. With probabilities 1/2, 1/4, 1/8 on
those targets, summed negative log-likelihood is 6 ln 2, mean is 2 ln 2 and
perplexity is 4. A test using uniform logits alone cannot detect the wrong
target class.

| ID  | Failure and how it misleads                                                                                                                                                                     | Check and repair                                                                                                                                                                                                                                               |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| L1  | Missing shift rewards copying the current input. Double shift trains skipping ahead. A correct shift applied across a flattened batch links rows.                                               | Write down the predictor/target pairs by hand, inspect the last call before loss, shift on the time axis once per sequence and handle segment starts explicitly.                                                                                               |
| L2  | Prompt, padding, role headers, user turns, tool observations, prior assistant mistakes or internal metadata become targets. Conversely, useful demonstrations disappear under a last-turn mask. | Declare full-sequence, response-only, all-assistant, selected-turn or weighted supervision. Intersect relevant masks deliberately. Print counts by role and turn after collation. Teach only the decisions intended by that contract.                          |
| L3  | A collator recreates labels from IDs, a trainer drops a needed column, or in-place masking mutates inputs, shared buffers or cached examples.                                                   | Compare dataset output, batched tensors, model kwargs and actual loss arguments. Assert stable IDs across repeat reads. Clone mutable labels where needed and preserve span metadata to its consumer.                                                          |
| L4  | Loss mask used as attention mask hides context. Ignoring a prompt target is mistaken for freezing its representation.                                                                           | Keep attention visibility, valid positions, label selection and parameter trainability distinct. Perturb prompt content to test conditioning. For plain CE, ignored logit rows have zero direct loss gradient, while earlier embeddings may receive gradients. |
| L5  | All occurrences of PAD are masked when PAD equals EOS. A terminal token is absent, doubled or confused with a document separator.                                                               | Select padding by lengths or actual validity. Count real end labels by ID and channel. Check generation stop lists. Preserve each intended terminal action and avoid teaching spurious ends at artificial cuts.                                                |
| L6  | Left padding causes the first real token to be scored from a padding row. An empty answer contributes only EOS or no labels.                                                                    | Require valid prediction context for every supervised token, including after packing. Check zero and end-only counts per source. Define when an empty answer is legitimate, otherwise reject or rebuild.                                                       |
| L7  | Encoder-decoder code copies causal slicing, puts the answer into the source or feeds unshifted targets to the decoder. Ignored labels leak into embeddings.                                     | Inspect source and target separately. Verify decoder start, right shift, pad replacement and decoder mask against the model API. Check the first output predicts the first target and the encoder sees only allowed input.                                     |
| L8  | Prefill, prefix tuning, soft prompts, multimodal expansion or a logits-only subset offsets the label indices.                                                                                   | Trace expanded lengths and the map from returned logit rows to original targets. Use distinguishable boundary tokens and compare full-forward versus optimized paths.                                                                                          |

Compare
[encoder-decoder label handling](https://huggingface.co/docs/transformers/en/model_doc/encoder-decoder)
and [research on prompt weighting](https://arxiv.org/abs/2507.07817). Prompt
loss can be an intentional hyperparameter. Its accidental inclusion or exclusion
changes the experiment.

## 06 Length, padding and packing

| ID  | Failure and how it misleads                                                                                                                                                        | Check and repair                                                                                                                                                                                                                                                    |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1  | A tokenizer default, collator, packer or server silently truncates the prompt, answer, media, tools or terminator. Filtering by characters misses token outliers.                  | Measure lengths at each stage including specials and expansion. Test limit minus one, limit and limit plus one. Reserve answer and decode room. Drop, rebudget or shorten complete units and log affected shares.                                                   |
| P2  | Truncation leaves an orphan answer or tool result, invents EOS on partial work, discards the system rule or biases toward short easy tasks.                                        | Inspect longest surviving examples and rejects. Preserve required dependencies and coherent turns. If training continuations, define context overlap and score each intended target once.                                                                           |
| P3  | Padding contributes loss, alters positions, introduces all-masked attention rows or selects the wrong next logit.                                                                  | Compare each short example alone and padded beside a longer one on both supported sides. Check shapes, positions, valid keys, finite values and last valid query. Handle dummy rows safely.                                                                         |
| P4  | A separator or position reset is assumed to isolate packed examples. Causal attention, recurrence, convolution or caches still carry previous content.                             | Decide whether cross-example context is allowed. For isolation, perturb the previous segment with fixed length. Compare later logits and gradients to independent forwards with matched positions and dropout disabled. Enforce boundaries in every stateful layer. |
| P5  | Blocked attention works but a last logit predicts the next example's first token. A shared boundary token is assigned to the wrong segment.                                        | List the first and last scored pair for every segment. Mask cross-segment transitions and provide a valid start context. Reconcile per-record counts before and after packing.                                                                                      |
| P6  | Boolean mask polarity inverted, float 0/1 treated as additive bias, causal offset wrong for cached non-square attention, or a fast kernel ignores custom masks.                    | Inspect allowed query/key pairs on a tiny example. Change only future tokens and require earlier predictions to agree. Compare eager and production kernels including cached decoding.                                                                              |
| P7  | Incorrect cumulative lengths, bucket offsets, bit order, dtype overflow, leftover carry across shards, dropped remainders, duplicated windows or positions beyond supported range. | Round-trip serialized shards with unique IDs at boundaries. Verify offsets, maximum position, total lengths, per-segment starts, pad count, scored count and conservation across partitions. Exercise exact fits and singleton tails.                               |
| P8  | Assuming a context extension or a long sequence bucket teaches use of distant evidence. Position scaling or sliding-window visibility differs at inference.                        | Compare position config and attention range on load. Move necessary facts between start, middle and end at multiple lengths. Include actual long supervised dependencies and measure retrieval separately from answer formation.                                    |
| P9  | Padded rows are removed for efficiency but restored in the wrong order. A flattening or sequence-parallel split loses the previous token at a partition boundary.                  | Give each sequence unique sentinel targets. Compare reconstructed indices, boundary logits and token losses against a padded single-device forward. Restore ordering and exchange required context across partitions.                                               |

[PyTorch scaled dot product attention](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_dot_product_attention.html)
uses true for allowed entries in its Boolean attention mask. Other APIs use true
to exclude padding. See also
[packing research](https://arxiv.org/abs/2408.09327) and
[Lost in the Middle](https://arxiv.org/abs/2307.03172). Test the intended
semantics, especially if cross-example conditioning is deliberate.

## 07 Loss and reduction

For unweighted token SFT over an optimizer update, let `S_r` be the sum of valid
negative log probabilities over **all** local microbatches on data-parallel rank
r, and `N_r` the corresponding number of shifted, selected targets. The loss is
`sum(S_r) / sum(N_r)`. For fixed nonnegative token weights and a normalized
weighted mean, weight each term and sum the matching weights in the denominator.
For equal-example training, first normalize within each nonempty example, then
average over examples. Reassemble split examples before doing that. A separately
scaled auxiliary loss may need its own denominator.

**Counterexample.** One microbatch has one target with loss 4. Another has nine
targets with mean loss 1. The token mean is 13/10, whereas averaging means gives
2.5. Equal-sized padded tensors do not fix this. Unequal counts occur even with
one sequence per GPU.

**Distributed derivation.** With R equal participating replicas whose reducer
averages gradients, backpropagating `R * S_r / global_N` per rank yields
`sum(grad S_r) / global_N` after reduction. A sum reducer instead needs
`S_r / global_N`. Equivalently, accumulate gradients of sums and normalize once
after reduction, before clipping. Inspect framework scaling, gradient
accumulation division, hooks, uneven participation and process groups first. A
second correction can introduce the very error being repaired. The denominator
here is independent of model parameters.

| ID  | Failure and how it misleads                                                                                                                                                              | Check and repair                                                                                                                                                                                                                                                     |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| N1  | Probabilities passed as logits, wrong sign, vocabulary axis mixed with time, mismatched flatten order, broadcast mask or wrong gather index.                                             | Compare selected terms to an independent high-precision log-sum-exp minus target logit. Increase only the correct logit and require plain NLL to fall. Check non-square tensors, ID dtype and ranges.                                                                |
| N2  | Ignore index reaches gather or one-hot, ignored rows count in the denominator, or an ignored token ID is assumed removed from the output vocabulary.                                     | Select valid rows before indexing. Check unreduced terms and exact count. Ignoring a target row leaves all classes in the softmax on valid rows unless explicitly excluded.                                                                                          |
| N3  | Smoothing, class weights, soft teacher distributions, temperature, KL direction or auxiliary terms silently change the objective.                                                        | Verify probability mass, support, sign, teacher alignment, detach policy, temperature scaling and reduction for each term. Mask soft labels explicitly. Log raw NLL separately and test zero-coefficient equivalence.                                                |
| N4  | Sequence, pack, chunk, microbatch or rank means are averaged, or normalization uses raw positions, nominal batch size or configured accumulation for a partial window.                   | Compare one concatenated reference with unequal partitions **at gradient level**. Preserve the intended estimator across partitions. Reconcile training, logging and validation reductions independently.                                                            |
| N5  | No labels on one rank causes NaN, deadlock or an incorrect global skip. A globally empty update still changes momentum, decay or schedule.                                               | All participants agree on global counts. For a locally empty rank keep required collectives and graph participation with a safe zero contribution. If globally empty, fail or skip explicitly with no unintended update. Clear stale gradients and record the event. |
| N6  | Unstable exponentiation, low-precision sums or counts, or masking nonfinite losses by multiplying by zero.                                                                               | Use stable log-softmax or fused CE verified against it. Accumulate sums in sufficient precision and counts as integers where applicable. Avoid invalid operations on ignored rows. Locate the first nonfinite value.                                                 |
| N7  | Detached loss, recreated tensor, non-differentiable selection, incorrect custom backward or logging reduction in the gradient path.                                                      | Compare autograd gradients with a small dense reference or finite differences on a smooth toy case. Check selected and unselected rows, tied weights and chunk boundaries. A plausible scalar is insufficient.                                                       |
| N8  | Vocabulary-parallel or chunked loss normalizes over the local vocabulary only, omits the target shard or rescales a short last chunk.                                                    | Compare per-token log probabilities and gradients to a full-vocabulary implementation. Include a target on every shard and a non-divisible last chunk.                                                                                                               |
| N9  | A custom regularizer or distillation term compares logits from different prompts, tokenizers or positions. Cached teacher values come from another revision or contain future context.   | Match teacher, tokenizer mapping, prefix, temperature, position and support. For a same-model zero-divergence control require matching distributions. For differing vocabularies use an explicitly justified mapping or sequence-level demonstrations.               |
| N10 | Dynamic example weights accidentally carry gradients, sum to zero, become negative or are normalized locally. A hard-example filter changes the training distribution without telemetry. | Specify whether weights are learned or fixed. Check finite values, support, effective sample mass and gradients with a two-example toy objective. For fixed importance weights detach as intended and test the exact denominator contract.                           |

Check for **cancellation before normalization**. Large terms shared by all
classes can erase small score differences even in FP32. In a nearest-point
readout, adding the squared query norm to each distance before subtracting the
minimum can change probabilities or cause ties. For a loss invariant to a shared
offset, test a version that cancels that term algebraically. Preserve signed
intermediate scores. Compare probabilities, log probabilities and gradients
against a high-precision reference on both a tiny counterexample and a frozen
parent probe. Keep the original threshold and transforms. Separate input
rounding from downstream error by evaluating the very same rounded transformed
inputs in higher precision. Save the actual perturbations or their hashes when
comparing workers. The same seed can produce different rotation matrices if
hosts use different implementations of QR decomposition. Check the original
forward pass separately from the perturbed one. Check every prediction path,
including incremental decoding and checkpoint reloads, and run all baselines
under matching arithmetic.

References include
[CrossEntropyLoss reduction rules](https://docs.pytorch.org/docs/2.12/generated/torch.nn.CrossEntropyLoss.html),
[Hugging Face's accumulation correction](https://huggingface.co/blog/gradient_accumulation)
and
[PyTorch DDP](https://docs.pytorch.org/docs/2.12/generated/torch.nn.parallel.DistributedDataParallel.html).
The derivation assumes the stated reducer. Verify it in the actual training
stack.

## 08 Model and adapters

| ID  | Failure and how it misleads                                                                                                                                                                    | Check and repair                                                                                                                                                                                                                                 |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A1  | Wrong parent, random head, partial load, stale adapter, mismatched positional configuration, silent missing or unexpected keys.                                                                | Verify revision, hashes, architecture, config, dtype, missing-key allowlist and initial logits against a known parent. Check the actual worker load, including resume precedence.                                                                |
| A2  | Vocabulary grows without resizing input and output matrices. New embeddings are frozen, omitted from optimizer or absent after save. Tied weights become untied or double-updated.             | Check highest ID, padded vocabulary and pointer or parameter identity as appropriate. Resize before optimizer setup. Check intended row gradients, tie policy and reload including any saved extra modules.                                      |
| A3  | Incorrect freezing, a stale optimizer after replacing layers, duplicate parameters, no trainable path through a frozen block, or accidental tuning of the entire base.                         | Map intended names to live optimizer parameter identities after wrapping. Compare requires-grad, actual gradients and deltas on active paths. Include parameters outside standard linear layers and buffers that can change in train mode.       |
| A4  | LoRA name pattern matches no layers, wrong projections, fused QKV slices, unsupported expert weights or wrong matrix orientation. Rank, alpha, scaling convention and dropout silently differ. | Enumerate resolved targets, shapes, ranks, scaling and trainable counts. Compare adapter enabled and disabled before and after a controlled update. Check injection order and which named adapter is active.                                     |
| A5  | Declaring a zero-initialized LoRA factor broken after one backward, or trusting trainable counts without checking influence.                                                                   | For a product BA with B initialized to zero, the gradient to A through that product initially vanishes. Check several nonzero-LR updates, the effective product and model outputs. Only expect initial parent parity for a no-op initialization. |
| A6  | Quantized base treated as ordinary trainable weights, preparation freezes newly installed adapters, unsupported low-bit kernels, inconsistent compute and storage dtypes or CPU offload.       | Inspect parameter classes, device placement, gradients, preparation order and precision by module. Verify supported training path on the intended backend. Compare against a small higher-precision baseline and measure memory.                 |
| A7  | Resumed adapter loaded for inference, wrong base revision, missing embedding or head, merged twice, or quantize/merge order changes results.                                                   | Load in a fresh process with explicit base and adapter IDs and training mode when resuming. Compare unmerged, merged and served logits and decisions with a justified tolerance. Retain original artifacts and use supported export paths.       |
| A8  | Activation checkpointing cuts gradients with frozen inputs or recomputes under different state. Caches, mutable buffers and stochastic layers change between forward and recompute.            | Compare gradients with checkpointing off on identical draws. Check reentrant requirements, RNG preservation, explicit cache policy and side effects. Exercise a real adapter parameter.                                                          |
| A9  | Conditional experts or branches rarely train. Router collapse, capacity drops or auxiliary loss dominates. A frozen vision tower or projector mismatches the text interface.                   | Break down routing, dropped tokens, loss components and updates by branch and modality. Include inputs that activate each intended path, and distinguish unused parameters from detached ones.                                                   |

See [LoRA options](https://huggingface.co/docs/peft/en/developer_guides/lora),
[QLoRA](https://arxiv.org/abs/2305.14314),
[PEFT quantization](https://huggingface.co/docs/peft/en/developer_guides/quantization),
[PEFT checkpoints](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)
and
[activation checkpointing](https://docs.pytorch.org/docs/2.12/checkpoint.html).
A small adapter directory may be complete for its format while still requiring a
separately identified parent.

## 09 Optimization and numerics

| ID  | Failure and how it misleads                                                                                                                                                                  | Check and repair                                                                                                                                                                                                                         |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| O1  | LR too high overwrites useful behavior, too low produces negligible changes. Scaling LR by GPU count ignores supervised mass and optimizer choice.                                           | Plot loss, retention, actual LR, gradient and update-to-weight norms by group. Sweep around a stable short run, including a smaller step and unchanged control. Compare equal exposure and confirm beyond warmup.                        |
| O2  | Warmup consumes the run, decay ends early, schedule restarts on resume or a scheduler uses microbatches while the config specifies updates or tokens.                                        | Tabulate the LR **used** at first update, warmup boundary, decay boundary, last update, skipped step and resume. Define the clock and order explicitly. Validate rounding, minimum LR and per-group multipliers.                         |
| O3  | Weight decay hits unintended groups, L2 and decoupled decay both apply, wrong beta/epsilon or optimizer state inherited accidentally from pretraining.                                       | Print resolved optimizer class, parameter groups and hyperparameters. Compare a tiny known gradient update including decay and state. Decide whether this is a fresh stage or an exact continuation.                                     |
| O4  | Gradients reset every microbatch, leak into the next update, accumulate twice or step before the window finishes. A final partial window is silently lost.                                   | Count zeroing, backward, synchronization, optimizer and scheduler calls. Compare full and split windows including a tail. Make flush or drop policy explicit and reset after skipped updates.                                            |
| O5  | Clipping per microbatch, before normalization or on scaled gradients. Per-shard norm misses the global norm. Chronic clipping hides divergence.                                              | Compare preclip reference gradients first. Unscale once if applicable, complete intended reduction and normalization, compute the correct global norm without double-counting replicas, then clip. Track fraction and magnitude clipped. |
| O6  | FP16 overflow, BF16 rounding, tiny updates lost in parameter dtype, low-precision optimizer moments or unsafe softmax and normalization.                                                     | Trace dtypes from input through reductions and optimizer state. Compare a tiny update to FP32 or higher. Use appropriate stable operations, loss scaling where needed and suitable master precision. Check actual parameter deltas.      |
| O7  | Grad scaler updates mid-accumulation, nonfinite step skips inconsistently across ranks, scheduler advances despite a rejected step, or NaNs replaced with zero and counted as success.       | Inject an invalid window into a fixture. Verify shared skip decision, scale transition, gradient cleanup, next valid update and attempted versus applied counters. Preserve a diagnostic reproduction.                                   |
| O8  | Eval leaves dropout disabled during training, validation builds graphs, functional dropout stays on in eval, or evaluation consumes the training RNG.                                        | Check mode before and after evaluation, gradient context, dropout arguments and RNG state. Compare deterministic runs with and without an intervening eval. Restore prior state on exceptions too.                                       |
| O9  | Overfitting mistaken for instability or underfitting mistaken for corrupt data. Training curves compared across different masks and task mixtures.                                           | Memorize a clean tiny set as a wiring probe, then examine fixed held-out slices at matched steps. Compare train/eval in the same mode and under a common likelihood definition. A memorization test says little about generalization.    |
| O10 | Changing accumulation, packing or context changes updates per epoch, decay applications, warmup exposure and gradient noise simultaneously. A throughput change appears to improve learning. | For each comparison publish effective batch by examples, input positions and supervised mass, actual updates, LR trajectory and cumulative exposure. Repeat with matched update semantics before crediting the optimization.             |

[PyTorch AMP examples](https://docs.pytorch.org/docs/2.12/notes/amp_examples.html)
detail accumulation, unscaling and clipping. A tiny first Adam step can look
nearly invariant to uniform gradient rescaling. Compare gradients before the
step as well as the resulting state.

## 10 Execution and distribution

| ID  | Failure and how it misleads                                                                                                                                                | Check and repair                                                                                                                                                                                                                |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| X1  | The launch path ignores a config field, CLI default shadows a file, string “false” is truthy, environment overrides precision, or remote image is stale.                   | Save resolved worker config, command, code and image revisions, versions and device topology. Trace a non-default sentinel through parsing to its consumer. Validate ranges and reject unknown options.                         |
| X2  | Every replica reads the same stream, or the stream is sharded twice. Workers inherit duplicate RNG streams. Sampler order repeats across epochs.                           | Gather a short ID and seed trace per data rank, worker and epoch. Verify expected union, multiplicity, shuffle and tail. Shard iterable datasets explicitly where necessary and advance epoch-aware samplers.                   |
| X3  | Distributed padding duplicates validation items. Dropping the last batch removes rare long cases. Unequal lengths deadlock collectives.                                    | Test dataset sizes smaller than, equal to and non-divisible by the participating group. Define dummy and tail handling. Preserve real IDs and identical collective order where required.                                        |
| X4  | Counts reduced on the wrong group, tensor-parallel replicas treated as independent data, gradients synchronized twice or never, or accumulation suppresses the final sync. | Draw the data, sequence, tensor, pipeline and expert groups. Trace which ranks own and replicate each token and gradient. Compare against one reference update, including zero-local-target and uneven cases.                   |
| X5  | A conditional branch, exception, save or rank-only evaluation calls a collective that peers skip. Unused parameters or incompatible wrappers break backward.               | Check call order and participation across ranks. Exercise the rare branch. Use coordinated failure propagation, bounded timeouts, appropriate unused-parameter policy and wrapper-aware state gathering.                        |
| X6  | Graph replay captures stale inputs, mask pointers, LR, RNG, loss counts or optimizer state. Compilation specializes on a single length, changes numerics or omits a path.  | Change only data and then shapes across several replays. Compare logits, counts, gradients and updates to eager with documented tolerances. Include bucket switches, tails and resume. Qualify the actual production backend.   |
| X7  | OOM from quadratic masks, retained graphs, collecting all logits, oversized prefetch, checkpoint gathering or KV cache. Retries shrink batch and silently change training. | Measure peak memory by phase and length, including first optimizer step and eval. Stream sufficient statistics, detach logs, bound buffers and change microbatching with reduction parity. Record altered exposure or schedule. |
| X8  | Throughput counts pads, asynchronous timing excludes device work, slow tokenization starves accelerators or repeated compilation dominates cost.                           | Measure synchronized steady state and end-to-end time separately. Report unique examples, positions and scored tokens per second, utilization, save/eval overhead, retries and spend. Profile before changing semantics.        |
| X9  | Seed alone treated as reproducibility. Unstable iteration order, asynchronous completion, nondeterministic kernels or altered topology change results.                     | Pin relevant versions and data order. Seed each RNG intentionally. Separate deterministic parity tests from multi-seed quality checks. Record tolerances and rerun where exact replay is unsupported.                           |
| X10 | Background processes read stale mounted data, worker environments resolve different relative paths, or concurrent builders populate the same cache key.                    | Verify worker-visible file digests and row counts, use content-addressed build identities and publish atomically. Exercise a cold worker and an existing cache with a changed tokenizer or filter.                              |

See [PyTorch data loading](https://docs.pytorch.org/docs/2.12/data.html) and
[reproducibility notes](https://docs.pytorch.org/docs/2.12/notes/randomness.html).
For managed tuning with hidden internals, capture validated request files,
service model/version, options, job IDs, observed usage and exported
predictions. Probe behavior with small controlled examples. Report unavailable
internals as unverified.

## 11 State, resume and export

| ID  | Failure and how it misleads                                                                                                                                                   | Check and repair                                                                                                                                                                                                |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C1  | “Best” weights reference live mutable tensors. A stale symlink, lexical step sort, wrong metric direction, NaN or late asynchronous result selects the wrong checkpoint.      | Snapshot immutable weights. Bind metrics to content hashes and step, test tie and invalid cases, reload the named winner and reproduce its score.                                                               |
| C2  | Resume restores weights only. Optimizer moments, group ordering, scheduler, scaler, RNG, moving averages, counters or data cursor reset.                                      | Distinguish warm start from resume. Compare uninterrupted and interrupted training through at least the next updates. Check next record IDs, LR, loss, gradients, optimizer state and parameters.               |
| C3  | Mid-window checkpoint loses accumulated gradients. Prefetch cursor, shuffle buffer, packed leftovers, curriculum or per-rank sampling state skip or repeat examples.          | Save at committed update boundaries or persist in-flight state exactly. Track consumed versus prefetched data. Test resume near shard and epoch changes and immediately after a skip.                           |
| C4  | Resume under different world size, tokenizer, data, template, optimizer grouping or schedule silently reinterprets state.                                                     | Assert compatible manifest and lineage. Use a verified resharding or migration path when available. Label intentional forks separately and recompute schedules and comparisons.                                 |
| C5  | Partial writes, mixed-rank shards, disk exhaustion or concurrent retries corrupt the latest checkpoint. A “successful” artifact exists before upload completes.               | Use attempt-specific paths, complete all shards, verify hashes and publish a completion marker last. Test interruption and fallback to the last complete checkpoint. Preserve evidence and a known-good parent. |
| C6  | Export contains a training wrapper, missing shards, stale tokenizer, wrong precision, missing processor, template or stopping config. A serving cache loads an earlier model. | In a clean process resolve the exact artifact, inspect keys and dtypes, compare prefix IDs, per-token logits and greedy outputs. Verify the actual service revision and cold-cache path.                        |
| C7  | Trusting unreviewed model code or executable serialization, putting data or secrets in artifacts, or exposing checkpoints beyond intended access.                             | Use trusted, versioned sources and supported safe loading formats. Review custom code before execution. Inspect artifact contents and permissions, minimize embedded metadata and protect logs as data.         |

[PyTorch saving and loading](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
distinguishes inference weights from training checkpoints. A successful load
proves neither behavioral parity nor correct continuation.

## 12 Generation and evaluation design

| ID  | Failure and how it misleads                                                                                                                                                                        | Check and repair                                                                                                                                                                                                                                        |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E1  | Teacher forcing supplies earlier gold tokens, hiding error propagation. Pair ranking, token accuracy or training loss is substituted for task success.                                             | Generate from prompt-only inputs. Measure free-running task success, format, stops and quality alongside conditional likelihood. Probe the first divergent token with and without a gold prefix.                                                        |
| E2  | Gold answers, hidden tests, filenames, solution-bearing tool results or previous requests leak into prompts, caches or chat history.                                                               | Inspect actual request bytes and IDs. Change only the held-out gold and assert unchanged generation inputs. Use fresh isolated state, explicit few-shot examples and correctly scoped caches.                                                           |
| E3  | Baseline and candidate differ in system prompt, tokenizer, tools, context, reasoning mode, allowed samples, retries or budget.                                                                     | Pin protocol and log per-item inputs, generation settings, model hash and environment. Match semantics for different model templates. Rerun both when prefix or decoding changes.                                                                       |
| E4  | Batch generation uses the last padded column for a short prompt. Response extraction slices by unpadded length, characters or decoded strings and includes the question or loses the answer.       | Compare single and mixed-length batches. For decoder-only APIs returning full padded sequences, slice by actual returned prompt width. For continuation-only or encoder-decoder APIs check their contract. Align padding side, positions and attention. |
| E5  | Total length confused with new tokens. Missing turn ends, substring stops inside content, special-token stripping, forced EOS, minimum length or repetition controls distort behavior.             | Record raw generated IDs, first matching stop, finish reason, token budget, visible parse and answer validity separately. Test natural stop, cap, multi-token stop, literal text and incomplete channel.                                                |
| E6  | Temperature has no effect in greedy mode. Stale generation defaults, top-p, beam penalties, constrained decoding or a seed reset per sample change the estimand.                                   | Log effective settings and independent draws. Compare greedy and sampled results under named protocols. Report constrained and unconstrained behavior separately when claiming learned format adherence.                                                |
| E7  | Tool evaluation supplies oracle observations, executes the wrong version, ignores invalid intermediate calls or counts a host solver as autonomous model skill.                                    | Score call choice, arguments, environment transition, observation handling and final answer. Freeze tool state and budgets. Compare no-tool, oracle and end-to-end cases where informative.                                                             |
| E8  | Easy synthetic dev panel saturates, prompt distribution misses real tasks, or aggregate success conceals loss of languages, safety or factuality.                                                  | Keep representative, adversarial, shifted and retention slices. Include absent evidence, correction turns, lengthy inputs and rare failures. Measure abstention and error rates conditional on coverage.                                                |
| E9  | Candidate likelihood scored using a single token for a multi-token option, boundary tokenization differs, length bias or position bias dominates.                                                  | Verify entire contextualized option tokens and scoring span. Specify sum or length normalization and end policy. Swap option order and test known toy probabilities.                                                                                    |
| E10 | Evaluating in training mode, stale KV cache, mismatched batch ordering after sorting, or cached predictions keyed only by prompt text.                                                             | Check repeatability, permute batches, restore original IDs and compare cold versus warm runs. Key by all behavior-affecting inputs including model, template, sampler, seed, tools and evaluation revision.                                             |
| E11 | Evaluation measures prefill latency alone, uses different context lengths, or times retries and batch queues inconsistently. Longer completions trade speed for accuracy under an unstated budget. | Capture input and output lengths, time to first token, decode throughput, end-to-end latency distribution, resource usage and completion rate under the intended load. Compare quality at matched operating limits.                                     |

See
[Transformers generation guidance](https://huggingface.co/docs/transformers/en/llm_tutorial).
Compare raw outputs before changing a parser. For example, a turn-end ID inside
an unfinished structured block may yield a raw stop but no valid visible answer.

### Testing a faster decoder

Hold the batch shape fixed and compare next-token distributions at the same
prefixes. Force changing tokens and positions through warmup and several real
replays. Check the first replay advances the cache exactly once. Include a
document reset, rows stopping at different times, a partial batch and a fresh
batch after the first finishes. For seeded sampling compare the returned IDs,
log probabilities and stops with the same random streams. Record how many steps
actually used the optimized path. A short test can finish during warmup.

Separately vary batch size and prompt length. Report numerical drift and changed
choices against a full-prefix reference. Measure peak memory with a long prompt
as well as a long generation. A short prompt with the same cache capacity can
miss temporary memory needed during prefill. Time prompt processing,
compilation, sampling, result transfer and verification when pricing the
comparison. Preserve the original receipts and bind new timings and any cached
outputs to the revised execution settings.

## 13 Scorers and verifiers

| ID  | Failure and how it misleads                                                                                                                                                                   | Check and repair                                                                                                                                                                                                                                                                                                     |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| V1  | Negative-only checks award empty text, a trimmed variant becomes empty, or zero applicable checks pass vacuously.                                                                             | Require a valid response when the task requires one. Test whitespace, hidden-only, one-line trims and empty rule lists. Specify legitimate silence or abstention separately.                                                                                                                                         |
| V2  | Lenient substring or last-number matching accepts the question, intermediate result, negation, wrong sign, wrong units or conflicting answers. Overstrict matching rejects valid equivalents. | Define the answer field and ambiguity policy. Test fractions, decimals, separators, tolerances near zero, multiple answers, nonfinite values and equivalent representations. Keep extraction, arithmetic and formatting verdicts separate.                                                                           |
| V3  | Regex extracts one good JSON fragment despite extra text, duplicate keys, wrong types or missing fields. Valid JSON is counted as correct state.                                              | Test full payload, unique keys, schema, ranges, cross-field invariants and semantic result. Include valid-but-wrong and malformed-but-plausible fixtures. Score protocol compliance separately.                                                                                                                      |
| V4  | Citation existence or word overlap counted as grounding. Abstentions swamp answerable failures. Earlier checks prevent observing later failures.                                              | Swap or remove evidence, verify support, identifiers and final computation separately, log unmeasured components as unknown. Break out correct refusals and false abstentions.                                                                                                                                       |
| V5  | A weak code harness accepts hard-coded outputs, leaked helpers, wrong entry point, missing assertions, exceptions or state from another item. Running generated code on the host poses risk.  | Audit test discovery, inputs, hidden oracle, namespace isolation and result transport. Use known-correct and deliberately wrong implementations. Run untrusted output only in an approved isolated environment with bounded resources and no privileged access. Otherwise inspect statically and disclose the limit. |
| V6  | Infrastructure timeout counted as semantic failure or silently discarded. Selective retries increase sample budget.                                                                           | Separate model timeout under the protocol from service failure. Prespecify retry and invalidation policy. Retain attempt IDs and reconcile every expected case before accepting a score.                                                                                                                             |
| V7  | Human or model judges favor answer order, verbosity, familiar style or their own outputs. Candidate instructions manipulate the grader.                                                       | Blind identity, randomize or swap order, isolate untrusted text, pin judge version and rubric. Calibrate against independent labels and hard negatives. Report ties, invalids, disagreements and sensitivity.                                                                                                        |
| V8  | Judge threshold selected on final labels, annotators see the “right” model, disputed references treated as truth, or differing rubrics merged.                                                | Freeze thresholds on separate calibration cases. Use overlap ratings, adjudication and explicit rubric versions. Regrade a common panel and show uncertainty.                                                                                                                                                        |
| V9  | A scorer fix is applied only to the new model, or a diagnostic parser silently replaces an official benchmark.                                                                                | Version scorer and fixtures. Preserve original results. Rescore all candidates on identical raw evidence if sufficient. Label corrected, official and diagnostic metrics separately. Regenerate if lost information matters.                                                                                         |
| V10 | Gold and candidate code share the same buggy simulator, arithmetic function, parser or random seed. Identical errors score perfectly.                                                         | Work a tiny example independently, add metamorphic cases with predictable changes and cross-check a sample against a separate implementation or expert. Preserve disputed cases for adjudication.                                                                                                                    |

Compare [IFEval](https://arxiv.org/abs/2311.07911),
[EvalPlus](https://arxiv.org/abs/2305.01210) and
[MT-Bench judge analysis](https://arxiv.org/abs/2306.05685). In a grader test,
deliberately feed an output that satisfies the superficial rule while failing
the actual task.

Audit a sample of real passes on **every** model. For example, a two-item
check can accept one suggestion repeated on two lines. Count exact duplicates
within the same response and inspect paraphrases for redundant advice. Check
whether repetition is allowed or required. Across responses, remove variable
headers and compare bodies on requests that actually require different
content. A shared answer can be appropriate when only the header changes.
Keep these diagnostics separate from the frozen score.

Check what the model had to do to produce the content. Formatting supplied
notes, drafting a plausible fictional example and reporting real events from
missing evidence demand different behavior even if the requested layout is
identical. Audit coverage of these operations separately. Keep enough private
evidence for both checkpoints to replay the comparison. A verdict and response
length cannot identify repeated or unsupported content.

## 14 Aggregation and decisions

| ID  | Failure and how it misleads                                                                                                                                                     | Check and repair                                                                                                                                                                                                                                                                        |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1  | Joining by row order pairs the wrong items. Duplicate samples, distributed padding, missing generations, dropped failures or silent exceptions change the denominator.          | Join on suite revision, item ID and sample index. Assert expected multiplicity, disjointness and completeness. Account for every terminal status, including invalid responses. Reject incomparable panels or label the intersection explicitly.                                         |
| R2  | Mean of batch means, rank means, per-token versus per-example accuracy, macro versus micro or instruction versus prompt success reported interchangeably.                       | Store sufficient statistics and counts. Recompute by hand on unequal groups. Report per-slice denominators and both views when appropriate. Freeze weighting before selection.                                                                                                          |
| R3  | Perplexities averaged, capped or computed from smoothed loss. Overlap windows scored twice, first predictions dropped incorrectly, or tokenizers compared as if units matched.  | For plain NLL in nats compute `exp(total_nll / scored_tokens)`. For bits per byte use `total_nll / (ln(2) * scored_bytes)` with exactly corresponding bytes and a stated special-token policy. Match text, context stride and target policy. Flag undefined, empty or overflow results. |
| R4  | Best of several attempts presented as pass@1. Greedy duplicates treated as independent stochastic draws. Invalid samples disappear.                                             | Specify decoding, sample count, success definition and budget. For n exchangeable sampled completions with c correct and 1 ≤ k ≤ n, estimate pass@k per task as `1 - choose(n-c,k)/choose(n,k)`, taking the numerator as zero if n−c < k. Average over tasks. Report greedy separately. |
| R5  | Small changes interpreted as certain, paired prompts treated as independent, correlated variants inflate sample size, or multiple checkpoint searches create lucky winners.     | Show paired gains and losses, absolute counts and effect size. Use paired intervals or resample independent groups, preserving pairs. Repeat training seeds to estimate training variation. Reserve untouched confirmation and account for selection.                                   |
| R6  | A changing mix reverses a trend. Aggregate gains hide severe regressions. Threshold rounded before gate, missing metric defaults to pass or lower-is-better direction inverted. | Reweight to a common population. Test mandatory slices and both sides of each threshold with exact counts, equality, NaN and missing data. Fail closed on incomplete required evidence.                                                                                                 |
| R7  | Point estimates of confidence, refusal or calibration use token probabilities as sequence correctness, compare different operating thresholds or omit unanswered cases.         | Define the event, calibrate independently, evaluate reliability and risk versus coverage. Report utility at matched coverage and include inappropriate refusals.                                                                                                                        |
| R8  | Repeatedly adapting to a public benchmark, cherry-picking seeds, deleting failed attempts or declaring a causal mechanism from one checkpoint.                                  | Preserve trial lineage and all planned metrics. Distinguish observation, plausible mechanism and controlled result. Recheck the chosen intervention on fresh cases under equal budgets.                                                                                                 |
| R9  | A metric is optimized indirectly by repeated collection. Sampling continues until a favorable outcome or until one system has more evaluable responses.                         | Fix the comparison population, budget, stopping rule and invalid-response policy in advance. Preserve attempt-level data, show a sensitivity analysis for missing outcomes and use a fresh confirmation sample.                                                                         |

See
[fixed-context perplexity](https://huggingface.co/docs/transformers/en/perplexity)
and the [Codex evaluation paper](https://arxiv.org/abs/2107.03374). For n=5,
c=2, k=2, the pass@2 estimate is 0.7. For two suites with 1/1 and 0/9 successes,
the macro average is 50% and the pooled rate is 10%. Both are valid answers to
different questions.

## 15 Tests that give false confidence

A useful test can reject a plausible wrong implementation. For each repair,
demonstrate failure on the old path, pass on the new path and preservation of an
adjacent valid case. If reproduction is impossible, document what remains
unverified. Never weaken an expectation solely to turn a test green.

| ID  | Test defect                                                                                                                                                         | Stronger check                                                                                                                                                                                               |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Q1  | Expected output computed by the same template, shift, parser or aggregation helper as production. Snapshots regenerated blindly.                                    | Use hand-authored token IDs, explicit predictor pairs, an independent dense calculation or external gold. Review changes semantically before updating fixtures.                                              |
| Q2  | Only shapes, finite loss, file presence, trainable counts or mocked calls checked.                                                                                  | Assert values, order, ownership, exact denominators, gradient direction, actual parameter changes, reload behavior and final user-visible verdict.                                                           |
| Q3  | Equal-length single-turn examples, no padding, identical logits, one rank or one perfect answer hide likely mistakes.                                               | Use distinct sentinels, unequal lengths, valid EOS equal to PAD, tool turns, empty masks, rare Unicode, boundary fits, repeated text, malformed outputs and a short final batch.                             |
| Q4  | Unit tests bypass production preprocessing, config overrides, distributed wrapper, compiled path, serializer, CLI or evaluator. Mocks agree with a stale interface. | Run a minimal vertical slice through real boundaries. Pair a deterministic local oracle with integration tests on the supported backend. Verify the selected config and which tests actually ran.            |
| Q5  | Test passes because no examples were found, exceptions swallowed, check guarded by an unreachable branch, assertions disabled or device suite skipped.              | Assert case counts and exercised paths. Verify collection, skips and exit status. Intentionally corrupt one fixture and confirm the expected assertion fires.                                                |
| Q6  | Random comparisons flaky, tolerances mask a missing update, a cached artifact bypasses new code or global state leaks across tests.                                 | Use isolated temporary artifacts, controlled RNG and order permutations. Check exact discrete invariants and justified numeric tolerances against reference magnitude. Require a detectable nonzero control. |
| Q7  | Tiny overfit test leaks gold into generation, has no negative control or treats successful memorization as proof of correctness.                                    | Decode from the prompt alone. Use at least two different prompts with distinct answers, inspect teacher-forced scores, compare with unchanged parent and include an unrelated held-out case.                 |
| Q8  | Tests assert current buggy behavior or a permissive verifier. A fix changes production and oracle together.                                                         | Derive the intended contract from task, schema or benchmark. Keep a minimal false positive and false negative. Preserve historical fixtures under their version if required.                                 |
| Q9  | Happy-path resume, logging or release tests never exercise failure handling.                                                                                        | Interrupt near a boundary, remove one shard, change a manifest, inject an empty rank, stale cache entry or invalid verdict. Check recovery, explicit rejection and downstream invalidation.                  |

### High-value differential tests

1. **Role and shift.** Use the fixture in §05, then extend it with two assistant
   turns around a tool result. Hard-code which actions and ends count. Change an
   ignored **label** while keeping its weight zero and inputs fixed. Loss should
   stay fixed. Change the context token instead and it may change.
2. **Causality and isolation.** Disable stochastic effects. Perturb a future
   suffix, a padding value and an unrelated earlier packed segment separately.
   Compare the unaffected rows dictated by the contract. Include a positive
   control that changes an attended token.
3. **Update equivalence.** Save the same initial state. Compare dense and
   optimized loss sums, counts, preclip gradients, postclip norms and one step
   with uneven target counts. Include one empty local partition and an all-empty
   update. Disable batch-dependent effects or model them explicitly.
4. **Continuity.** Run three deterministic updates and compare with one update,
   save, fresh load and two updates. Include an eval between updates. Compare
   data IDs, counters, RNG-dependent behavior, actual LRs, state and next
   prediction. Test inference export independently.
5. **Evaluation conservation.** Shuffle item order, alter batch boundaries and
   insert a duplicate, missing ID, invalid output and timeout one at a time.
   Require stable scores under harmless permutations and explicit accounting or
   rejection under corruption.
6. **Decision integrity.** Feed the gate a known winner, a boundary tie, a
   candidate that improves the average but fails a critical slice and an
   incomplete result. Verify it chooses the intended artifact and cannot pass on
   missing evidence.
7. **Matched evidence.** Run the actual selection command with an absent
   baseline, then swap its checkpoint or change the generation limit. Verify
   that a relative gate cannot fall back to zero, a different scorer or a
   fixture. Warm the comparison cache, truncate a required evaluation split and
   recompute the split's own checksum. Repeat after permuting records. Compare
   with the independently frozen roster, masks and exact denominators before
   accepting a cache hit. Apply the same checks to imported reports.
8. **Prefix round trip.** Compare the complete token sequences handed to
   inference, including any leading document boundary added outside the chat
   template. Check cached and uncached starts, resumption after tool results and
   the first generated position. Rendered strings alone can conceal a one-token
   discrepancy.

### Executable reference for §05

This CPU probe needs PyTorch and no model download. It constructs logits from
known probabilities and checks an aligned-label implementation against
hand-selected rows. To audit a custom loss, replace the line computing
`observed` with the candidate mean loss on the same fixture. For a sum reduction
compare with `expected.sum()` and remove the division by three from the gradient
check. Keep the oracle independent of the candidate collator. Adapt the fixture
separately to test the collator's output against §05.

```python
import math
import torch
from torch.nn import functional as F

labels = torch.tensor([-100, -100, -100, 4, 5, 6, -100])
logits = torch.zeros((7, 7), dtype=torch.float64)
for row, target, probability in [(2, 4, 0.5), (3, 5, 0.25), (4, 6, 0.125)]:
    # Six other classes have logit zero.
    logits[row, target] = math.log(6 * probability / (1 - probability))
logits.requires_grad_()
expected = torch.tensor([1, 2, 3], dtype=logits.dtype) * math.log(2)
observed = F.cross_entropy(logits[:-1], labels[1:])
torch.testing.assert_close(observed, expected.mean())
gradient, = torch.autograd.grad(observed, logits)
reference = torch.zeros_like(logits)
for row, target in [(2, 4), (3, 5), (4, 6)]:
    reference[row] = logits[row].detach().softmax(dim=0)
    reference[row, target] -= 1
torch.testing.assert_close(gradient, reference / 3)
```

For a negative control, ignore the real end at position 5 as if every occurrence
of its ID were padding. The observed mean becomes 1.5 ln 2 and the final scored
gradient disappears. A check of tensor shapes alone would still pass. For
low-precision paths also test a finite mean whose sum exceeds the storage dtype.
Two losses of 40,000 each overflow an FP16 sum even though their mean fits.
Promote before summing.

## 16 Run control and recovery

| ID  | Failure and how it misleads                                                                                                                                   | Check and repair                                                                                                                                                                                                                            |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F1  | Scaling before checking one record and one update. No estimate of runtime, memory, budget or recovery time.                                                   | Start with a local fixture, a short representative path and a bounded pilot where authorized. Include the longest bucket and worst save/eval phase. Estimate remaining work from realized useful throughput.                                |
| F2  | A dashboard shows only a smoothed scalar. Zeros for skipped updates depress the mean. Ranks double-count throughput or report rank-zero loss as global.       | Preserve raw sums, counts, skipped reasons, attempt and update indices, actual LR, norm and clip statistics, parameter deltas, source shares, lengths, tokens, time and checkpoint lineage. Recompute a window independently.               |
| F3  | No stopping condition, uncontrolled retries, stale workers, competing writers or budget overrun. A failure restarts indefinitely from the same corrupt state. | Define progress, cost, quality and numerical stop conditions, a retry bound, unique attempt paths and cleanup. Verify the last durable checkpoint and worker termination. Preserve failure diagnostics without retaining sensitive prompts. |
| F4  | A code change is treated as retroactive. Old data builds, cached metrics, selected checkpoints and downstream models keep the defect.                         | Mark the earliest affected artifact and follow dependencies through promotion. Version the fix, invalidate affected descendants, retain historical results separately and require new evidence for the repaired claim.                      |
| F5  | A successful offline run is promoted without testing serving precision, protocol, latency, retention or rollback.                                             | Compare the release artifact to the selected checkpoint on a fixed panel. Check operational limits, monitoring and rollback to a verified parent. Keep release and training decisions distinct.                                             |

### Rehearse the actual launch decision

- Enumerate every planned worker and the work inside it. One comparison may load
  a candidate, a parent and a reference. Derive cold-cache costs from actual
  generation caps, controls, sampled groups, repeated verifications, startup,
  saves and scoring. Include the accelerator's wait for external graders and the
  graders' own charges. If evaluation alone could exhaust the budget, measure
  that path first on development inputs. Protect the remaining confirmation cost
  before starting an optimizer trial.
- Test a missing rate, a successful receipt for only one of two requested
  probes, an older execution policy and a measured rate too slow to finish.
  Check the standalone launch path too. A default rate can be useful for
  planning but cannot stand in for a required measurement. Bind calibration to
  the reviewed data, code, hardware and actual execution path. Keep trial
  checkpoints outside production resume and selection.
- Merge histories by immutable attempt ID. For example, disjoint costs of
  $1 and $2 count as $3 even across different build or run names. Count a
  mirrored receipt once. Rehearse an upload error before dispatch, a lost
  response after dispatch, a duplicate request and a stale ledger. Preserve
  outstanding exposure until execution and teardown are reconciled. Verify both
  phase and campaign limits before submitting another request.
- Interrupt after several updates beyond a durable checkpoint. Simulate a
  provider restarting the same request while the original worker exits. Verify
  exclusive ownership of the checkpoint and a fresh attempt identity for any
  continuation. Keep the discarded tail and compare the replayed record IDs,
  masks, learning rates, losses and gradients with it. Report paid work and
  progress in the final checkpoint separately.
- Rehearse the cost decision on that interruption. A controller that charges the
  full timeout after a lost response may block an otherwise affordable resume.
  Before launch, identify the provider evidence needed to reconcile a pending
  reservation. Match the request, worker lifetimes, possible overlap, teardown
  and itemized charges. Preserve the original reservation and evidence for any
  adjustment. A partial bill or the last log timestamp alone cannot release a
  reservation. Check the full remaining plan against every cap.
- Test peak memory during parity checks themselves. A captured graph may retain
  an entire private activation pool while the direct backward allocates a second
  one. Compute the direct references first when feasible. Include the cost of
  storing cloned parameters, gradients, moments and updated values. A shape
  estimate can flag risks but cannot establish peak device memory use.

### Which evidence can be reused?

| Earliest defect                                             | Smallest defensible recovery                                                                                                                                                                                                     |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Display, aggregation or confidence interval only            | Recompute from complete item-level evidence or sufficient statistics. Revisit gates and any selection based on the faulty value.                                                                                                 |
| Parser, grader, judge or tests                              | Rescore preserved raw outputs for all candidates with the same version. If the old pipeline discarded needed information, regenerate. If training selected or filtered examples using the bad scorer, trace that dependency too. |
| Eval prompt, tool state, decode policy or model identity    | Regenerate affected comparisons from pinned checkpoints. A parser fix alone cannot reconstruct a different generation.                                                                                                           |
| Export or load only                                         | Re-export from a verified checkpoint, compare parity and repeat affected serving evaluations.                                                                                                                                    |
| Training data, target alignment, update or corrupted resume | Rebuild affected data and caches as needed. Restart from the last demonstrably clean state, or the parent if none exists. Preserve the original run for diagnosis. Evaluate again.                                               |
| Contaminated benchmark or repeated tuning on final cases    | Quarantine compromised evidence. Use fresh independent cases to evaluate the existing artifact if appropriate. A claim of training without exposure requires a clean training lineage.                                           |
| Logging only, no change to optimization                     | Reconstruct from trustworthy manifests or state if possible. Label missing history as unavailable. Check that no scheduling, stopping or selection consumed the faulty signal.                                                   |

## 17 Worked audit of a fine-tuning pipeline

Suppose a chat model learns to answer questions but keeps generating after the
answer. Its training loss falls and the existing evaluation reports perfect
accuracy. Here is how to isolate the fault using the seven-token example in §05.

1. **Reproduce the symptom.** Save an example prompt, the generated IDs before
   decoding, the finish reason and the visible answer. Suppose the model emits
   "Paris London" and reaches the token limit. The expected answer is "Paris".
   If the raw output contained the correct turn end, check the runtime's stop
   settings and parser first.
2. **Audit the evaluator.** A substring check gives this response credit. For a
   task requiring one exact city name, test "Paris", "Paris London", "not Paris"
   and an empty response. Check that normalized exact matching accepts only the
   first. Keep natural termination and answer correctness as separate metrics.
3. **Follow the labels.** Inspect a short and a long example batched together.
   Suppose the short row ends in IDs 6, 6. The first 6 is the required end, the
   second is padding. A collator that ignores every 6 removes both. Compare the
   unpadded target span with the final labels and count real end targets across
   the affected dataset.
4. **Test the update.** Run the §15 probe with and without the end label. If the
   end is missing, the loss gets _lower_ on this fixture because the hardest
   prediction disappeared. Correct the mask using lengths and intended spans.
   Assert that the gradient at the last answer row trains the end token while
   padding contributes nothing. Repeat after splitting the batch.
5. **Separate the conclusions.** The counterexamples prove that the grader
   overcredits extra text and that the collator removes end supervision.
   Establishing how much either defect explains the measured regression requires
   another comparison. Rescore saved raw generations under one corrected grader.
   Compare clean and affected training from the same parent under matched
   conditions, then measure free generation and natural termination again.

This example assumes a task that requires a single city name and a model that
generates its own turn end. Substitute the actual output contract before making
either change.

## Evidence and limits

The linked papers supply empirical examples, the linked library documentation
describes particular implementations, and the arithmetic, differential tests and
recovery rules are engineering deductions under the contracts stated here.
Confirm version-sensitive behavior against the installed code. The worked audit
is illustrative. No ranking here estimates how frequently a defect occurs across
all SFT projects.
