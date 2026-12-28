# Can the review detect the errors that matter?

Use this when screening a corpus, relying on earlier approvals, or investigating
misses. For a small one-off review use the [individual check](#individual-check)
and describe any limits on independent verification. Keep all data private. No
part of this workflow authorizes sending examples to another service.

## Individual check

Before looking at a target, reconstruct what the current turn requires from the
preceding conversation. Cover every supervised turn. Where the viewer allows,
read the request first. Keep a short checklist of observable requirements,
including details that could disprove a plausible answer.

1. **Match requirements to evidence.** Find the exact text, value, operation or
   output satisfying each material requirement. Then check in reverse for claims
   or actions the prompt or evidence never supported. A list of topics covered
   by the answer is insufficient. Check the smallest easy-to-miss constraint,
   such as the last line, a named cost or a requested example.
2. **Try to falsify the answer.** For a rewrite, compare actor, action, time,
   certainty, quantities and scope. Would someone act differently on the new
   wording? For a program, trace one valid input through the requested interface
   to the actual observable output. Try an in-domain boundary that distinguishes
   this solution from a plausible wrong one. Distinguish a request for a
   function from an explicit request for a complete console program. Input and
   output examples alone need not require console I/O. For math, recompute the
   steps independently. When verification is requested, identify which operation
   tests the proposed answer, such as substitution or an inverse operation. A
   correct forward calculation alone may still omit this instruction. For column
   work label each result digit by place. A borrow updates the next digit before
   its subtraction. For example, in 3430 minus 50 the hundreds digit is reduced
   from 4 to 3, then 3 minus 0 gives 3. That reduction did not produce an extra
   digit. The thousands also give 3 minus 0. Both columns are needed to
   get 3380. Use the
   [whole-demonstration rubric](corpus-audit.md#look-for-failures-that-survive-local-checks)
   for the other task-specific checks.
3. **Test the objection.** Point to the explicit instruction, necessary premise
   or evidence the target contradicts. Check for a valid alternative, harmless
   compression or another supported reading. For omissions, name the lost
   obligation or explain how the reader's understanding would materially change.
   An optional contextual detail that becomes implicit can be fine in a short
   paraphrase. An assertion of completion in place of a proposal is
   consequential. Give a concrete witness when two interpretations change the
   answer. If the task requires evidence in the conversation, inventing it is a
   defect. For example, diagnosing a specific line of a missing program asserts
   knowledge the assistant lacks. An explicitly hypothetical diagnosis can be
   valid. When the missing evidence limits only the reviewer's ability to verify
   an external fact, preserve uncertainty.
4. **Record a short, checkable result.** A pass should identify a decisive
   requirement and how the answer met it. A failure should identify the mismatch
   or counterexample. An uncertainty should name the missing fact or ambiguous
   term. For example, “The requested final bullet is followed by a paragraph” is
   actionable. “Covers all topics” is not. Keep sensitive details out of shared
   reports.

## Qualify the procedure before scaling

- Separate development cases from untouched qualification cases by family.
  Include actual earlier _false accepts_, clean near-neighbors, valid
  alternatives a strict reviewer might reject and genuinely underspecified
  cases. Establish reference labels independently of the original votes.
  Recompute disputed examples. Agreement can reflect a shared misreading. Keep
  controls out of training and of probability estimates.
- Freeze the rubric, task mix, allowable misses and clean losses, stopping rule
  and response to a failed check. Use the project's standards. Where none exist,
  report descriptive results and decide what can be trusted from the evidence.
  Record the actual reviewer, model, effort, batch size and view. Test the
  intended workflow on realistic lengths, including examples near the end of a
  batch. A short challenge cannot validate much larger batches.
- Where independent review is available, use separate blind readers. One can
  audit coverage of every requested result, another can prioritize finding a
  counterexample or unsupported claim. Both check the complete task. Hide prior
  votes, flags, source labels and control status. Keep the first decisions.
  Check full input delivery and actual execution settings before scaling.
- Inspect both missed errors and valid examples withheld, by family and reader.
  Check shared mistakes among **agreements**. Independently verify the decisive
  evidence, especially for correlated errors or pivotal decisions. A model
  majority cannot overrule a direct calculation. Preserve disagreements,
  corrections and the original estimates. Revisit the viewer or reference key if
  either is misleading. After a change retest on untouched families.

### Optional private calibration tool

For a reusable challenge, put one JSON object per line in a private key. Use
distinct case IDs, a family code, a reference verdict of `pass`, `fail` or
`uncertain` and a `row` in the [portable format](corpus-audit.md#input) with
only the rendered conversation or prompt and target. Use assistant messages for
reasoning and actions. Inspect nested fields for leaked labels or omitted
channels. For example, the following is a single control. A panel needs clean
and defective cases.

```json
{
  "case": "e7",
  "family": "edits",
  "verdict": "fail",
  "row": {
    "prompt": "Shorten without changing meaning. We might renew on Friday.",
    "completion": "We will renew Friday."
  }
}
```

Keep the key away from readers. Set `cal="$SKILL/scripts/calibrate_review.py"`.
With a private working directory and a fixed integer seed, run

```sh
umask 077
python3 -B -E "$cal" prepare "$key" --seed "$seed" --reader a --out a.jsonl
python3 -B -E "$cal" prepare "$key" --seed "$seed" --reader b --out b.jsonl
```

Give each reader only its own shuffled form. Use the usual review fields and
retain the audit ID and reference. Keep the original forms. After both ballots
are complete run

```sh
python3 -B -E "$cal" score "$key" --seed "$seed" \
  --votes a a-votes.jsonl --votes b b-votes.jsonl > calibration.json
```

The report gives each reader's verdicts by reference class, with denominators.
Each reader's `differences` maps a mismatch back to the blinded reference and
private case ID for evidence review. It also simulates accepting only unanimous
passes. Inspect accepted defects, ambiguous accepts, clean examples withheld and
clean examples unanimously failed. Exit 0 means scoring succeeded. It confers no
approval. Names and hashes bind forms to the key and reader slots. Establish
independence, evidence quality and real worker identity separately. These
deliberately difficult controls cannot estimate corpus prevalence.

## Follow the approvals

1. Keep screening, blind probability draws, targeted diagnostics and calibration
   distinct. Classify accepted occurrences by source, review round, rubric and
   how many **independent** approvals they actually received. Keep generated
   data separate. A second vote requested only on concerns says little about
   single-pass approvals. Reconcile the complete rendered identity and loss mask
   to the approval before counting it.
2. Spend verification effort where a miss can still reach training. Blindly
   recheck prespecified samples of accepted records in each risk group,
   including inherited approvals, passes with no flags and unanimous passes.
   Oversample high-risk groups for diagnosis. Include valid rejected controls.
   Keep adjudication required by the project. If disputed records are already
   excluded, extra votes on them alone cannot improve the retained population.
3. After the independent audit, cross-tabulate passes, failures and uncertainty
   **with denominators** by original screening group and by source. Trace
   individual misses back to the original evidence. For repeated audits compare
   retained, removed and added occurrences by complete rendered content and
   mask. Distinguish known errors reintroduced, previously accepted errors and
   previously unaudited survivors. Use the original sampling weights for
   prevalence. Raw counts across unlike groups do not compare reviewer ability.
4. If mistakes cluster, pause expansion. Reproduce the mechanism, test valid
   neighbors, and inspect the affected population. Repair the earliest shared
   cause. Recheck the affected approvals with a calibrated procedure, replace an
   unreliable source, or hold it. For generated data use the
   [generator checks](prebuild.md#test-the-generator-as-a-family). Recompute
   available tokens after exclusions before committing to an expensive pass.
5. Resume probability review only with a documented intervention, necessary
   predeclared expansion or a distinct final exposure to assess. Preserve all
   original estimates. A new seed on nearly unchanged data cannot demonstrate a
   repair. If the same mechanism persists after the planned intervention, stop
   and revise the source, generator or method. For genuinely isolated
   replacements, account for every new exposure, recheck controls and apply the
   project's release rules. Keep the
   [final candidate review](prebuild.md#review-decide-and-verify).
