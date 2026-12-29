# When a cleaner corpus produces a weaker model

Separate three decisions. Is the implementation doing what was intended? Did the
replacement change what the model was taught? Did that change help on the tasks
that matter? Each takes different evidence.

## Before recommending a replacement experiment

1. Identify the behaviors users care about and the existing evidence for each.
   Name what the selection metric omits. An exact-format test can be useful for
   a parser integration even if it says little about conversation.
2. Compare the schedules reaching the optimizer. For each material change,
   inspect examples retained, removed and added. Count scored exposure and
   distinct underlying tasks where available. Check difficulty, natural
   phrasing, answer lengths, multi-turn context and terminal supervision when
   relevant. Count template families separately from unique strings. A repeated
   format may be useful if that format is the goal.
3. State the expected benefit, a plausible regression and an observation that
   would distinguish them. Use existing held-out examples or a small diagnostic
   if needed. Protect test data from recipe tuning. If the evidence supports
   trying an experiment, say what remains unknown. Reserve a claim of
   improvement for measured model behavior.

## When results disagree

- **Check comparability first.** Match parent, candidate and incumbent
  identities, test versions, prompts, token limits, stopping and grader. Rescore
  existing outputs when possible. Tally wins and losses on the same items.
  Inspect representative changes in both directions.
- **Separate the failure modes.** For example, if instruction following falls,
  count capped answers and normal stops, then inspect content errors and
  formatting separately. Test whether a correct paraphrase is rejected or a
  generic wrong answer passes. Keep the original score visible.
- **Separate a change in the mix from a change within a group.** A filter that
  removes difficult multi-turn requests can improve sampled correctness while
  reducing follow-up practice. Compare exposure before and after. This is a
  hypothesis until the relevant data and outputs support it.
- **Check competing explanations.** Changes to optimization, precision, training
  duration or the evaluation itself may also matter. A single comparison can
  guide selection without establishing a cause. If a causal answer would change
  the decision, describe a matched control varying one factor. Do not start new
  training just to finish a review.

## Example decision

A candidate has fewer flagged demonstrations and a higher development score.
That score averages math and tool use. On matched held-out chat requests the
candidate more often ignores the second instruction. The training schedule also
contains fewer follow-up turns. Report the chat regression, the exposure change
and the missing chat coverage in the score separately. The comparison does not
establish that the filter caused the regression. If chat is a primary goal, the
cleaner sample alone gives no reason to replace the incumbent.
