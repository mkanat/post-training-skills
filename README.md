# Post-Training Skills for LLM Developers

[![skills.sh](https://skills.sh/b/mkanat/post-training-skills)](https://skills.sh/mkanat/post-training-skills)

**Find and fix bugs that falling loss or rising reward can hide.**

These three skills help your coding agent review and repair large language model
post-training pipelines. Each covers the training code, data, evaluations and
tests for one stage.

```sh
npx skills add mkanat/post-training-skills
```

## Choose a skill

### [`sft-review`](skills/sft-review/SKILL.md) · Supervised fine-tuning

Run `$sft-review` to check for common mistakes. The agent traces one
demonstration to its labels, an optimizer update to the weights and a held-out
request to the reported verdict. For example, does masking padding also erase
the end of every answer because both share a token ID?

For a specific symptom the agent starts with the smallest relevant check. For a
[replacement model](skills/sft-review/references/comparisons.md), it separates
evidence about data quality from evidence about model behavior.

Ask for a [full corpus audit](skills/sft-review/references/automatic-review.md)
when you need systematic discovery, reproducible sampling and independent target
verification. For a proposed corpus, the
[pre-build review](skills/sft-review/references/prebuild.md) covers raw sources,
candidate selection and verification before a full build.

[Read the SFT failure guide](skills/sft-review/references/sft-failure-report.md)

### [`preference-review`](skills/preference-review/SKILL.md) · Preference training

Start with the parent’s actual failures. Would the proposed preferences address
them, and could the evaluation reward a model that still fails? Run
`$preference-review` for a focused check of the strategy, implementation and
evidence. Ask for a
[full audit](skills/preference-review/references/automatic-review.md) to examine
[pairs, updates and outcomes](skills/preference-review/references/quality-audit.md)
systematically.

[Read the preference training failure guide](skills/preference-review/references/preference-failure-report.md)

### [`rlvr-review`](skills/rlvr-review/SKILL.md) · Reinforcement learning with verifiable rewards

Run `$rlvr-review` to check whether the model can learn from the rewards it
receives. Could reward rise while users get worse answers? Does the pilot
provide useful feedback on the tasks that matter? The agent checks the verifier,
sampled answers, policy update and evidence of improvement. Ask for a
[full audit](skills/rlvr-review/references/rlvr-failure-report.md#full-audit) to
trace the pipeline in depth.

[Read the RLVR failure guide](skills/rlvr-review/references/rlvr-failure-report.md)

## How to use them

Open your training project in your coding agent. Ask for a review to get
findings without edits, or ask for a repair to get fixes and regression tests.

For example, in Codex you can ask for a review of one stage.

```text
Use $sft-review to audit our training pipeline, including the evals.
Show how to reproduce each confirmed bug. Don't edit files.
```

You can also ask the agent to trace a problem across stages.

```text
Use $preference-review and $rlvr-review to check whether RLVR started
from the right DPO checkpoint. Fix any confirmed bugs, add regression
tests and tell me which results I can still trust.
```

## Install

Choose one installation method. Each skill works on its own. The Claude Code and
Codex plugins include all three.

### Any agent supported by skills.sh

Choose skills and agents interactively.

```sh
npx skills add mkanat/post-training-skills
```

To install a single skill, use its name.

```sh
npx skills add mkanat/post-training-skills --skill sft-review
```

### Claude Code plugin

```sh
claude plugin marketplace add mkanat/post-training-skills
claude plugin install post-training@mkanat-post-training
```

Use `/post-training:sft-review`, `/post-training:preference-review` or
`/post-training:rlvr-review` followed by your request.

### Codex plugin

```sh
codex plugin marketplace add mkanat/post-training-skills
codex plugin add post-training@mkanat-post-training
```

Use `$sft-review`, `$preference-review` or `$rlvr-review` in your request.

### Manual installation

Copy each skill directory you want from [`skills/`](skills/) into your agent's
skills directory. Include the entire folder so the agent can use the guides and
scripts. For example, copy `skills/sft-review` to `~/.agents/skills/sft-review`
for personal use or to `.agents/skills/sft-review` inside one project.

## License

This repository is dedicated to the public domain under
[CC0 1.0 Universal](LICENSE).
