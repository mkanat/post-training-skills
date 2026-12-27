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

Check what the model actually learns from each demonstration. For example, does
the training code accidentally ignore the end of every answer because padding
and end-of-turn tokens share an ID?

Run `$sft-review` in your project. The agent
[finds and checks local data](skills/sft-review/references/automatic-review.md),
adapts to your loader and
[reviews a reproducible sample](skills/sft-review/references/corpus-audit.md)
including examples that passed the automated checks. No data preparation is
required when the agent can read the inputs.

For a proposed build the agent
[checks the recipe before the full build](skills/sft-review/references/prebuild.md).
It examines raw test suites without executing them, reviews a blind sample of
proposed training examples and checks whether independent runs select the same
records when verification receipts are available.

[Read the SFT failure guide](skills/sft-review/references/sft-failure-report.md)

### [`preference-review`](skills/preference-review/SKILL.md) · Preference training

Check which answers the model learns to prefer and why. Covers DPO, SimPO,
reward models and online preference learning. Can shuffling the dataset silently
pair an answer with the wrong reference score?

Run `$preference-review` in your project. The agent
[finds and checks local data](skills/preference-review/references/automatic-review.md),
reads your loader to adapt unfamiliar formats and asks only for missing
evidence. It checks labels and logs, then
[compares rankings with generated answers](skills/preference-review/references/quality-audit.md)
on the same prompts.

[Read the preference training failure guide](skills/preference-review/references/preference-failure-report.md)

### [`rlvr-review`](skills/rlvr-review/SKILL.md) · Reinforcement learning with verifiable rewards

Check the verifier, generated responses and policy updates for methods such as
GRPO and PPO. Can an incorrect answer earn a reward? Do groups of responses
provide a useful learning signal?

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
