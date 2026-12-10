# Agent instructions

These instructions apply to Claude Code, Codex, and Cursor. Edit `AGENTS.md`;
`CLAUDE.md` imports it. Shared skills live in `.agents/skills/`, and `.claude` is
a symlink to `.agents`. Edit the files in `.agents/`, not the symlink. See
[`.agents/README.md`](.agents/README.md) for the layout and how to add a skill.

- Use the `gh` CLI for all GitHub operations: repos, issues, pull requests, releases, and the API.

## Harness design

The goal is a harness that works for any model, with an agent that finds new strategies by itself. FLUX 3 Image Klein is the first target, not the goal. Do not fit the harness to it.

Its defining feature is fast iteration: on a GPU machine the agent gets a first answer on an idea (is it correct, is it faster) in about 10 s, from a warm GPU session that it drives, and the full test still decides what is kept (issue 123). The aim now is a usable product and a demo: a 12-hour campaign of FLUX 3 Image Klein on one L40S on an AWS machine (`docs/aws.md`), from the original code, with the default workload, the warm session, Opus 5.5 at medium effort and one run per case (`HARNESS_QUICK_REPEATS` and `HARNESS_TIMED_PASSES` at 1): the setup of a plain agent's 12-hour run without the harness, so the two compare (issue 157). Each runs as two 6-hour parts, the second continuing from the first. A striking result is not the aim. Issue 139 holds the usability goal.

When the owner changes a high-level goal, update this section, the opening of `README.md`, issue 139 and the "Current goal" callout of the [spec in Notion](https://app.notion.com/p/41d046be18798173b5d5eb69fe15106e) to match.

- Prefer a general capability to a specific procedure. A capability is a tool, access, information, time or budget that the agent uses as it sees fit. A procedure is a step, a checklist or a special case that encodes how we would solve today's model. A more capable agent gets more out of a capability, and is held back by a procedure. This is the bitter lesson.
- Add a feature only when a run shows a need that the agent cannot meet with what it has. Name the run and what it showed in the commit message or the issue.
- Before you add something, look for something to remove or loosen that has the same effect.
- Remove a feature that the runs since it was added have not used or that has not helped.
- The agent runs on the most capable model available, at high effort. `AGENT_MODEL` and `AGENT_EFFORT` in `harness/config.py` hold the default of each agent backend: change them when a more capable model exists. Do not start a campaign on a weaker model unless the owner asks for it. A better model is the cheapest capability there is.

## Writing

This applies to code, comments, docstrings, `README.md`, `AGENTS.md`, and skill files.

- Keep text concise and readable. Add only what a reader needs to use or change the current code.
- Describe the current state only. Never record history: no "previously A, now B", "changed from", "no longer", "renamed to", "new:", or "updated:" notes. Git keeps the history.
- When something changes, rewrite the affected text as if it was always that way. Delete text that no longer applies.
- Commit messages and PR descriptions are the exception: they describe the change.
- `FEATURES.md` is the other exception: it lists the removed features too.

## Runs

The design is in [`docs/how-it-works.md`](docs/how-it-works.md).

- Never commit run outputs (logs, metrics, raw results) to git. They go to S3.
- A real run uses paid GPUs. Confirm the setup before you start one.
- Debug where it is cheapest. First on this machine with the fake target (`--target fake`), which is free. Then on a cheaper GPU: a GPU machine, or `--modal --gpu L40S`, then `H100`, then `H200`.
- Use the target's own GPU (the B200 for FLUX 3 Image Klein) only for results that a campaign relies on: original images, calibration and timings. Stay on it to debug only when a warm cache there makes that much faster than a fresh start on a cheaper GPU.

## Issues and notes

- Open a GitHub issue with `gh issue create` for each bug you find and each future feature or change that you do not do now. Do not keep to-do lists in repo files.
- Give each issue two labels. One for its kind: `bug`, `feature`, or `issue` for an open problem with no agreed change yet. One for its priority: `p1` breaks runs or blocks the next planned work, `p2` makes runs faster or measurements more trustworthy, `p3` is everything else.
- The user keeps notes and specs in Notion. Read or write Notion only when the user asks, or to update the spec after a goal change (see Harness design).
- Create new Notion pages under the [Inference Root Page](https://app.notion.com/p/405046be187980aebc14c708768b115e) in the "Inference" workspace, unless the user names another location.

## Commits and PRs

- Push after each commit, or after each small group of related commits. Do not leave commits only on the local branch.
- A feature lands on `main` as one merge commit (`git merge --no-ff`) whose subject names the feature. The same merge adds or moves the feature's entry in `FEATURES.md`. A removal moves the entry to the removed part, with the reason.
- Make each commit one self-contained change that does one thing. This is usually one part of a feature, not the whole feature. If in doubt, make it smaller.
- About 100 changed lines is a good size. 1000 lines is usually too large. A change spread across many files is larger than its line count.
- Each commit leaves the repo working, with tests passing. Put related tests in the same commit as the code. If you add a function, add its first use in the same commit.
- Put refactors, such as moves and renames, in a separate commit from features and bug fixes. A small cleanup, such as a local rename, can go with the change.
- Put config and experiment files in a separate commit from the code that they use.
- Large commits are acceptable only to delete whole files or for changes from a trusted automatic tool, such as a formatter.
- Do not add `Co-Authored-By` lines to commit messages.
- Do not add a `🤖 Generated with Claude Code` footer, or any other attribution line, to PR bodies.
- Never rewrite an existing PR title or body without saying so first. The author may have edited the description by hand, and `gh pr edit --body-file` replaces it wholesale rather than merging. Propose the wording and let the author apply it, or get explicit agreement first. Telling them afterwards is too late, because the edit is already gone.
