# Agent instructions

This repository is an agent skill for active-learning surrogate-based global sensitivity analysis.

## Before doing GSA work

Read `.claude/skills/surrogate-gsa/SKILL.md` (Codex: `.agents/skills/surrogate-gsa/SKILL.md`,
the same files) and follow its workflow. Use `references/case-studies.md` to pick the closest
worked example.

## Environment

- Dependencies are managed with **uv** (`pyproject.toml`, `uv.lock`). Run `uv sync` once, then use
  `uv run …` for every Python command. Add packages with `uv add <pkg>`, never with pip, and
  commit the updated lock file.
- Tests: `uv run python -m unittest discover -s .claude/skills/surrogate-gsa/tests`.
  Run them after any change to `scripts/autogsa/` or an example model.

## Where things go

- New user projects: `projects/<name>/` (copied from `.claude/skills/surrogate-gsa/templates/project/`).
- Run outputs: `runs/<name>/<run id>/` is immutable, one directory per run. `runs/<name>/latest/`
  is a copy of the newest render. Only `latest/` is tracked by git.
- Do not edit `results.json` by hand. To change results, change the configuration and rerun.
- Keep stored paths relative to the repository root, and run the scripts from the root.

## Scientific rules

- Every number in `notes.json`, reports and replies must come from a `results.json`. Never invent
  data, training logs or metrics.
- Do not invent input distributions. If one is not given, ask, or label it as an assumption.
- Do not clip Sobol indices. The interaction share is 1 − ΣS1. Do not claim convergence from a
  budget alone.
- Bootstrap intervals cover only Monte Carlo error on the surrogate, not surrogate error.
- Ask the user before expensive model runs (licensed solvers, cluster jobs, long Monte Carlo references).

## Changing the engine

- Keep `project.json` and `results.json` backward compatible, or bump the schema and update
  `references/project-contract.md`.
- After an engine change, rerun the three examples. Check that their indices still match
  `references/case-studies.md`, and update each `notes.json` (including its `run_id`) and the docs
  if any number changed.
