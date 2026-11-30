# AgentAutopsy: instructions for Claude Code

## What this project is
A Python library that finds the step where an AI agent failed, and the failure type.
Week-by-week roadmap is in README.md.

## Commands (Windows, PowerShell)
- Tests: `.\.venv\Scripts\python -m pytest -q`
- Dataset: `.\.venv\Scripts\python -m agentautopsy.generate --n 600 --seed 0`

## Rules
- Detectors must NEVER read `trace.labels` (ground truth). It is only for training and scoring.
- Clean runs (no injector) must always succeed. If a change breaks this, the labels are wrong.
- Everything is reproducible from a seed. Use the `rng` that is passed in, never `random.random()` directly.
- Every new failure type needs: an entry in `FailureType`, an injector in `INJECTORS`, and a test.
- Keep code simple and explained: the owner is learning. Add a short comment on *why*, not *what*.
- Run the tests before saying a task is done.
- Git: never add `Co-Authored-By` or any Claude/AI attribution to commits or PRs. The owner is the only author.

## Owner
Junior data scientist building this for a portfolio. Explain choices in simple English and
point out what an interviewer could ask about.
