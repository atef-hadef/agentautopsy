# AgentAutopsy

**Find the exact step where an AI agent failed, and why.**

> Status: week 1 of 10. The trace format, 3 test agents, a failure injector and a labeled dataset generator are working.

Drift monitors tell you *that* your agent got worse. AgentAutopsy tells you *where* it broke:

```
Failed at step 1 of 3: hallucinated_argument
  thought said customer C-1029, but the tool was called with customer_id=C-1020.
  Step 2 (wrong final answer) is a consequence, not the cause.
```

## Week 1: the data foundation

| Piece | File | What it does |
|---|---|---|
| Trace format | `src/agentautopsy/trace.py` | One JSON shape for every agent run. `labels` is ground truth, never read by detectors. |
| Agent base + runner | `agents/base.py`, `runner.py` | Policy decides, tools execute, everything is recorded. Errors can make the agent give up or retry. |
| 3 test agents | `agents/support.py`, `research.py`, `analyst.py` | Refunds (multi-step lookups), document QA (small RAG), table analytics (aggregations). |
| Failure injectors | `inject.py` | 5 failure types, injected **during** the run so later steps are real consequences. |
| Generator | `generate.py` | Writes a reproducible JSONL dataset and a summary table. |

### Failure taxonomy v0

| Type | What happens | Root-cause step |
|---|---|---|
| `hallucinated_argument` | a tool argument is invented (other customer, wrong amount, missing id) | the bad tool call |
| `wrong_tool` | a tool that does not fit is called | the bad tool call |
| `loop` | the agent repeats a call instead of moving on | the first repeat |
| `premature_answer` | the agent answers before gathering facts | the early answer |
| `ignored_observation` | the answer contradicts what the tools returned | the final answer |

Some injected traces still succeed (the agent retries or escapes the loop). They are labeled `recovered`. A good detector should not blame them as failures.

## Run it

```bash
pip install -e ".[dev]"          # or: set PYTHONPATH=src
python -m agentautopsy.generate --n 600 --seed 0 --out data/traces_v0.jsonl
python -m pytest -q
```

## Roadmap

- [x] Week 1: trace format, 3 agents, failure injection, dataset v0
- [ ] Week 2: real LLM policy (same interface) + OpenTelemetry import
- [ ] Weeks 3-4: rule-based + XGBoost baseline for step localization
- [ ] Weeks 5-6: LLM-judge localizer, statistical evaluation
- [ ] Week 7: counterfactual replay
- [ ] Weeks 8-10: CLI, HTML report, GitHub Action, public benchmark
