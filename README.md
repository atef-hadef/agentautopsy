# AgentAutopsy

**Find the exact step where an AI agent failed, and why.**

> Status: week 2 of 10. Agents can now run on a real LLM (Groq) or on scripted rules, with failure injection and a labeled dataset generator.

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

## Week 2: a real LLM brain

Every agent has a **brain** that picks the next action. Both brains share one interface,
`brain(agent, task, history) -> Action`, so nothing else changes:

| Brain | File | Use |
|---|---|---|
| `scripted` | `brains.py` -> `agent.policy()` | fast, free, offline; perfect except for injected failures |
| `llm` | `brains.py` + `llm.py` | a real model on Groq (default `qwen/qwen3.8-27b`); makes real mistakes |

What the LLM brain does with problems:
- **Invalid reply** (not JSON, missing field, rejected by the API): recorded as an `invalid_output` step with the raw text. The LLM sees the rejection and can fix itself.
- **Unknown tool / bad arguments**: recorded as a tool error, like any real API.
- **Rate limit (HTTP 429)**: waits (Groq's `retry-after`, else 1, 2, 4... s) and retries, 5 times max.
- **A failure we did not inject**: labeled `needs_review`, because we know it failed but not at which step. These get human labels in weeks 3-4.

First run (20 traces, `qwen3.8-27b`, inject rate 0.3): the LLM solved **12/12** clean tasks and escaped an injected loop by itself.
Finding: the tasks are too easy for a 27B model to fail naturally, so harder tasks are on the roadmap.

## Hard tasks

`--difficulty hard` gives each agent 2 task types built around common agent mistakes.
Each still has ONE checkable answer; the scripted brain solves all of them (tested on 600 runs).

| Agent | Task type | The trap |
|---|---|---|
| support | `latest_order` | no order id given; the newest order (by date) is not the last one listed |
| support | `policy_refund` | must read the refund policy and compute 80% for basic-tier customers |
| research | `compare` | 2 searches, 2 reads and a subtraction ("how many grams heavier") |
| research | `updated_price` | the spec sheet price is outdated; a pricing notice has the current one |
| analyst | `best_region` | no GROUP BY: 5 queries, then the maximum |
| analyst | `stock` | the obvious `sales` table is wrong; stock is in `inventory` |

**First real run (14 hard traces, `qwen3.8-27b`, no injection):** 2 traces were scored as failures,
but both were bugs in *our* evaluation, not LLM mistakes:
1. The LLM wrote `2,022`; we expected `2022`. Fixed: thousands separators are accepted (decimal commas are still a format error).
2. A "full refund" task for a basic-tier customer contradicted the refund policy, and the LLM followed the policy. Fixed: "full refund" tasks only target plus/pro customers.

After the fixes, the LLM solved **14/14** hard tasks. Lesson: **validate the evaluator before blaming the model.**

## Run it

```bash
pip install -e ".[dev]"
python -m pytest -q                                   # offline, no key needed

# scripted brain
python -m agentautopsy.generate --n 600 --seed 0 --out data/traces_v0.jsonl

# LLM brain: put your key in the GROQ_API_KEY environment variable first (never in code)
python -m agentautopsy.generate --brain llm --n 20 --inject-rate 0.3 --out data/traces_llm_v0.jsonl
```

## Roadmap

- [x] Week 1: trace format, 3 agents, failure injection, dataset v0
- [x] Week 2: real LLM brain (Groq) with retries, invalid-output recording, `needs_review` labels
- [x] Hard task types (6), evaluator bugs found by the real LLM and fixed
- [ ] Make a real LLM fail naturally 30-50% of the time; OpenTelemetry import
- [ ] Weeks 3-4: rule-based + XGBoost baseline for step localization
- [ ] Weeks 5-6: LLM-judge localizer, statistical evaluation
- [ ] Week 7: counterfactual replay
- [ ] Weeks 8-10: CLI, HTML report, GitHub Action, public benchmark
