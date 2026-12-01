# PLAN — Weeks 3-4: rule-based baseline

## Goal
A detector reads one trace and says: did it fail, at which step, which failure type.
It sees only `task`, `steps`, `final_answer`, `stop_reason`.
It NEVER reads `labels`, `expected_answer` or `success` (that would be data leakage).

## Step 1 — loop detector  ✅ done (37 tests pass, predict/review + teach-back done, playbook saved)
Result on traces_v0: precision 1.00, recall 0.11 (loops only: 37/37 found), step accuracy 1.00.
- Files: `src/agentautopsy/detect.py` (Diagnosis + detect_loop + diagnose),
  `src/agentautopsy/evaluate.py` (precision, recall, step accuracy), `tests/test_detect.py`
- Data flow: Trace -> diagnose() -> Diagnosis -> evaluate compares with labels -> score
- Tradeoff: rules are simple and explainable but miss subtle failures; this is the bar ML must beat
- Claude wrote `detect_loop` (new workflow: owner directs and reviews, Claude codes)

### Measured on data/traces_v0.jsonl (600 scripted traces)
| traces | longest run of identical calls | stop_reason |
|---|---|---|
| clean + 5 other failure types | 1 (never repeats) | — |
| loop, recovered (38) | 3 or 4 | answered |
| loop, failed (37) | 7 or 8 | max_steps |

Decision: `MIN_LOOP_RUN = 5` (in the middle of the gap 4..7).
Root step = the first repeat (the 2nd identical call), as in `inject.py`.
Assumption: LLM agents may loop differently; re-check when we have more LLM traces.
Known blind spot: alternating loops (A, B, A, B...) are NOT detected, because the rule counts only
identical calls in a row. The injector never makes them, so the 1.00 score hides it. Fix later
(e.g. count repeats of the same call inside a window of recent steps).

## Step 2 — rules for the other 5 failure types (one at a time)

### 2a — premature_answer  🟡 built, review pending (42 tests pass)
Result on traces_v0: precision 1.00, recall 0.28, step acc 1.00, type acc 1.00, premature recall 0.79 (58/73).
- Rule: first final answer after fewer than `MIN_SUCCESSFUL_CALLS = 2` successful tool calls -> premature;
  root step = the final answer. Not premature if the last tool call failed (the agent gave up because of it).
- Measured: clean runs make 2 (research) or 3 (analyst, support) calls; premature runs 0, 1 or 2.
- Decision A (owner): one global threshold, not per agent. Works for unseen agents; costs recall
  (misses the 15 premature runs that stopped after 2 calls).
- Found during evaluation: the first version labelled 24 wrong_tool/hallucinated_argument "give up after
  an error" runs as premature (type acc fell to 0.80). Fixed with the "last call failed" rule.
  Lesson: a rising overall recall can hide wrong types; always read type/step accuracy too.

## Next steps (not started)
- Step 2b+: wrong_tool, hallucinated_argument (both end with "gave up after a failed call"),
  ignored_observation, wrong_final_format
- Step 3: XGBoost baseline on step features
