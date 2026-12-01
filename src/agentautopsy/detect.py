"""Rule-based detectors: find the step where an agent failed, and the failure type.

The golden rule: a detector looks only at what we would have in production
(task, steps, final_answer, stop_reason). It must NEVER read `labels`,
`expected_answer` or `success`: that would be data leakage (copying the answer key).
"""

from __future__ import annotations

import json
from typing import Callable

from pydantic import BaseModel

from .trace import FailureType, Step, Trace

# Measured on data/traces_v0.jsonl: recovered loops repeat at most 4 times in a row,
# failed loops at least 7. 5 sits in the gap, so we do not blame agents that recover.
MIN_LOOP_RUN = 5

# Measured on data/traces_v0.jsonl: clean runs always make 2 or 3 tool calls before answering.
# One global number (not one per agent) so the rule also works for agents we have never seen.
MIN_SUCCESSFUL_CALLS = 2


class Diagnosis(BaseModel):
    failed: bool
    failure_type: FailureType | None = None
    step: int | None = None  # index of the root-cause step


def _call_key(step: Step) -> tuple[str, str] | None:
    """A comparable 'fingerprint' of a tool call, or None if the step is not a tool call.

    sort_keys=True: {"a": 1, "b": 2} and {"b": 2, "a": 1} are the same call.
    """
    if step.kind != "tool_call":
        return None
    return (step.tool or "", json.dumps(step.args, sort_keys=True, default=str))


def detect_loop(trace: Trace) -> Diagnosis | None:
    """Return a loop Diagnosis if the agent repeats the same call MIN_LOOP_RUN times in a row.

    The root-cause step is the FIRST REPEAT (the 2nd identical call), not the original call:
    the original call was fine, the mistake was doing it again.
    Return None if there is no loop.
    """
    previous_key = None  # fingerprint of the step before
    run_length = 0  # how many identical calls in a row so far
    run_start = 0  # index of the first call of the current run

    for step in trace.steps:
        key = _call_key(step)
        # None never matches: a final answer or invalid output breaks the run
        if key is not None and key == previous_key:
            run_length += 1
        else:
            run_length = 1
            run_start = step.index
        if run_length >= MIN_LOOP_RUN:
            # +1: the original call was fine, the first REPEAT is the mistake
            return Diagnosis(failed=True, failure_type="loop", step=run_start + 1)
        previous_key = key

    return None


def detect_premature_answer(trace: Trace) -> Diagnosis | None:
    """Return a premature_answer Diagnosis if the agent answers before gathering enough information.

    Only SUCCESSFUL tool calls count: a call that returned an error brought no information.
    The root-cause step is the final answer itself: answering was the mistake.
    Return None if there is no final answer (a run that hit max_steps is a different failure),
    or if the last tool call failed: then the agent gave up BECAUSE of that failed call, so the
    real mistake is earlier (wrong tool, bad argument) and belongs to another detector.
    """
    successful_calls = 0
    last_call_failed = False
    for step in trace.steps:
        if step.kind == "final_answer":
            if last_call_failed or successful_calls >= MIN_SUCCESSFUL_CALLS:
                return None
            return Diagnosis(failed=True, failure_type="premature_answer", step=step.index)
        if step.kind == "tool_call":
            last_call_failed = step.error is not None
            if not last_call_failed:
                successful_calls += 1
    return None


# Order matters: the first detector that finds something wins.
# Loop first: a loop is a stronger, more specific signal than "answered too early".
DETECTORS: list[Callable[[Trace], Diagnosis | None]] = [detect_loop, detect_premature_answer]


def diagnose(trace: Trace) -> Diagnosis:
    """Run every detector; if none finds a failure, the trace is considered OK."""
    for detector in DETECTORS:
        found = detector(trace)
        if found is not None:
            return found
    return Diagnosis(failed=False)
