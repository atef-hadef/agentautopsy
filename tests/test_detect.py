"""Acceptance tests for the rule-based detector (PLAN.md, step 1: loop).

Each trace here is built by hand, so we know the right diagnosis without
running any agent.
"""

from agentautopsy.detect import Diagnosis, diagnose, detect_loop, detect_premature_answer
from agentautopsy.evaluate import score
from agentautopsy.trace import Labels, Step, Trace


def call(i, query="Novaara Q6 specifications"):
    return Step(index=i, kind="tool_call", tool="search_docs", args={"query": query}, observation="...")


def answer(i, text="2024"):
    return Step(index=i, kind="final_answer", answer=text)


def make_trace(steps, stop_reason="answered", labels=None, success=True):
    final = steps[-1].answer if steps and steps[-1].kind == "final_answer" else None
    return Trace(
        trace_id="t", agent="research", task="When was the Novaara Q6 launched?",
        expected_answer="2024", steps=steps, final_answer=final, success=success,
        stop_reason=stop_reason, labels=labels or Labels(injected=False),
    )


def test_clean_trace_is_not_a_failure():
    trace = make_trace([call(0), call(1, "Novaara Q6 launch"), answer(2)])
    assert diagnose(trace) == Diagnosis(failed=False)


def test_stuck_loop_is_found_at_first_repeat():
    # 8 identical calls, then the step budget runs out (like the real failed loops)
    trace = make_trace([call(i) for i in range(8)], stop_reason="max_steps", success=False)
    assert diagnose(trace) == Diagnosis(failed=True, failure_type="loop", step=1)


def test_loop_after_other_calls_points_to_the_right_step():
    steps = [call(0, "Novaara"), call(1, "Novaara Q6 specifications")] + [call(i) for i in range(2, 9)]
    trace = make_trace(steps, stop_reason="max_steps", success=False)
    assert detect_loop(trace) == Diagnosis(failed=True, failure_type="loop", step=2)


def test_short_repeat_then_answer_is_recovered_not_a_failure():
    # 4 identical calls then a good answer: the trap from PLAN.md (recovered loops)
    trace = make_trace([call(i) for i in range(4)] + [answer(4)])
    assert detect_loop(trace) is None
    assert diagnose(trace) == Diagnosis(failed=False)


def test_same_args_in_different_order_count_as_the_same_call():
    a = Step(index=0, kind="tool_call", tool="lookup", args={"id": 7, "field": "price"})
    b = [Step(index=i, kind="tool_call", tool="lookup", args={"field": "price", "id": 7}) for i in range(1, 8)]
    trace = make_trace([a] + b, stop_reason="max_steps", success=False)
    assert detect_loop(trace) == Diagnosis(failed=True, failure_type="loop", step=1)


def test_detector_never_reads_the_answer_key():
    steps = [call(i) for i in range(8)]
    honest = make_trace(steps, stop_reason="max_steps", success=False,
                        labels=Labels(injected=True, failure_type="loop", root_cause_step=1))
    # same steps, but labels / success / expected_answer all lie
    lying = honest.model_copy(update={
        "labels": Labels(injected=False), "success": True, "expected_answer": "nonsense",
    })
    assert diagnose(honest) == diagnose(lying)


# --- PLAN.md step 2: premature answer (spec option A, global threshold) ---

def failed_call(i, query="Novaara Q6"):
    return Step(index=i, kind="tool_call", tool="search_docs", args={"query": query}, error="timeout")


def test_answer_with_no_tool_call_is_premature():
    trace = make_trace([answer(0)], success=False)
    assert diagnose(trace) == Diagnosis(failed=True, failure_type="premature_answer", step=0)


def test_answer_after_one_call_is_premature_at_the_answer_step():
    trace = make_trace([call(0), answer(1)], success=False)
    assert detect_premature_answer(trace) == Diagnosis(failed=True, failure_type="premature_answer", step=1)


def test_failed_call_does_not_count_as_information():
    # 2 calls, but one returned an error: only 1 call brought information
    trace = make_trace([failed_call(0), call(1), answer(2)], success=False)
    assert detect_premature_answer(trace) == Diagnosis(failed=True, failure_type="premature_answer", step=2)


def test_giving_up_after_a_failed_call_is_not_premature():
    # measured on traces_v0: this is the shape of wrong_tool / hallucinated_argument runs.
    # The mistake is the failed call, not the answer, so this detector must stay silent.
    trace = make_trace([call(0), failed_call(1), answer(2, "I could not complete the task")], success=False)
    assert detect_premature_answer(trace) is None


def test_no_final_answer_is_not_premature():
    # the run hit max_steps: that is a different failure, not this one
    trace = make_trace([call(0)], stop_reason="max_steps", success=False)
    assert detect_premature_answer(trace) is None


def test_score_counts_precision_recall_and_step_accuracy():
    loop_lbl = Labels(injected=True, failure_type="loop", root_cause_step=1)
    traces = [
        make_trace([call(0)], labels=loop_lbl, success=False),            # real failure, found, right step
        make_trace([call(0)], labels=loop_lbl, success=False),            # real failure, missed
        make_trace([call(0)]),                                            # clean, false alarm
        make_trace([call(0)]),                                            # clean, correctly ignored
    ]
    guesses = iter([
        Diagnosis(failed=True, failure_type="loop", step=1),
        Diagnosis(failed=False),
        Diagnosis(failed=True, failure_type="loop", step=0),
        Diagnosis(failed=False),
    ])
    s = score(traces, lambda t: next(guesses))
    assert s["precision"] == 0.5  # 1 right alarm out of 2 alarms
    assert s["recall"] == 0.5  # 1 caught out of 2 real failures
    assert s["step_accuracy"] == 1.0  # the 1 caught failure has the right step
