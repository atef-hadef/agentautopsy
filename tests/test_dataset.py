import random

import pytest

from agentautopsy.agents import AGENTS
from agentautopsy.generate import generate
from agentautopsy.runner import run_episode
from agentautopsy.trace import Trace


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_clean_runs_always_succeed(name):
    """Without injection, every agent must solve its task. Otherwise our labels lie."""
    for seed in range(100):
        rng = random.Random(seed)
        agent = AGENTS[name](rng)
        trace = run_episode(agent, agent.sample_task(), None, rng)
        assert trace.success, trace.model_dump_json(indent=2)
        assert not trace.labels.injected


def test_same_seed_same_data():
    a = [t.model_dump_json() for t in generate(50, seed=7)]
    b = [t.model_dump_json() for t in generate(50, seed=7)]
    assert a == b


def test_json_round_trip():
    for t in generate(30, seed=1):
        assert Trace.model_validate_json(t.model_dump_json()) == t


def test_labels_are_consistent():
    traces = list(generate(400, inject_rate=1.0, seed=3))
    injected = [t for t in traces if t.labels.injected]
    assert len(injected) > 300
    for t in injected:
        root = t.labels.root_cause_step
        assert root is not None and 0 <= root < len(t.steps)
        step = t.steps[root]
        ft = t.labels.failure_type
        if ft in ("premature_answer", "ignored_observation", "wrong_final_format"):
            assert step.kind == "final_answer" and root == len(t.steps) - 1
        else:
            assert step.kind == "tool_call"
        if ft == "loop":
            earlier = [(s.tool, s.args) for s in t.steps[:root]]
            assert (step.tool, step.args) in earlier
        assert t.labels.recovered == t.success


def test_wrong_final_format_keeps_value_but_fails():
    from agentautopsy.inject import break_format

    assert break_format("14 hours") == "14hours"
    assert break_format("RF-AB12CD34") == "RFAB12CD34"
    assert break_format("26.42") == "26,42"
    assert break_format("844") == "844.0"

    traces = [t for t in generate(600, inject_rate=1.0, seed=11) if t.labels.failure_type == "wrong_final_format"]
    assert len(traces) > 30
    for t in traces:
        assert not t.success  # the format is broken, so the answer is not accepted
        assert t.final_answer is not None
        assert break_format(t.expected_answer).lower() in t.final_answer.lower()


def test_injected_failures_mostly_fail():
    traces = [t for t in generate(400, inject_rate=1.0, seed=5) if t.labels.injected]
    fail_rate = sum(not t.success for t in traces) / len(traces)
    assert fail_rate > 0.6
