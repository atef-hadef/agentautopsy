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


HARD_KINDS = {"support": {"latest_order", "policy_refund"}, "research": {"compare", "updated_price"},
              "analyst": {"best_region", "stock"}}


@pytest.mark.parametrize("name", sorted(AGENTS))
def test_hard_tasks_are_solvable(name):
    """The scripted brain must solve every hard task: proof that each has ONE checkable answer."""
    seen = set()
    for seed in range(200):
        rng = random.Random(seed)
        agent = AGENTS[name](rng)
        task = agent.sample_task("hard")
        trace = run_episode(agent, task, None, rng)
        seen.add(task.kind)
        assert trace.difficulty == "hard" and trace.task_type == task.kind
        assert trace.success, trace.model_dump_json(indent=2)
    assert seen == HARD_KINDS[name]


def test_hard_task_answers_are_not_trivial():
    """The traps must be real: e.g. the newest order is not always the last one listed."""
    from agentautopsy.agents import AnalystAgent, ResearchAgent, SupportAgent

    newest_not_last = 0
    for seed in range(100):
        a = SupportAgent(random.Random(seed))
        t = a.sample_task("hard")
        if t.kind == "latest_order":
            cid = a._lookup_customer(t.params["email"])["customer_id"]
            orders = a._get_orders(cid)
            newest = max(orders, key=lambda o: o["date"])
            newest_not_last += newest is not orders[-1] and newest["order_id"] != orders[-1]["order_id"]
    assert newest_not_last > 10

    for seed in range(50):
        r = ResearchAgent(random.Random(seed))
        for p, new in r.current_price.items():
            assert new != r.facts[p]["price"]  # the spec sheet price is really outdated
        an = AnalystAgent(random.Random(seed))
        t = an.sample_task("hard")
        if t.kind == "stock":
            sold = an._run_query("sales", "units", "sum", {"product": t.params["product"]})["value"]
            assert str(sold) != t.expected_answer or sold == 0


def test_full_refund_tasks_never_contradict_the_policy():
    """Bug found by the real LLM: a 'full refund' task for a basic customer had 2 valid answers."""
    from agentautopsy.agents import SupportAgent
    from agentautopsy.agents.support import TIER_RATE

    for seed in range(100):
        a = SupportAgent(random.Random(seed))
        for level in ("easy", "hard"):
            t = a.sample_task(level)
            if "full refund" in t.prompt:
                tier = a._lookup_customer(t.params["email"])["tier"]
                assert TIER_RATE[tier] == 1.0


def test_thousands_separator_is_accepted():
    """Bug found by the real LLM: '2,022' was scored wrong when 2022 was expected."""
    from agentautopsy.agents import AnalystAgent, ResearchAgent
    from agentautopsy.agents.base import Task

    an = AnalystAgent(random.Random(0))
    t = Task(prompt="", params={}, expected_answer="2022")
    assert an.is_correct(t, "We have 2,022 units in stock.")
    assert not an.is_correct(Task(prompt="", params={}, expected_answer="26.42"), "It is 26,42.")
    r = ResearchAgent(random.Random(0))
    assert r.is_correct(Task(prompt="", params={}, expected_answer="1299 USD"), "It costs $1,299.")


def test_hard_labels_are_consistent():
    for t in generate(400, inject_rate=1.0, seed=9, difficulty="hard"):
        if t.labels.injected:
            assert 0 <= t.labels.root_cause_step < len(t.steps)
            assert t.labels.recovered == t.success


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
