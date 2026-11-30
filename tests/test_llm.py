"""Tests for the LLM brain. No internet and no real key: Groq is replaced by fakes."""

import json
import random

import pytest

from agentautopsy.agents import SupportAgent
from agentautopsy.brains import LLMBrain, build_messages, parse_action
from agentautopsy.llm import GroqClient, InvalidOutputError, LLMError, RateLimitError
from agentautopsy.runner import run_episode

FAKE_KEY = "gsk_TEST_SECRET_never_show_me"


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)


def ok(content: str):
    return 200, {}, json.dumps({"choices": [{"message": {"content": content}}]})


class FakeTransport:
    """Plays a list of prepared HTTP responses, and remembers what was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def __call__(self, url, headers, body):
        self.sent.append((url, headers, body))
        return self.responses.pop(0)


def make_client(responses, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return GroqClient(transport=FakeTransport(responses), sleep=sleeps.append)


# ---- parsing -----------------------------------------------------------------
def test_parse_valid_tool_call():
    a = parse_action('{"thought": "t", "action": "tool_call", "tool": "lookup_customer", "args": {"email": "x"}}')
    assert (a.kind, a.tool, a.args) == ("tool_call", "lookup_customer", {"email": "x"})


@pytest.mark.parametrize("raw", [
    "not json at all",
    "[1, 2]",
    '{"action": "tool_call"}',
    '{"action": "final_answer", "answer": ""}',
    '{"action": "dance"}',
    '{"action": "tool_call", "tool": "x", "args": "oops"}',
])
def test_parse_invalid_never_crashes(raw):
    a = parse_action(raw)
    assert a.kind == "invalid_output" and a.raw_output == raw and a.error


# ---- client: retries, errors, key safety ----------------------------------------
def test_retries_on_rate_limit_then_succeeds():
    sleeps = []
    client = make_client([(429, {"retry-after": "3"}, "{}"), (429, {}, "{}"), ok('{"a": 1}')], sleeps)
    assert client.chat([]) == '{"a": 1}'
    assert sleeps == [3.0, 2.0]  # Groq's retry-after first, then backoff 2**1


def test_gives_up_after_max_retries():
    sleeps = []
    client = make_client([(429, {}, "{}")] * 6, sleeps)
    with pytest.raises(RateLimitError):
        client.chat([])
    assert len(sleeps) == 5


def test_rejected_json_becomes_invalid_output_error():
    body = json.dumps({"error": {"code": "json_validate_failed", "failed_generation": "{broken"}})
    client = make_client([(400, {}, body)])
    with pytest.raises(InvalidOutputError) as e:
        client.chat([])
    assert e.value.raw_output == "{broken"


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqClient()


def test_key_never_leaks():
    echo = json.dumps({"error": {"message": f"bad key {FAKE_KEY}"}})  # even if the server echoed it
    client = make_client([(401, {}, echo)])
    assert FAKE_KEY not in repr(client)
    with pytest.raises(LLMError) as e:
        client.chat([])
    assert FAKE_KEY not in str(e.value)


# ---- full episodes with a fake LLM ---------------------------------------------
def support_setup(seed=0):
    agent = SupportAgent(random.Random(seed))
    task = agent.sample_task()
    email, oid = task.params["email"], task.params["order_id"]
    cust = next(c for c in agent.customers.values() if c["email"] == email)
    amount = agent.orders[oid]["amount"]
    return agent, task, cust, oid, amount


def j(**kw):
    return ok(json.dumps(kw))


def test_llm_episode_success_and_key_not_in_trace():
    from agentautopsy.agents.support import confirmation_code

    agent, task, cust, oid, amount = support_setup()
    replies = [  # what a perfect LLM would answer, turn by turn
        j(thought="find", action="tool_call", tool="lookup_customer", args={"email": task.params["email"]}),
        j(thought="orders", action="tool_call", tool="get_orders", args={"customer_id": cust["customer_id"]}),
        j(thought="refund", action="tool_call", tool="refund_order", args={"order_id": oid, "amount": amount}),
        j(thought="done", action="final_answer", answer=f"Done. Code: {confirmation_code(oid, amount)}"),
    ]
    client = make_client(replies)
    trace = run_episode(agent, task, brain=LLMBrain(client))
    assert trace.success and trace.brain == "llm" and trace.model == client.model
    assert not trace.labels.needs_review
    assert FAKE_KEY not in trace.model_dump_json()
    # the LLM saw the tool result of step 0 when deciding step 1
    second_call = json.loads(client._transport.sent[1][2])
    assert "Tool result" in second_call["messages"][-1]["content"]


def test_llm_mistakes_are_recorded_not_crashes():
    agent, task, cust, oid, amount = support_setup(1)
    replies = [
        ok("I think I should look up the customer"),  # not JSON
        j(thought="x", action="tool_call", tool="delete_database", args={}),  # tool does not exist
        j(thought="guess", action="final_answer", answer="Refund done, code RF-00000000"),  # invented
    ]
    trace = run_episode(agent, task, brain=LLMBrain(make_client(replies)))
    kinds = [s.kind for s in trace.steps]
    assert kinds == ["invalid_output", "tool_call", "final_answer"]
    assert trace.steps[0].raw_output == "I think I should look up the customer"
    assert trace.steps[1].error == "Unknown tool: delete_database"
    assert not trace.success
    assert trace.labels.needs_review  # we did not cause it, so we don't know the root step


def test_messages_show_rejected_replies_to_the_llm():
    agent, task, *_ = support_setup()
    trace = run_episode(agent, task, brain=LLMBrain(make_client([ok("oops")] + [ok("oops")] * 7)))
    msgs = build_messages(agent, task, trace.steps[:1])
    assert msgs[-1]["role"] == "user" and "rejected" in msgs[-1]["content"]
    assert trace.stop_reason == "max_steps"
