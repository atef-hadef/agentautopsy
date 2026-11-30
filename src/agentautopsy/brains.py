"""Brains: the part of an agent that decides the next action.

Both brains have the same "plug" (interface): brain(agent, task, history) -> Action.
So the runner does not care whether Python rules or an LLM is deciding.
"""

from __future__ import annotations

import json
from typing import Any

from agentautopsy.agents.base import Action, Agent, Task
from agentautopsy.llm import GroqClient, InvalidOutputError
from agentautopsy.trace import Step


class ScriptedBrain:
    """Week 1 brain: the hand-written Python rules in agent.policy()."""

    name = "scripted"
    model = None
    temperature = None
    simulate_give_up = True  # the runner fakes "give up after an error" for this brain

    def __call__(self, agent: Agent, task: Task, history: list[Step]) -> Action:
        return agent.policy(task, history)


SYSTEM_PROMPT = """You are {role}.
Solve the user's task step by step using the tools below.

Tools:
{tools}

At every turn, reply with exactly ONE JSON object and nothing else:
- to call a tool:  {{"thought": "<short reasoning>", "action": "tool_call", "tool": "<tool name>", "args": {{...}}}}
- to finish:       {{"thought": "<short reasoning>", "action": "final_answer", "answer": "<answer for the user>"}}

Use only values you saw in the task or in tool results. Put the key facts (codes, numbers) in the final answer."""


def render_tools(agent: Agent) -> str:
    lines = []
    for spec in agent.tool_specs:
        args = ", ".join(f"{a}: {d}" for a, d in spec["args"].items()) or "no arguments"
        lines.append(f"- {spec['name']}({', '.join(spec['args'])}): {spec['description']} Args: {args}")
    return "\n".join(lines)


def build_messages(agent: Agent, task: Task, history: list[Step]) -> list[dict[str, str]]:
    """Turn the task + past steps into a chat conversation for the LLM."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(role=agent.role, tools=render_tools(agent))},
        {"role": "user", "content": task.prompt},
    ]
    for step in history:
        if step.kind == "invalid_output":
            messages.append({"role": "assistant", "content": step.raw_output or ""})
            messages.append({"role": "user", "content": f"Your reply was rejected: {step.error}. "
                                                        "Reply with exactly one JSON object as described."})
        elif step.kind == "tool_call":
            call = {"thought": step.thought, "action": "tool_call", "tool": step.tool, "args": step.args}
            messages.append({"role": "assistant", "content": json.dumps(call)})
            result = f"Tool error: {step.error}" if step.error else f"Tool result: {json.dumps(step.observation)}"
            messages.append({"role": "user", "content": result})
    return messages


def _invalid(raw: str, why: str) -> Action:
    return Action("invalid_output", thought="", raw_output=raw, error=why)


def parse_action(raw: str) -> Action:
    """LLM text -> Action. Anything wrong becomes an 'invalid_output' action, never a crash."""
    try:
        obj: Any = json.loads(raw)
    except json.JSONDecodeError:
        return _invalid(raw, "reply is not valid JSON")
    if not isinstance(obj, dict):
        return _invalid(raw, "reply is not a JSON object")

    kind = obj.get("action")
    thought = str(obj.get("thought") or "")
    if kind == "tool_call":
        tool, args = obj.get("tool"), obj.get("args") or {}
        if not isinstance(tool, str) or not tool:
            return _invalid(raw, "tool_call without a 'tool' name")
        if not isinstance(args, dict):
            return _invalid(raw, "'args' must be a JSON object")
        return Action("tool_call", thought, tool, args)
    if kind == "final_answer":
        answer = obj.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return _invalid(raw, "final_answer without an 'answer'")
        return Action("final_answer", thought, answer=answer)
    return _invalid(raw, f"'action' must be 'tool_call' or 'final_answer', got {kind!r}")


class LLMBrain:
    """Week 2 brain: asks an LLM (through Groq) for the next action."""

    name = "llm"
    simulate_give_up = False  # the LLM decides by itself whether to give up

    def __init__(self, client: GroqClient):
        self.client = client
        self.model = client.model
        self.temperature = client.temperature

    def __call__(self, agent: Agent, task: Task, history: list[Step]) -> Action:
        try:
            raw = self.client.chat(build_messages(agent, task, history))
        except InvalidOutputError as e:  # the API itself rejected the model's reply
            return _invalid(e.raw_output, str(e))
        return parse_action(raw)
