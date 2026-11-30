"""Base class for the test agents.

An agent = an environment (fake database, documents...) + tools + a policy.
The policy is the "brain": given the task and the steps so far, it decides the
next action. In week 1 the policy is plain Python, so traces are free and
reproducible. In week 2 we plug an LLM in its place, using the same interface.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from agentautopsy.trace import Step


class ToolError(Exception):
    """Raised by a tool when the call is invalid (unknown id, bad amount...)."""


@dataclass
class Action:
    kind: Literal["tool_call", "final_answer", "invalid_output"]
    thought: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None
    raw_output: str | None = None  # only for invalid_output
    error: str | None = None  # only for invalid_output: why it was rejected


@dataclass
class Task:
    prompt: str
    params: dict[str, Any]  # values written in the prompt: the policy may use them
    expected_answer: str  # hidden from the policy: used only to score the answer
    kind: str = "basic"  # task type, e.g. "latest_order"; lets us measure failure rate per type
    difficulty: Literal["easy", "hard"] = "easy"
    max_steps: int | None = None  # hard tasks need more steps than the agent default
    check: dict[str, Any] = field(default_factory=dict)  # hidden extra facts for scoring


def last_ok(history: list[Step]) -> dict[str, Any]:
    """Latest successful observation for each tool."""
    out: dict[str, Any] = {}
    for step in history:
        if step.kind == "tool_call" and step.error is None and step.tool:
            out[step.tool] = step.observation
    return out


class Agent(ABC):
    name: str = "base"
    # For the LLM brain: who the agent is, and the "user manual" of its tools.
    # The LLM cannot read our Python code, so this text is all it knows about the tools.
    role: str = "an assistant"
    tool_specs: list[dict[str, Any]] = []  # [{"name", "description", "args": {arg: description}}]
    max_steps: int = 8
    typical_tool_calls: int = 2
    recovery_prob: float = 0.5  # after a tool error: chance to retry instead of giving up

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.build_env()

    @abstractmethod
    def build_env(self) -> None:
        """Create the fake world (customers, documents, tables...)."""

    @abstractmethod
    def tools(self) -> dict[str, Callable[..., Any]]:
        """Tool name -> function. Tools raise ToolError on bad input."""

    @abstractmethod
    def sample_task(self, difficulty: Literal["easy", "hard"] = "easy") -> Task:
        """Draw a random task that this agent can solve.

        Hard tasks are built around mistakes real LLM agents often make. Each one still
        has ONE correct answer, and the scripted policy must always solve it."""

    @abstractmethod
    def policy(self, task: Task, history: list[Step]) -> Action:
        """Decide the next action from the task and the steps so far."""

    @abstractmethod
    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        """A plausible but WRONG final answer, in the normal answer format."""

    def arg_vocab(self, arg: str) -> list[Any]:
        """Realistic values for an argument name. Used to invent believable mistakes."""
        return []

    def is_correct(self, task: Task, answer: str | None) -> bool:
        if not answer:
            return False
        exp = re.escape(task.expected_answer.strip().lower())
        # whole-token match: "14" must not match "140" or "14.5"
        return re.search(rf"(?<![\w.]){exp}(?!\w|\.\d)", normalize_numbers(answer).lower()) is not None


def normalize_numbers(text: str) -> str:
    """'2,022' -> '2022' (thousands separator). '26,42' (decimal comma) is NOT changed:
    that is a real format error, see the wrong_final_format failure type."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
