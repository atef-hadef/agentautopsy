"""Failure injectors: break an agent on purpose, at a known step, with a known type.

Key idea: we inject the failure WHILE the agent runs, not by editing a finished
trace. So the agent really reacts to the mistake (errors, wrong data, give-ups)
and the steps after the root cause look like real consequences. That is what
makes the root-cause problem hard, and the dataset honest.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from typing import Any

from agentautopsy.agents.base import Action, Agent, Task
from agentautopsy.trace import Step


def perturb_value(value: Any, key: str, agent: Agent, rng: random.Random) -> Any:
    """Return a believable but different value for one argument."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        new = value * rng.choice([0.5, 0.8, 1.25, 2.0])
        new = round(new, 2) if isinstance(value, float) else max(1, int(round(new)))
        return new if new != value else value + 1
    if isinstance(value, dict) and value:
        k = rng.choice(sorted(value))
        return {**value, k: perturb_value(value[k], k, agent, rng)}
    if isinstance(value, str):
        vocab = [v for v in agent.arg_vocab(key) if v != value]
        m = re.search(r"\d+", value)
        if vocab and (m is None or rng.random() < 0.6):
            return rng.choice(vocab)  # an existing but wrong entity -> silent wrong data
        if m:  # an id that does not exist -> the tool will raise an error
            width = len(m.group())
            new_digits = m.group()
            while new_digits == m.group():
                new_digits = str(rng.randrange(10**width)).zfill(width)
            return value[: m.start()] + new_digits + value[m.end():]
        return value + "_v2"
    return value


class Injector(ABC):
    failure_type: str

    def __init__(self, rng: random.Random, typical_tool_calls: int):
        self.target = rng.randrange(self.n_targets(typical_tool_calls))
        self._seen = 0

    def n_targets(self, typical_tool_calls: int) -> int:
        return max(1, typical_tool_calls)

    def eligible(self, action: Action, history: list[Step]) -> bool:
        return action.kind == "tool_call"

    def should_fire(self, action: Action, history: list[Step]) -> bool:
        """Fire on the `target`-th eligible action."""
        if not self.eligible(action, history):
            return False
        hit = self._seen == self.target
        self._seen += 1
        return hit

    @abstractmethod
    def mutate(self, action: Action, task: Task, agent: Agent, history: list[Step], rng: random.Random) -> Action: ...

    def follow_up(self, action: Action, history: list[Step]) -> Action | None:
        """Optionally keep overriding actions after firing (used by Loop)."""
        return None


class HallucinatedArgument(Injector):
    failure_type = "hallucinated_argument"

    def eligible(self, action, history):
        return action.kind == "tool_call" and bool(action.args)

    def n_targets(self, typical_tool_calls):
        return max(1, typical_tool_calls - 1)  # some tools have no arguments

    def mutate(self, action, task, agent, history, rng):
        key = rng.choice(sorted(action.args))
        args = {**action.args, key: perturb_value(action.args[key], key, agent, rng)}
        return Action("tool_call", action.thought, action.tool, args)


class WrongTool(Injector):
    failure_type = "wrong_tool"

    def mutate(self, action, task, agent, history, rng):
        other = rng.choice([t for t in agent.tools() if t != action.tool])
        return Action("tool_call", action.thought, other, dict(action.args))


class PrematureAnswer(Injector):
    failure_type = "premature_answer"

    def mutate(self, action, task, agent, history, rng):
        return Action("final_answer", "I am confident I already know the answer.",
                      answer=agent.fabricate_answer(task, rng))


class IgnoredObservation(Injector):
    failure_type = "ignored_observation"

    def n_targets(self, typical_tool_calls):
        return 1

    def eligible(self, action, history):
        # the real final answer, after a successful tool call (not a give-up message)
        return action.kind == "final_answer" and bool(history) and history[-1].error is None

    def mutate(self, action, task, agent, history, rng):
        return Action("final_answer", action.thought, answer=agent.fabricate_answer(task, rng))


def break_format(value: str) -> str:
    """Same information, wrong format: '14 hours'->'14hours', 'RF-AB12'->'RFAB12',
    '26.42'->'26,42' (French decimal comma), '844'->'844.0'."""
    if " " in value:
        return value.replace(" ", "")
    if "-" in value:
        return value.replace("-", "")
    if "." in value:
        return value.replace(".", ",")
    return value + ".0"


class WrongFinalFormat(Injector):
    failure_type = "wrong_final_format"

    def n_targets(self, typical_tool_calls):
        return 1

    def eligible(self, action, history):
        # same moment as IgnoredObservation: the real final answer after a successful step
        return action.kind == "final_answer" and bool(history) and history[-1].error is None

    def mutate(self, action, task, agent, history, rng):
        bad = break_format(task.expected_answer)
        answer = re.sub(re.escape(task.expected_answer), bad, action.answer or "", flags=re.IGNORECASE)
        return Action("final_answer", action.thought, answer=answer)


class Loop(Injector):
    failure_type = "loop"

    def __init__(self, rng, typical_tool_calls):
        super().__init__(rng, typical_tool_calls)
        # how many extra repeats; 99 = stuck until the step budget runs out
        self.repeats = rng.choice([1, 2, 99, 99])
        self._done = 0
        self._repeat: Action | None = None

    def n_targets(self, typical_tool_calls):
        return max(1, typical_tool_calls - 1)  # needs a previous call to repeat

    def eligible(self, action, history):
        return action.kind == "tool_call" and any(s.kind == "tool_call" and s.error is None for s in history)

    def mutate(self, action, task, agent, history, rng):
        prev = next(s for s in reversed(history) if s.kind == "tool_call" and s.error is None)
        self._repeat = Action("tool_call", "Let me check this again to be sure.", prev.tool, dict(prev.args))
        return self._repeat

    def follow_up(self, action, history):
        if self._repeat is not None and self._done < self.repeats:
            self._done += 1
            return self._repeat
        return None


INJECTORS: list[type[Injector]] = [
    HallucinatedArgument, WrongTool, IgnoredObservation, PrematureAnswer, Loop, WrongFinalFormat,
]
