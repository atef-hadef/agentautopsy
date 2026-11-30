"""The trace format: one common shape for every agent run.

Every detector we build later reads this format, so it is the most important
design decision of the project. Rules:

* A trace is a list of steps. A step is either a tool call (with its result
  or error) or the final answer.
* `labels` is the ground truth. A detector must NEVER read it: it is only
  used to train and score detectors.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FailureType = Literal[
    "hallucinated_argument",  # a tool argument was invented (wrong id, wrong amount...)
    "wrong_tool",  # the agent called a tool that does not fit the step
    "ignored_observation",  # the final answer contradicts what the tools returned
    "premature_answer",  # the agent answered before collecting the needed facts
    "loop",  # the agent repeated the same call instead of moving forward
    "wrong_final_format",  # the right value, written in a format the user/system cannot use
]

FAILURE_TYPES: tuple[str, ...] = FailureType.__args__  # type: ignore[attr-defined]


class Step(BaseModel):
    index: int
    # invalid_output = the LLM replied with something that is not a valid action
    kind: Literal["tool_call", "final_answer", "invalid_output"]
    thought: str = ""
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    observation: Any = None
    error: str | None = None
    answer: str | None = None
    raw_output: str | None = None  # what the LLM really wrote, kept for invalid outputs


class Labels(BaseModel):
    injected: bool
    failure_type: FailureType | None = None
    root_cause_step: int | None = None
    recovered: bool = False  # a failure was injected but the task still succeeded
    # an LLM failure we did NOT cause: we know it failed, not where. A human must label it.
    needs_review: bool = False


class Trace(BaseModel):
    schema_version: str = "0.2"
    trace_id: str
    agent: str
    brain: Literal["scripted", "llm"] = "scripted"
    model: str | None = None
    temperature: float | None = None
    task: str
    task_type: str = "basic"
    difficulty: Literal["easy", "hard"] = "easy"
    expected_answer: str
    steps: list[Step]
    final_answer: str | None
    success: bool
    stop_reason: Literal["answered", "max_steps"]
    labels: Labels
