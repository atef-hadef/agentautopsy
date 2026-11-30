"""Run one episode of an agent on a task and record it as a Trace."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, Callable

from agentautopsy.agents.base import Action, Agent, Task, ToolError
from agentautopsy.brains import ScriptedBrain
from agentautopsy.trace import Labels, Step, Trace

if TYPE_CHECKING:
    from agentautopsy.inject import Injector


def execute(action: Action, index: int, tools: dict[str, Callable[..., Any]]) -> Step:
    if action.kind == "final_answer":
        return Step(index=index, kind="final_answer", thought=action.thought, answer=action.answer)
    if action.kind == "invalid_output":
        return Step(index=index, kind="invalid_output", raw_output=action.raw_output, error=action.error)

    step = Step(index=index, kind="tool_call", thought=action.thought, tool=action.tool, args=dict(action.args))
    fn = tools.get(action.tool or "")
    if fn is None:
        step.error = f"Unknown tool: {action.tool}"
        return step
    try:
        step.observation = fn(**action.args)
    except ToolError as e:
        step.error = str(e)
    except TypeError as e:  # wrong argument names, like a real API rejecting a bad schema
        step.error = f"Invalid arguments for {action.tool}: {e}"
    return step


def run_episode(
    agent: Agent,
    task: Task,
    injector: Injector | None = None,
    rng: random.Random | None = None,
    trace_id: str = "",
    brain: Any = None,
) -> Trace:
    rng = rng or random.Random()
    brain = brain or ScriptedBrain()
    tools = agent.tools()
    steps: list[Step] = []
    labels = Labels(injected=False)
    fired = False
    stop_reason = "max_steps"

    for i in range(task.max_steps or agent.max_steps):
        last = steps[-1] if steps else None
        if brain.simulate_give_up and last is not None and last.error and rng.random() > agent.recovery_prob:
            action = Action(
                kind="final_answer",
                thought="The tool call failed, so I will stop here.",
                answer=f"I could not complete the task: {last.error}",
            )
        else:
            action = brain(agent, task, steps)

        if injector is not None:
            if fired:
                override = injector.follow_up(action, steps)
                if override is not None:
                    action = override
            elif injector.should_fire(action, steps):
                action = injector.mutate(action, task, agent, steps, rng)
                fired = True
                labels = Labels(injected=True, failure_type=injector.failure_type, root_cause_step=i)

        steps.append(execute(action, i, tools))
        if action.kind == "final_answer":
            stop_reason = "answered"
            break

    final = steps[-1].answer if steps and steps[-1].kind == "final_answer" else None
    success = agent.is_correct(task, final)
    if labels.injected and success:
        labels.recovered = True
    if brain.name == "llm" and not success:
        # We only know the root cause when WE caused it. If the LLM failed by itself,
        # or already had problems before our injection, a human must label the trace.
        before = steps[: labels.root_cause_step] if labels.injected else steps
        if not labels.injected or any(s.error for s in before):
            labels.needs_review = True

    return Trace(
        trace_id=trace_id,
        agent=agent.name,
        brain=brain.name,
        model=brain.model,
        temperature=brain.temperature,
        task=task.prompt,
        task_type=task.kind,
        difficulty=task.difficulty,
        expected_answer=task.expected_answer,
        steps=steps,
        final_answer=final,
        success=success,
        stop_reason=stop_reason,
        labels=labels,
    )
