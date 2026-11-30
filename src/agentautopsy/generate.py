"""Generate a labeled dataset of agent traces.

    # Week 1 brain (Python rules): fast, free, offline
    python -m agentautopsy.generate --n 600 --seed 0

    # Week 2 brain (real LLM through Groq): needs GROQ_API_KEY
    python -m agentautopsy.generate --brain llm --n 20 --inject-rate 0.3 --out data/traces_llm.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agentautopsy.agents import AGENTS
from agentautopsy.inject import INJECTORS
from agentautopsy.llm import LLMError
from agentautopsy.runner import run_episode
from agentautopsy.trace import Trace


def generate(n: int, inject_rate: float = 0.7, seed: int = 0, brain: Any = None,
             difficulty: str = "easy") -> Iterator[Trace]:
    """difficulty: "easy", "hard", or "mixed" (half and half)."""
    master = random.Random(seed)
    names = sorted(AGENTS)
    for i in range(n):
        ep_seed = master.randrange(2**32)
        rng = random.Random(ep_seed)
        agent = AGENTS[rng.choice(names)](random.Random(rng.randrange(2**32)))
        level = difficulty if difficulty != "mixed" else rng.choice(["easy", "hard"])
        task = agent.sample_task(level)
        injector = None
        if rng.random() < inject_rate:
            injector = rng.choice(INJECTORS)(rng, agent.typical_tool_calls)
        yield run_episode(agent, task, injector, rng, trace_id=f"t{i:05d}-{ep_seed:08x}", brain=brain)


def summarize(traces: list[Trace]) -> str:
    lines = [f"{len(traces)} traces"]
    by_type = Counter(t.labels.failure_type or "clean" for t in traces)
    lines.append(f"{'type':24} {'count':>6} {'success':>8} {'recovered':>10} {'review':>7}")
    for ftype, count in sorted(by_type.items()):
        group = [t for t in traces if (t.labels.failure_type or "clean") == ftype]
        succ = sum(t.success for t in group) / count
        rec = sum(t.labels.recovered for t in group) / count
        rev = sum(t.labels.needs_review for t in group)
        lines.append(f"{ftype:24} {count:6d} {succ:8.0%} {rec:10.0%} {rev:7d}")
    agents = Counter(t.agent for t in traces)
    lines.append("agents: " + ", ".join(f"{a}={c}" for a, c in sorted(agents.items())))
    # success per task type, on clean traces only: how hard is each type for this brain?
    clean = [t for t in traces if not t.labels.injected]
    if clean:
        lines.append("")
        lines.append(f"{'task type (clean only)':24} {'count':>6} {'success':>8}")
        for ttype, count in sorted(Counter(f"{t.agent}/{t.task_type}" for t in clean).items()):
            group = [t for t in clean if f"{t.agent}/{t.task_type}" == ttype]
            lines.append(f"{ttype:24} {count:6d} {sum(t.success for t in group) / count:8.0%}")
    invalid = sum(s.kind == "invalid_output" for t in traces for s in t.steps)
    if invalid:
        lines.append(f"invalid LLM outputs: {invalid}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate labeled agent traces.")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--inject-rate", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/traces_v0.jsonl"))
    p.add_argument("--brain", choices=["scripted", "llm"], default="scripted")
    p.add_argument("--model", default=None, help="Groq model id (LLM brain only)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--difficulty", choices=["easy", "hard", "mixed"], default="easy")
    args = p.parse_args(argv)

    brain = None
    if args.brain == "llm":
        from agentautopsy.brains import LLMBrain
        from agentautopsy.llm import DEFAULT_MODEL, GroqClient

        try:
            brain = LLMBrain(GroqClient(model=args.model or DEFAULT_MODEL, temperature=args.temperature))
        except LLMError as e:
            sys.exit(f"error: {e}")

    traces: list[Trace] = []
    try:
        for t in generate(args.n, args.inject_rate, args.seed, brain=brain, difficulty=args.difficulty):
            traces.append(t)
            if brain is not None:  # LLM runs are slow: show progress
                print(f"  [{len(traces)}/{args.n}] {t.agent:8} {t.task_type:14} {t.labels.failure_type or 'clean':22} "
                      f"{'OK' if t.success else 'FAIL'}", file=sys.stderr)
    except LLMError as e:  # e.g. rate limit after all retries: keep what we already have
        print(f"stopped early after {len(traces)} traces: {e}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(t.model_dump_json() + "\n")
    print(summarize(traces))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
