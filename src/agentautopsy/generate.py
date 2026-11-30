"""Generate a labeled dataset of agent traces.

    agentautopsy-generate --n 600 --inject-rate 0.7 --seed 0 --out data/traces_v0.jsonl
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from agentautopsy.agents import AGENTS
from agentautopsy.inject import INJECTORS
from agentautopsy.runner import run_episode
from agentautopsy.trace import Trace


def generate(n: int, inject_rate: float = 0.7, seed: int = 0) -> Iterator[Trace]:
    master = random.Random(seed)
    names = sorted(AGENTS)
    for i in range(n):
        ep_seed = master.randrange(2**32)
        rng = random.Random(ep_seed)
        agent = AGENTS[rng.choice(names)](random.Random(rng.randrange(2**32)))
        task = agent.sample_task()
        injector = None
        if rng.random() < inject_rate:
            injector = rng.choice(INJECTORS)(rng, agent.typical_tool_calls)
        yield run_episode(agent, task, injector, rng, trace_id=f"t{i:05d}-{ep_seed:08x}")


def summarize(traces: list[Trace]) -> str:
    lines = [f"{len(traces)} traces"]
    by_type = Counter(t.labels.failure_type or "clean" for t in traces)
    lines.append(f"{'type':24} {'count':>6} {'success':>8} {'recovered':>10}")
    for ftype, count in sorted(by_type.items()):
        group = [t for t in traces if (t.labels.failure_type or "clean") == ftype]
        succ = sum(t.success for t in group) / count
        rec = sum(t.labels.recovered for t in group) / count
        lines.append(f"{ftype:24} {count:6d} {succ:8.0%} {rec:10.0%}")
    agents = Counter(t.agent for t in traces)
    lines.append("agents: " + ", ".join(f"{a}={c}" for a, c in sorted(agents.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate labeled agent traces.")
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--inject-rate", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/traces_v0.jsonl"))
    args = p.parse_args(argv)

    traces = list(generate(args.n, args.inject_rate, args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(t.model_dump_json() + "\n")
    print(summarize(traces))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
