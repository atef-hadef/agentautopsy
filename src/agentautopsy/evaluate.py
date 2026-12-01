"""Score a detector against the ground-truth labels.

This is the ONLY place where `labels` is read, and only to grade the detector.

Usage:
    python -m agentautopsy.evaluate --data data/traces_v0.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Callable

from .detect import Diagnosis, diagnose
from .trace import Trace


def load_traces(path: str | Path) -> list[Trace]:
    with open(path, encoding="utf-8") as f:
        return [Trace.model_validate_json(line) for line in f if line.strip()]


def truly_failed(trace: Trace) -> bool:
    # recovered = a failure was injected but the agent fixed it: not a failure to report
    lbl = trace.labels
    return (lbl.injected and not lbl.recovered) or lbl.needs_review


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0  # 0 instead of a crash when there is nothing to count


def score(traces: list[Trace], detector: Callable[[Trace], Diagnosis] = diagnose) -> dict:
    tp = fp = fn = 0  # true alarms, false alarms, missed failures
    right_step = right_type = known_step = known_type = 0
    caught, total = Counter(), Counter()  # per failure type, for recall by type

    for trace in traces:
        guess = detector(trace)
        real = truly_failed(trace)
        ftype = trace.labels.failure_type
        if real and ftype:
            total[ftype] += 1
        if guess.failed and real:
            tp += 1
            if ftype:
                caught[ftype] += 1
                known_type += 1
                right_type += guess.failure_type == ftype
            if trace.labels.root_cause_step is not None:
                known_step += 1
                right_step += guess.step == trace.labels.root_cause_step
        elif guess.failed:
            fp += 1
        elif real:
            fn += 1

    return {
        "n": len(traces),
        "precision": _ratio(tp, tp + fp),  # of the alarms, how many were real?
        "recall": _ratio(tp, tp + fn),  # of the real failures, how many did we catch?
        "step_accuracy": _ratio(right_step, known_step),  # among caught failures
        "type_accuracy": _ratio(right_type, known_type),
        "recall_by_type": {t: _ratio(caught[t], total[t]) for t in sorted(total)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the rule-based detector.")
    parser.add_argument("--data", default="data/traces_v0.jsonl")
    args = parser.parse_args()

    s = score(load_traces(args.data))
    print(f"traces: {s['n']}")
    for key in ("precision", "recall", "step_accuracy", "type_accuracy"):
        print(f"{key:14} {s[key]:.2f}")
    print("recall by failure type:")
    for ftype, value in s["recall_by_type"].items():
        print(f"  {ftype:22} {value:.2f}")


if __name__ == "__main__":
    main()
