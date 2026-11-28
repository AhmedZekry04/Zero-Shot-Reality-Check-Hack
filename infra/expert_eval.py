"""Headless privileged reference; uses engine scoring, not the HTTP policy path."""
from __future__ import annotations

import argparse
import json
import sys

from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

from tools.expert import Expert, parse_range
from .suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, suite_mean, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="inclusive range FIRST-LAST")
    parser.add_argument("--a4979fc-guard", action="store_true")
    args = parser.parse_args()
    seeds = list(parse_range(args.seeds))
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    rows = []
    for task in PUBLIC + MOCK:
        expert = Expert(task, noise=0, record=False, debug=False, catalog=catalog, max_steps=1200,
                        headless=True, a4979fc_guard=args.a4979fc_guard)
        try:
            for seed in seeds:
                expert.run(seed)
                row = dict(task=task, seed=seed, success=expert.success, score=expert.score, steps=expert.steps,
                           stop=expert.protective_stop)
                rows.append(row)
                print(f"{task} seed={seed} success={expert.success} steps={expert.steps} score={expert.score:.2f}",
                      file=sys.stderr, flush=True)
        finally:
            expert.env.close()
    summary = summarize(rows)
    for task, stats in summary.items():
        stats["protective_stops"] = sum(row["stop"] is not None for row in rows if row["task"] == task)
    print(json.dumps({"profile": "public", "seeds": seeds, "max_steps": 1200, "tasks": summary,
                      "public_mean_points": suite_mean(summary, PUBLIC), "mock_mean_points": suite_mean(summary, MOCK),
                      "episodes": rows}, indent=2))


if __name__ == "__main__":
    main()
