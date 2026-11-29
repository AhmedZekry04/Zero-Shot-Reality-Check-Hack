"""Summarize complete held-out pairs; never interpret missing runs as failures."""
import argparse
from collections import Counter
import csv
import json
import random
from statistics import mean


def compare(rows, tasks, seeds, pure, candidate):
    tasks, seeds = tuple(tasks), tuple(seeds)
    if len(set(tasks)) != len(tasks) or len(set(seeds)) != len(seeds) or pure == candidate:
        raise ValueError("tasks, seeds and arms must be distinct")
    expected = {(t, s, a) for t in tasks for s in seeds for a in (pure, candidate)}
    pairs = {}
    configs = set()
    for r in rows:
        k = (r["task"], r["seed"], r["weights"])
        if k in pairs or k not in expected:
            raise ValueError(f"duplicate or unexpected row: {k}")
        if r.get("error") or r["end_reason"] not in {"success", "step_limit", "protective_stop", "act_budget_exceeded", "done"}:
            raise ValueError(f"invalid repetition: {k}")
        if r["success"] != (r["end_reason"] == "success"):
            raise ValueError(f"inconsistent end reason: {k}")
        if type(r.get("max_steps")) is not int or r["max_steps"] <= 0:
            raise ValueError(f"missing or invalid step budget: {k}")
        configs.add((r["entry"], r["env"], r["gpu"], r["max_steps"]))
        pairs[k] = r
    if (missing := expected - pairs.keys()) or len(configs) != 1:
        raise ValueError(f"{len(missing)} missing runs; configurations: {configs}")

    def stats(selected):
        success = [r for r in selected if r["success"]]
        return dict(completed=len(success), n=len(selected), points=mean(r["score"] for r in selected),
                    quality=mean(r["quality"] for r in success) if success else None,
                    steps=mean(r["steps"] for r in success) if success else None,
                    ends=dict(Counter(r["end_reason"] for r in selected)))

    groups = [(t, [t]) for t in tasks] + [("all", tasks)]
    summary = {name: {arm: stats([pairs[t, s, path] for t in ts for s in seeds])
                      for arm, path in (("pure", pure), ("trained", candidate))} for name, ts in groups}
    rescue = loss = 0
    deltas = []
    for s in seeds:
        diff = []
        for t in tasks:
            a, b = pairs[t, s, pure], pairs[t, s, candidate]
            rescue += b["success"] and not a["success"]
            loss += a["success"] and not b["success"]
            diff.append(b["score"] - a["score"])
        deltas.append(mean(diff))
    # Resample seeds, keeping the task mix and arm pairing intact.
    rng = random.Random(419)
    draws = sorted(mean(rng.choices(deltas, k=len(seeds))) for _ in range(10000))
    return dict(tasks=summary, delta_points=mean(deltas), interval95=[draws[249], draws[9749]],
                rescues=rescue, regressions=loss)


def compare_environments(rows, tasks, seeds, pure, candidate, envs=("",)):
    if not envs or len(set(envs)) != len(envs) or {r["env"] for r in rows} != set(envs):
        raise ValueError("result settings do not match the expected settings")
    if len(envs) == 1:
        return compare(rows, tasks, seeds, pure, candidate)
    return {"environments": {e: compare([r for r in rows if r["env"] == e], tasks, seeds, pure, candidate)
                             for e in envs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+")
    parser.add_argument("--tasks", required=True, help="comma-separated expected tasks")
    parser.add_argument("--seeds", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--pure", default="v171/pure/weights")
    parser.add_argument("--candidate", default="v171/dataset-a/weights")
    parser.add_argument("--env", default="", help="same semicolon-separated settings as the sweep")
    parser.add_argument("--csv", help="optional per-task seed results")
    args = parser.parse_args()
    rows = []
    for path in args.input:
        with open(path) as f:
            rows.extend(json.load(f))
    report = compare_environments(rows, args.tasks.split(","), range(args.seeds[0], args.seeds[1] + 1),
                                  args.pure, args.candidate, args.env.split(";"))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, ["task", "seed", "env", "weights", "gpu", "max_steps", "success", "score", "quality", "steps",
                                        "end_reason"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: (r["task"], r["seed"], r["weights"])))
    print(json.dumps(report, indent=2, allow_nan=False))
