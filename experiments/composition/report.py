"""Validate a complete closed-loop test matrix and bootstrap whole paired seeds."""
from collections import Counter
from itertools import combinations, product
import json
import random
from statistics import mean

import numpy as np
from .suite import GATE, CONTROLS, CONFIRM, ALIGN_GATE


def report(rows, start, seeds, split="gate"):
    tasks = {"gate": [*GATE, *CONTROLS], "confirm": list(CONFIRM), "transfer": [*GATE, *CONTROLS, *CONFIRM],
             "alignment": ALIGN_GATE}[split]
    arms = ("pure", "aligned") if split == "alignment" else ("pure", "rule", "learned")
    seed_ids = range(start, start+seeds)
    expected = set(product(tasks, seed_ids, arms))
    lookup = {(r["task"], r["seed"], r["arm"]): r for r in rows}
    if set(lookup) != expected or len(lookup) != len(rows):
        raise ValueError("missing, duplicate or unexpected rows")
    configs = {(r["base"], r["gpu"], r["max_steps"], r.get("engine"), r.get("image"), r.get("safety"))
               for r in rows}
    if len(configs) != 1 or any(r["success"] != (r["end"] == "success") for r in rows):
        raise ValueError("configuration or termination mismatch")
    if split == "alignment" and any(r.get("safety") != "enforce" for r in rows):
        raise ValueError("alignment gate requires strict force stops")
    def correct(r):
        return (r["expected"] == r["planned"] if r["ordered"]
                else sorted(r["expected"]) == sorted(r["planned"]))
    def stats(selected):
        ok = [r for r in selected if r["success"]]
        return dict(n=len(selected), completed=len(ok), points=mean(r["score"] for r in selected),
                    quality=mean(r["quality"] for r in ok) if ok else None,
                    steps=mean(r["steps"] for r in ok) if ok else None,
                    plan_correct=sum(correct(r) for r in selected),
                    act_p95=float(np.quantile([r["act_s"] for r in selected], .95)),
                    mean_episode_call_p95_ms=(mean(r["call_p95_ms"] for r in selected)
                                              if all("call_p95_ms" in r for r in selected) else None),
                    force_over_150=(sum(r["peaks"]["tcp_force_n"] > 150 for r in selected)
                                    if all(r.get("peaks") for r in selected) else None),
                    ends=dict(Counter(r["end"] for r in selected)))
    def compare(selected, ref, cand):
        diff, losses, rescues, plan_fix, plan_break = [], [], [], 0, 0
        unresolved, wrong_edits = 0, 0
        for s in seed_ids:
            ds = []
            for t in selected:
                a, b = lookup[t, s, ref], lookup[t, s, cand]
                if any(a.get(k) != b.get(k) for k in ("expected", "ordered", "instruction", "initial_state")):
                    raise ValueError("mismatched task, instruction or initial state")
                if a["success"] != b["success"]:
                    (losses if a["success"] else rescues).append((t, s))
                pa, pb = correct(a), correct(b)
                plan_fix += pb and not pa
                plan_break += pa and not pb
                unresolved += not pb and a["planned"] == b["planned"]
                wrong_edits += not pb and a["planned"] != b["planned"]
                ds.append(b["score"] - a["score"])
            diff.append(mean(ds))
        rng = random.Random(29283)
        interval = np.quantile([mean(rng.choices(diff, k=seeds)) for _ in range(5000)], [.025, .975])
        return dict(delta=mean(diff), interval95=interval.tolist(), rescue=rescues, regression=losses,
                    plan_fix=plan_fix, plan_break=plan_break, unchanged_wrong_plans=unresolved,
                    changed_but_wrong_plans=wrong_edits)
    return dict(arms={a: stats([r for r in rows if r["arm"]==a]) for a in arms},
                tasks={t: {a: stats([lookup[t,s,a] for s in seed_ids]) for a in arms} for t in tasks},
                pairs={f"{a}:{b}": compare(tasks,a,b) for a,b in combinations(arms, 2)})


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--seeds", required=True, type=int)
    p.add_argument("--split", choices=["gate","confirm","transfer","alignment"], default="gate")
    a = p.parse_args()
    rows = []
    for f in a.files:
        with open(f) as fd:
            rows.extend(map(json.loads, fd))
    print(json.dumps(report(rows, a.start, a.seeds, a.split), indent=2, allow_nan=False))
