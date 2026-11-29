"""Summarize same-seed score, completion, and precision on common successes."""
import json
import random
import sys
from pathlib import Path
from statistics import mean, median

base = Path(__file__).resolve().parent
phase = sys.argv[1]
cases = {}
for path in (base / "episodes" / phase).glob("*.json"):
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["end_reason"] not in ("infra_error", "policy_error"):
        cases.setdefault(row["arm"], {})[row["seed"]] = row

def score_interval(delta):
    rng = random.Random(725)
    boot = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(5000))
    return [round(boot[i], 3) for i in (124, 4874)]

def measure(row, label):
    return next(m[1] * 1000 for g in row["goals"] for m in g["measures"] if m[0] == label)

out = {}
for arm, candidate in sorted(cases.items()):
    if arm == "baseline":
        continue
    baseline = cases.get("baseline", {})
    seeds = sorted(candidate.keys() & baseline.keys())
    good = [s for s in seeds if baseline[s]["success"] and candidate[s]["success"]]
    if not seeds or not good:
        continue
    assert all(baseline[s]["gpu_driver"] == candidate[s]["gpu_driver"] for s in seeds)
    delta = [candidate[s]["score"] - baseline[s]["score"] for s in seeds]
    details = {}
    for name, sample in (("baseline", baseline), (arm, candidate)):
        details[name] = dict(score=round(mean(sample[s]["score"] for s in seeds), 3),
                             successes=sum(sample[s]["success"] for s in seeds),
                             common_Q=round(mean(sample[s]["quality"] for s in good), 4),
                             common_steps=round(mean(sample[s]["steps"] for s in good), 2),
                             common_median_mm={label: round(median(measure(sample[s], label) for s in good), 3)
                                               for label in ("nut_m30 position", "bolt_m16x50 position")})
    out[arm] = dict(pairs=len(seeds), common_successes=len(good), metrics=details, delta=round(mean(delta), 3),
                    delta_ci95=score_interval(delta),
                    gained=[s for s in seeds if candidate[s]["success"] and not baseline[s]["success"]],
                    lost=[s for s in seeds if not candidate[s]["success"] and baseline[s]["success"]])
print(json.dumps(out, ensure_ascii=False, indent=2))
if out:
    (base / (phase + "-comparison.json")).write_text(json.dumps(out, indent=2), encoding="utf-8")
