"""Paired A/B summary of warm_run JSON outputs: per task x arm, completions, mean points, mean steps,
and paired step delta vs the first arm on seeds both arms completed.
    python ab.py out.json [more.json ...] [--base SUBSTR]
"""
import json
import sys
from collections import defaultdict

files = [a for a in sys.argv[1:] if not a.startswith("--")]
base_sub = None
if "--base" in sys.argv:
    base_sub = sys.argv[sys.argv.index("--base") + 1]
rows = []
for f in files:
    d = json.load(open(f))
    rows += d if isinstance(d, list) else d.get("rows", d.get("results", []))
by = defaultdict(dict)
arms, tasks = [], []
for r in rows:
    e, t = r.get("env", ""), r.get("task")
    if e not in arms:
        arms.append(e)
    if t not in tasks:
        tasks.append(t)
    by[(e, t)][r.get("seed")] = r
base = arms[0] if base_sub is None else next(a for a in arms if base_sub in a)


def pts(r):
    return float(r.get("score", 0) or 0)


tot = defaultdict(lambda: [0, 0, 0.0, 0])
print(f"{'task':28s} {'arm':44s} {'done':>6s} {'pts':>6s} {'steps':>6s} {'dSteps':>7s} {'dPts':>6s} {'n':>3s} lost/gained")
for t in sorted(tasks):
    for e in arms:
        rs = by[(e, t)]
        if not rs:
            continue
        done = sum(bool(r.get("success")) for r in rs.values())
        p = sum(pts(r) for r in rs.values()) / len(rs)
        st = [r["steps"] for r in rs.values() if r.get("success")]
        b = by[(base, t)]
        paired = [(rs[s]["steps"] - b[s]["steps"]) for s in rs if s in b and rs[s].get("success") and b[s].get("success")]
        dp = sum(pts(rs[s]) - pts(b[s]) for s in rs if s in b) / max(1, len([s for s in rs if s in b]))
        lost = sorted(s for s in rs if s in b and b[s].get("success") and not rs[s].get("success"))
        gained = sorted(s for s in rs if s in b and rs[s].get("success") and not b[s].get("success"))
        tot[e][0] += done
        tot[e][1] += len(rs)
        tot[e][2] += p
        tot[e][3] += 1
        ends = defaultdict(int)
        for r in rs.values():
            if not r.get("success"):
                ends[r.get("end_reason")] += 1
        print(f"{t:28s} {e[:44]:44s} {done:3d}/{len(rs):<2d} {p:6.1f} {sum(st) / max(1, len(st)):6.0f} "
              f"{(sum(paired) / max(1, len(paired))) if e != base else 0:7.1f} {dp if e != base else 0:6.2f} {len(paired):3d} "
              f"{lost}/{gained} {dict(ends) if ends else ''}")
print()
for e in arms:
    d, n, p, k = tot[e]
    print(f"{e[:60]:60s} {d}/{n}  mean pts/task {p / max(1, k):.2f}")
