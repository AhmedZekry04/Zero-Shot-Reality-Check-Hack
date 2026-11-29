"""Paired-by-seed A/B: python pair.py BASE.json[:ENV] ARMS.json [more.json ...]

BASE env defaults to "" (switches off). Every distinct env in the ARMS files is compared with the base per task, on the
seeds both ran: completions, Q==1.00 fraction among completions, mean steps (over seeds both completed), mean points,
seeds won/lost, protective stops.
"""
import json
import sys
from collections import defaultdict


def load(path):
    rows = json.load(open(path))
    return rows if isinstance(rows, list) else rows.get("rows", [])


bspec = sys.argv[1]
bpath, _, benv = bspec.partition(":")
base = {}
for r in load(bpath):
    if (r.get("env") or "") == benv and r.get("task") != "?":
        base[(r["task"], r["seed"])] = r
arms = defaultdict(dict)
for p in sys.argv[2:]:
    for r in load(p):
        if r.get("task") == "?":
            continue
        arms[r.get("env") or ""][(r["task"], r["seed"])] = r

short = {}
for e in arms:
    short[e] = e if len(e) < 60 else e[:57] + "..."
for e, rows in arms.items():
    print(f"\n=== arm: {e or '(all off)'}")
    print(f"{'task':16s} {'n':>3s} {'done b/a':>9s} {'Q1 b/a':>11s} {'steps b/a':>13s} {'d%':>6s} {'pts b/a':>13s} {'dpts':>6s}  lost/won  stops")
    tot = defaultdict(float)
    for task in sorted({t for t, _ in rows}):
        keys = [k for k in rows if k[0] == task and k in base]
        if not keys:
            continue
        b = [base[k] for k in keys]
        a = [rows[k] for k in keys]
        bd = sum(r.get("success", False) for r in b)
        ad = sum(r.get("success", False) for r in a)
        bq = sum(1 for r in b if r.get("success") and (r.get("quality") or 0) >= 0.999)
        aq = sum(1 for r in a if r.get("success") and (r.get("quality") or 0) >= 0.999)
        both = [k for k in keys if base[k].get("success") and rows[k].get("success")]
        bs = sum(base[k]["steps"] for k in both) / max(len(both), 1)
        as_ = sum(rows[k]["steps"] for k in both) / max(len(both), 1)
        bp = sum(r.get("score", 0) for r in b) / len(b)
        ap = sum(r.get("score", 0) for r in a) / len(a)
        lost = [k[1] for k in keys if base[k].get("success") and not rows[k].get("success")]
        won = [k[1] for k in keys if rows[k].get("success") and not base[k].get("success")]
        stops = sum(1 for r in a if r.get("end_reason") == "protective_stop")
        bqm = sum((base[k].get("quality") or 0) for k in both) / max(len(both), 1)
        aqm = sum((rows[k].get("quality") or 0) for k in both) / max(len(both), 1)
        print(f"{task:16s} {len(keys):3d} {bd:4d}/{ad:<4d} {bq:4d}/{aq:<4d}  {bs:6.1f}/{as_:<6.1f} {100 * (as_ - bs) / max(bs, 1):6.1f} "
              f"{bp:6.2f}/{ap:<6.2f} {ap - bp:+6.2f}  {lost}/{won}  {stops}  meanQ(both) {bqm:.3f}/{aqm:.3f}")
        tot["n"] += len(keys); tot["dp"] += (ap - bp) * len(keys)
    if tot["n"]:
        print(f"{'mean dpts/rep':16s} {tot['dp'] / tot['n']:+.2f}")
    if "-q" in sys.argv:
        continue
