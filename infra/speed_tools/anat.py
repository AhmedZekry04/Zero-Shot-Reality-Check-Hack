"""Step anatomy of successful reps from out["timing"]["seq"]: python anat.py out.json [TASK,...] [ENV]

Labels each waypoint by its place in the plan: survey (until planned_at), then per placement
approach / descend / grasp / lift / raised / hover / pause+settle (closed-gripper holds and moves between hover
and the final descent) / descent / ease / release / retreat, and 'reset' (open moves + survey hold between placements).
"""
import json
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
rows = rows if isinstance(rows, list) else rows.get("rows", [])
tasks = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else None
env = sys.argv[3] if len(sys.argv) > 3 else ""
verbose = "-v" in sys.argv


def label(seq, planned_at):
    out, t, i = [], 0, 0
    # survey: waypoints that end at or before planned_at
    while i < len(seq) and t + seq[i][1] <= (planned_at or 0) + 0:
        out.append(("survey", seq[i])); t += seq[i][1]; i += 1
    placement = 0
    while i < len(seq):
        # open-gripper moves/holds before the grasp hold
        opens = []
        while i < len(seq) and not (seq[i][0] == "h" and seq[i][3] < 0.5):
            if seq[i][3] < 0.5:
                break
            opens.append(seq[i]); i += 1
        if opens:
            ops = list(opens)  # reset/survey moves (placements after the first), then approach + descend
            if len(ops) >= 2:
                for o in ops[:-2]:
                    out.append(("reset" if placement else "pre", o))
                out.append(("approach", ops[-2])); out.append(("descend", ops[-1]))
            else:
                out.append(("approach", ops[0]))
        if i >= len(seq):
            break
        if seq[i][0] == "h" and seq[i][3] < 0.5:
            out.append(("grasp", seq[i])); i += 1
        # closed moves until the release (open hold)
        closed = []
        while i < len(seq) and not (seq[i][0] == "h" and seq[i][3] > 0.5 and seq[i][3] >= 0.95):
            closed.append(seq[i]); i += 1
        names = ["lift", "raised", "hover"]
        # final descent = the last non-hold closed move(s) after the last closed hold; ease = closed hold with grip>0
        last_hold = max([k for k, s in enumerate(closed) if s[0] == "h" and s[3] < 0.05] or [-1])
        for k, s in enumerate(closed):
            if s[0] == "h" and s[3] > 0.05:
                out.append(("ease", s))
            elif k < 3 and k <= last_hold or (k < 3 and last_hold < 0 and k < len(closed) - 1):
                out.append((names[k], s))
            elif k > last_hold and s[0] != "h":
                out.append(("descent", s))
            else:
                out.append(("pause/settle", s))
        if i < len(seq):
            out.append(("release", seq[i])); i += 1
        if i < len(seq) and seq[i][3] > 0.5 and seq[i][0] != "h":
            out.append(("retreat", seq[i])); i += 1
        placement += 1
    return out


agg = defaultdict(lambda: defaultdict(list))
for r in sorted(rows, key=lambda r: (r.get("task"), r.get("seed", 0))):
    if not r.get("success") or (tasks and r.get("task") not in tasks) or (r.get("env") or "") != env:
        continue
    tm = r.get("timing") or {}
    seq = tm.get("seq", [])
    lab = label(seq, tm.get("planned_at"))
    per = defaultdict(int)
    for name, s in lab:
        per[name] += s[1]
    per["tail"] = r["steps"] - sum(s[1] for s in seq)
    per["total"] = r["steps"]
    for k, v in per.items():
        agg[r["task"]][k].append(v)
    if verbose:
        print(r["task"], r["seed"], r["steps"], " ".join(f"{n[:4]}:{s[0]}{s[1]}" for n, s in lab), f"tail:{per['tail']}")

order = ["survey", "pre", "approach", "descend", "grasp", "lift", "raised", "hover", "pause/settle", "descent", "ease",
         "release", "retreat", "reset", "tail", "total"]
print(f"{'task':18s} n  " + " ".join(f"{o[:7]:>7s}" for o in order))
for t, d in agg.items():
    n = len(d["total"])
    print(f"{t:18s} {n:2d} " + " ".join(f"{sum(d[o]) / n:7.1f}" if d.get(o) else f"{'-':>7s}" for o in order))
