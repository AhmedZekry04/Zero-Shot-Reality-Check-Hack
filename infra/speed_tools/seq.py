"""Per-waypoint step accounting of successful reps: python seq.py out.json TASK [N]"""
import json
import sys

rows = json.load(open(sys.argv[1]))
rows = rows if isinstance(rows, list) else rows.get("rows", [])
task = sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
env = sys.argv[4] if len(sys.argv) > 4 else None
k = 0
for r in sorted(rows, key=lambda r: r.get("seed", 0)):
    if r.get("task") != task or (env is not None and r.get("env") != env):
        continue
    tm = r.get("timing") or {}
    seq = tm.get("seq", [])
    print(f"seed {r.get('seed')} {r.get('end_reason')} steps={r.get('steps')} planned_at={tm.get('planned_at')} "
          f"sum={sum(s[1] for s in seq)} n={len(seq)}")
    print("   " + " ".join(f"{s[0]}{s[1]}@{s[2]:.2f}{'o' if s[3] > 0.5 else 'c'}" for s in seq))
    k += 1
    if k >= n:
        break
