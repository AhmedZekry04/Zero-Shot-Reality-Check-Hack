"""Paired summary from warm_run [rep] log lines (works while a run is in progress): python logab.py run.log [...]"""
import re
import sys
from collections import defaultdict

pat = re.compile(r"^\[rep\] \d+/\d+ (\S+) (\d+) env=(\S*) (\S+) steps=(\d+) score=([\d.]+)")
by = defaultdict(dict)
arms, tasks = [], []
for f in sys.argv[1:]:
    for line in open(f):
        m = pat.match(line)
        if not m:
            continue
        t, s, e, end, st, sc = m.groups()
        e = e.rstrip(",")
        if e not in arms:
            arms.append(e)
        if t not in tasks:
            tasks.append(t)
        by[(e, t)][int(s)] = (end == "success", int(st), float(sc), end)
base = arms[0]
tot = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
print(f"{'task':26s} {'arm':40s} {'done':>7s} {'pts':>6s} {'steps':>6s} | paired vs base: {'n':>3s} {'dSt':>6s} {'dPts':>6s} lost gained")
for t in sorted(tasks):
    for e in arms:
        rs, b = by[(e, t)], by[(base, t)]
        if not rs:
            continue
        common = [s for s in rs if s in b]
        done = sum(v[0] for v in rs.values())
        st = [v[1] for v in rs.values() if v[0]]
        paired = [rs[s][1] - b[s][1] for s in common if rs[s][0] and b[s][0]]
        dp = sum(rs[s][2] - b[s][2] for s in common) / max(1, len(common))
        lost = sorted(s for s in common if b[s][0] and not rs[s][0])
        gained = sorted(s for s in common if rs[s][0] and not b[s][0])
        tot[e][0] += sum(rs[s][0] for s in common)
        tot[e][1] += len(common)
        tot[e][2] += sum(rs[s][2] for s in common)
        tot[e][3] += sum(b[s][2] for s in common)
        tot[e][4] += len(common)
        print(f"{t:26s} {e[:40]:40s} {done:3d}/{len(rs):<3d} {sum(v[2] for v in rs.values()) / len(rs):6.1f} "
              f"{sum(st) / max(1, len(st)):6.0f} | {len(common):3d} {sum(paired) / max(1, len(paired)):6.1f} {dp:6.2f} "
              f"{lost} {gained}")
print()
for e in arms:
    d, n, p, pb, k = tot[e]
    print(f"{e[:70]:70s} done {d}/{n}  mean pts {p / max(1, k):.2f}  (base on same reps {pb / max(1, k):.2f})")
