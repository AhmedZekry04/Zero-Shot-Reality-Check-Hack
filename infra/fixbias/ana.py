"""Closed-loop A/B summary: per arm x task completions, score, Q, steps; per arm x seat final part offset (fixture
frame) and fixture-estimate seat error from '[diag] probe fixture' lines. usage: ana.py rows.json [rows.json ...]"""
import json, sys, re, math, collections
import numpy as np

SEATS = {"bore_m16": (0.0072, 0.0035), "bore_m24": (0.0072, 0.086), "bore_m30": (0.0072, -0.0825),
         "hex_m24": (0.07735, -0.0825), "hex_m30": (0.07735, 0.0775), "hex_m36": (0.07735, -0.005), "tray": (-0.0735, 0)}


def R(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


rows = []
for f in sys.argv[1:]:
    rows += json.load(open(f))
arm = lambda r: re.sub(r"ZS_DIAG=1,?", "", r.get("env", "")) or "base"
by = collections.defaultdict(list)
for r in rows:
    by[(arm(r), r.get("task"))].append(r)
print(f"{'arm':40s} {'task':24s} done  score  steps     Q")
tot = collections.defaultdict(lambda: [0, 0, 0.0])
for (a, t), rs in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    ok = [r for r in rs if r.get("success")]
    q = [r["quality"] for r in ok if r.get("quality") is not None]
    print(f"{a[:40]:40s} {t:24s} {len(ok):2d}/{len(rs):<3d} {np.mean([r.get('score', 0) or 0 for r in rs]):6.1f} "
          f"{np.mean([r['steps'] for r in ok]) if ok else 0:6.0f} {np.mean(q) if q else 0:5.3f}")
    tot[a][0] += len(ok); tot[a][1] += len(rs); tot[a][2] += sum(r.get("score", 0) or 0 for r in rs)
for a, (k, n, s) in tot.items():
    print(f"TOTAL {a:40s} {k}/{n} mean score {s / max(n, 1):.2f}")
print("\nfinal part offset vs seat (fixture frame, mm), all reps with a measured goal")
off = collections.defaultdict(list)
est = collections.defaultdict(list)
for r in rows:
    for g in r.get("goals") or []:
        if g.get("dxy_fix_mm") is not None:
            off[(arm(r), g.get("part"), g.get("seat"))].append(g["dxy_fix_mm"] + [g.get("dxy_mm") or 0])
    for p in r.get("probes") or []:
        m = re.search(r"probe fixture part=(\S+) seat=(\S+) est=\[([^\]]+)\]", p.get("line", ""))
        if not m or not p.get("fixture_gt") or m.group(2) not in SEATS:
            continue
        e = np.array([float(v) for v in m.group(3).split(",")]); gt = np.array(p["fixture_gt"]); loc = np.array(SEATS[m.group(2)])
        se = R(gt[2]).T @ ((e[:2] + R(e[2]) @ loc) - (gt[:2] + R(gt[2]) @ loc)) * 1000
        est[(arm(r), m.group(2))].append(se)
for k, v in sorted(off.items(), key=lambda kv: (kv[0][2] or "", kv[0][1] or "", kv[0][0])):
    v = np.array(v, float)
    print(f"{k[0][:40]:40s} {str(k[1]):8s} {str(k[2]):9s} n={len(v):3d} mean=({v[:,0].mean():+.2f},{v[:,1].mean():+.2f}) "
          f"sd=({v[:,0].std():.2f},{v[:,1].std():.2f}) |dxy|={v[:,2].mean():.2f} median|dxy|={np.median(v[:,2]):.2f}")
print("\nfixture estimate at the probe -> seat error (fixture frame, mm)")
for k, v in sorted(est.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    v = np.array(v)
    print(f"{k[0][:40]:40s} {k[1]:9s} n={len(v):3d} mean=({v[:,0].mean():+.2f},{v[:,1].mean():+.2f}) "
          f"sd=({v[:,0].std():.2f},{v[:,1].std():.2f}) |e|={np.hypot(v[:,0], v[:,1]).mean():.2f}")
