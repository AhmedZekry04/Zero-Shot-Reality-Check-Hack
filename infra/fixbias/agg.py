import json, sys, glob, collections, os
import numpy as np
rows = []
seen = set()
for f in sys.argv[1:]:
    for line in open(f):
        try: r = json.loads(line)
        except Exception: continue
        if "skip" in r: continue
        key = (r.get("task"), r.get("seed"), r.get("seat"), r.get("profile"))
        if key in seen: continue
        seen.add(key); rows.append(r)
by = collections.defaultdict(list)
for r in rows:
    for k, v in r.items():
        if isinstance(v, list) and len(v) == 3:
            by[("all", k)].append(v); by[(r["seat"], k)].append(v); by[(str(r.get("profile")), k)].append(v)
print("n rows", len(rows))
for (s, k), v in sorted(by.items()):
    if s != "all" and os.environ.get("AGG_KEYS") and not any(x in k for x in os.environ["AGG_KEYS"].split(",")): continue
    v = np.array(v)
    print(f"{s:9s} {k:24s} n={len(v):3d} mean x,y={v[:,0].mean():+.2f},{v[:,1].mean():+.2f} sd={v[:,0].std():.2f},{v[:,1].std():.2f} yaw={v[:,2].mean():+.3f} |e|={np.hypot(v[:,0],v[:,1]).mean():.2f}")
