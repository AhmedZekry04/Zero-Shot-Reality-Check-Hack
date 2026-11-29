"""Fixture estimate error per rep from the policy's `[zs] fixture side=... wrist=...` line vs the harness's ground truth."""
import json
import math
import re
import sys

for path in sys.argv[1:]:
    rows = json.load(open(path))
    stats = {"side": [], "wrist": []}
    for r in rows:
        gt = (r.get("scene") or {}).get("fixture")
        line = next((l for l in r.get("zs", []) if l.startswith("[zs] fixture")), None)
        if not gt or not line:
            continue
        for key in ("side", "wrist"):
            m = re.search(key + r"=(None|\[[^\]]*\])", line)
            v = None if m is None or m.group(1) == "None" else json.loads(m.group(1))
            e = None if v is None else (1000 * math.hypot(v[0] - gt[0], v[1] - gt[1]), math.degrees(v[2] - gt[2]))
            stats[key].append((r["task"], r["seed"], r.get("success"), e))
    for key, vals in stats.items():
        none = sum(v[3] is None for v in vals)
        bad = [v for v in vals if v[3] is None or v[3][0] > 8 or abs(v[3][1]) > 3]
        errs = sorted(v[3][0] for v in vals if v[3] is not None)
        print(path.split("/")[-1], key, len(vals), "None", none, "bad(>8mm|3deg)", len(bad),
              "median_mm", round(errs[len(errs) // 2], 1) if errs else None,
              "bad&failed", sum(1 for v in bad if not v[2]))
