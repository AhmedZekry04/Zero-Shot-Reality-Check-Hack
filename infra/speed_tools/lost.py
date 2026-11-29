"""Why did an arm lose seeds vs the base? python lost.py out.json TASK ARM_SUBSTR [BASE_SUBSTR]"""
import json
import sys

rows = json.load(open(sys.argv[1]))
task, arm = sys.argv[2], sys.argv[3]
base = sys.argv[4] if len(sys.argv) > 4 else None
rs = [r for r in rows if r.get("task") == task]
envs = sorted(set(r.get("env", "") for r in rs), key=len)
b_env = next(e for e in envs if (base in e if base else True))
a_env = next(e for e in envs if arm in e and e != b_env)
B = {r["seed"]: r for r in rs if r.get("env") == b_env}
A = {r["seed"]: r for r in rs if r.get("env") == a_env}
print("base:", b_env, "| arm:", a_env)
for s in sorted(A):
    if s in B and B[s].get("success") and not A[s].get("success"):
        a, b = A[s], B[s]
        sa = " ".join(f"{x[0]}{x[1]}@{x[2]:.2f}{'o' if x[3] > 0.5 else 'c'}" for x in (a.get("timing") or {}).get("seq", []))
        sb = " ".join(f"{x[0]}{x[1]}@{x[2]:.2f}{'o' if x[3] > 0.5 else 'c'}" for x in (b.get("timing") or {}).get("seq", []))
        print(f"\nseed {s}: arm {a.get('end_reason')} steps={a.get('steps')} holds={a.get('holds')} stop={a.get('stop')}")
        print("  goals:", [(g.get('part'), g.get('met'), g.get('dxy_mm'), g.get('dz_mm')) for g in a.get("goals", [])])
        print("  arm :", sa)
        print("  base:", sb, b.get("steps"))
        tail = [l for l in (a.get("log_tail") or "").splitlines() if "[assembly]" in l or "[zs]" in l][-4:]
        print("  tail:", tail)
