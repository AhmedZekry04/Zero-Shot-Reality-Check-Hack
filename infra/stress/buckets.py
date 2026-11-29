"""Fine-grained failure buckets from DIAG full logs (STRESS_FULL_LOG=1, ZS_DIAG=1). Evaluation only."""
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from analyze import category  # noqa: E402


def bucket(r):
    c = category(r)
    if c == "success":
        return None
    log = r.get("log", "")
    to = re.findall(r"waypoint_timeout target=(\[[^\]]*\]) palm=(\[[^\]]*\]) rot_err=([\d.]+)", log)
    steps = re.findall(r"probe (hover|release|carried_refine|after_tip_over)[^\n]*part=(\w+)", log)
    last = (steps[-1] if steps else ("-", "-"))
    detail = ""
    if c == "protective_stop":
        detail = f"stop={r.get('stop', {}).get('limit')} at step {r.get('stop', {}).get('step')} last_probe={last}"
    elif to:
        t, p, e = to[0]
        detail = f"timeout tgt={t} palm={p} rot_err={e} last_probe={last}"
    elif c in ("placement", "not_moved_or_dropped"):
        detail = f"goals={[(g['part'], g['met'], g['dxy_mm'], g['dz_mm']) for g in r.get('goals', [])]} last_probe={last}"
    else:
        detail = f"holds={r.get('holds')}"
    return c, detail


for path in sys.argv[1:]:
    for r in json.load(open(path)):
        b = bucket(r)
        if b:
            parts = {k: (v[0], round(v[3], 2)) for k, v in (r.get("scene") or {}).get("parts", {}).items()}
            print(f"{r['task'][:24]:24s} {r['seed']} {b[0]:14s} {parts} | {b[1][:260]}")
