"""Run harness repetitions on the warm pool (infra/warm_e2e.py, deployed with `modal deploy`).

    python infra/warm_run.py --tasks h_nut_pocket,bolt_to_tray --seeds 9000-9015 --weights perc/final2/weights \\
        [--env ";ZS_X=1"] [--alt-code DIR] --out out.json

The policy under test is this checkout's policy/ and infra/mock_tasks/ (or --code DIR). Arms are separated by ';'
and K=V pairs by ','. An arm containing RC_CODE=alt runs --alt-code DIR's policy instead (version arms, same pool).
Prints one "[rep] k/N ..." line per finished repetition and a summary table; writes the rows as JSON like claude_e2e.
"""
import argparse
import os
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time
from collections import defaultdict

import modal


def pack(root, tasks_root=None):
    """policy/ from `root`; infra/mock_tasks/ from `tasks_root` (default `root`), so version arms share task files."""
    root = pathlib.Path(root)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for sub, base in (("policy", root), ("infra/mock_tasks", pathlib.Path(tasks_root or root)),
                          ("infra/stress_tasks", pathlib.Path(tasks_root or root))):
            if (base / sub).is_dir():
                tar.add(base / sub, arcname=sub,
                        filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    data = buf.getvalue()
    return hashlib.sha256(data).hexdigest(), data


def seeds(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="9000-9003")
    ap.add_argument("--weights", default="perc/final2/weights")
    ap.add_argument("--entry", default="policy.assembly:Policy")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--env", default="")
    ap.add_argument("--code", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--alt-code", default="")
    ap.add_argument("--alt-weights", default="")  # weights for RC_CODE=alt arms (default: --weights)
    ap.add_argument("--out", default="")
    ap.add_argument("--app", default=os.environ.get("RC_WARM_APP", "zs-warm"), help="warm pool app (zs-warm, zs-warm2)")
    ap.add_argument("--detach", default="", help="run in the cloud as results/<NAME>.json on the volume; exit at once")
    a = ap.parse_args()

    store = modal.Dict.from_name("zs-warm-code", create_if_missing=True)
    digest, data = pack(a.code)
    store[digest] = data
    alt = None
    if a.alt_code:
        alt, alt_data = pack(a.alt_code, tasks_root=a.code)
        store[alt] = alt_data
    envs = a.env.split(";") if a.env else [""]
    jobs = []
    for e in envs:
        is_alt = bool(alt and "RC_CODE=alt" in e.split(","))
        use, w = (alt, a.alt_weights or a.weights) if is_alt else (digest, a.weights)
        jobs += [(use, t, s, a.entry, w, a.max_steps, e) for t in a.tasks.split(",") for s in seeds(a.seeds)]
    if a.detach:  # cloud-side sweep: survives the laptop being switched off
        call = modal.Function.from_name(a.app, "orchestrate").spawn(a.detach, jobs)
        print(f"[warm] detached {len(jobs)} reps as results/{a.detach}.json (call {call.object_id})", flush=True)
        return 0
    runner = modal.Cls.from_name(a.app, "Runner")()
    t0, rows = time.time(), []
    print(f"[warm] code {digest[:10]}" + (f", alt {alt[:10]}" if alt else "") + f", {len(jobs)} reps", flush=True)
    for r in runner.rep.starmap(jobs, return_exceptions=True, order_outputs=False):
        rows.append(r if isinstance(r, dict) else {"task": "?", "end_reason": "infra_error", "error": repr(r)[:300]})
        r = rows[-1]
        err = f" ERR {str(r.get('error', ''))[:160]}" if r.get("error") else ""
        print(f"[rep] {len(rows)}/{len(jobs)} {r.get('task')} {r.get('seed')} env={str(r.get('env', ''))[:40]} "
              f"{r.get('end_reason')} steps={r.get('steps')} score={float(r.get('score', 0) or 0):.1f}{err}", flush=True)
    by = defaultdict(list)
    for r in rows:
        by[(r.get("env", ""), r.get("task"))].append(r)
    print(f"\n{'arm':30s} {'task':30s} {'done':>6s} {'pts':>6s} {'steps':>6s} {'Q':>5s}  ({time.time() - t0:.0f} s)")
    for (e, t), rs in sorted(by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        ok = [r for r in rs if r.get("success")]
        q = [r["quality"] for r in ok if r.get("quality") is not None]
        print(f"{(e or 'base')[:30]:30s} {str(t):30s} {len(ok):2d}/{len(rs):<3d} {sum(r.get('score', 0) for r in rs)/len(rs):6.1f} "
              f"{sum(r['steps'] for r in ok)/max(len(ok), 1):6.0f} {(sum(q)/len(q) if q else 0):5.2f}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
