"""Run claude_e2e._run_rep locally inside the judged image. argv: jobs.json out.json (jobs: [[task, seed, env], ...])."""
import json
import sys
import time

sys.path[:0] = ["/runner/stub", "/submission/infra", "/opt/rc-eval", "/submission"]
import claude_e2e as base  # noqa: E402

jobs = json.load(open(sys.argv[1]))
out, rows, t0 = sys.argv[2], [], time.time()
for i, (task, seed, env) in enumerate(jobs, 1):
    try:
        r = base._run_rep(task, int(seed), "policy.assembly:Policy", "perc/final2/weights", 1200, env)
    except Exception as exc:  # noqa: BLE001
        r = {"task": task, "seed": seed, "env": env, "end_reason": "infra_error", "error": repr(exc)[:300]}
    rows.append(r)
    json.dump(rows, open(out, "w"))
    print(f"[rep] {i}/{len(jobs)} {task} {seed} env={env[:40]} {r.get('end_reason')} steps={r.get('steps')} "
          f"score={float(r.get('score', 0) or 0):.1f} t={time.time() - t0:.0f}s" + (f" ERR {r.get('error', '')[:120]}" if r.get('error') else ""), flush=True)
