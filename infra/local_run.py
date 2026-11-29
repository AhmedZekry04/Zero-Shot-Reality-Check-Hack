"""Run claude_e2e repetitions locally in the judged policy image (docker, local GPU), N worker processes.

    python infra/local_run.py --tasks h_bolt_hole --seeds 9400-9403 --env ";ZS_X=1" --jobs 4 --out out.json

Host side: starts one container (ghcr.io/lucasucal/rc-policy@sha256:3579...) with this checkout at /submission, the
practice engine at /opt/rc-eval/rc_engine and --weights-dir at /artifacts/<weights>, and re-runs itself inside with
--inner. Inner side: a process pool calls claude_e2e._run_rep (the exact Modal harness logic) per (arm, task, seed).
Writes <out>.part every 10 reps and <out> at the end. Evaluation only; judging never imports this file.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
REPO = pathlib.Path(__file__).resolve().parents[1]


def seeds(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class _Stub:  # stands in for `modal` so claude_e2e imports without it
    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return self


def _work(job):
    sys.modules.setdefault("modal", _Stub())
    sys.path[:0] = ["/submission/infra"]
    import claude_e2e
    task, seed, weights, max_steps, env = job
    try:
        return claude_e2e._run_rep(task, seed, "policy.assembly:Policy", weights, max_steps, env)
    except Exception as exc:  # noqa: BLE001
        return {"task": task, "seed": seed, "env": env, "end_reason": "infra_error", "error": repr(exc)[:300]}


def one(a):
    """A single repetition in its own process (a crashed renderer/driver then costs one rep, not the pool).
    The job comes from a file: other sessions' `pkill -f <task or weights path>` must not match these command lines."""
    job = json.loads(pathlib.Path(a.one).read_text())
    r = _work(tuple(job))
    pathlib.Path(a.result).write_text(json.dumps(r))


def serve(a):
    """Persistent worker: claim queued jobs (atomic rename into this worker's run dir) and run them in one process,
    at most --per-proc of them (torch/EGL start-up is paid once; memory creep is bounded)."""
    root = pathlib.Path(a.serve)
    run = root / f"run_{a.slot}"
    run.mkdir(exist_ok=True)
    for _ in range(a.per_proc):
        claimed = None
        for f in sorted((root / "q").glob("*.job"), key=lambda p: int(p.stem)):
            try:
                os.rename(f, run / f.name)
                claimed = run / f.name
                break
            except OSError:
                continue
        if claimed is None:
            return
        r = _work(tuple(json.loads(claimed.read_text())))
        (root / "res" / f"{claimed.stem}.json").write_text(json.dumps(r))
        claimed.unlink()


def inner(a):
    import tempfile
    import threading
    jobs = [(t, s, a.weights, a.max_steps, e) for s in seeds(a.seeds) for t in a.tasks.split(",")
            for e in (a.env.split(";") if a.env else [""])]  # arms interleaved: paired results arrive together
    rows, t0 = [], time.time()
    print(f"[local] {len(jobs)} reps, {a.jobs} workers", flush=True)
    root = pathlib.Path(tempfile.mkdtemp(prefix="lr_", dir="/tmp"))
    for sub in ("q", "res"):
        (root / sub).mkdir()
    for i, job in enumerate(jobs):
        (root / "q" / f"{i}.job").write_text(json.dumps(job))

    def slot(k):
        while any((root / "q").glob("*.job")):
            try:
                subprocess.run([sys.executable, "/submission/infra/local_run.py", "--tasks", "x", "--serve", str(root),
                                "--slot", str(k), "--per-proc", str(a.per_proc)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=900 * a.per_proc)
            except subprocess.TimeoutExpired:
                pass
            for left in (root / f"run_{k}").glob("*.job"):  # claimed but unfinished: the process died
                task, seed, _, _, env = json.loads(left.read_text())
                (root / "res" / f"{left.stem}.json").write_text(json.dumps(
                    {"task": task, "seed": seed, "env": env, "end_reason": "infra_error", "error": "worker died"}))
                left.unlink()

    threads = [threading.Thread(target=slot, args=(k,), daemon=True) for k in range(a.jobs)]
    for t in threads:
        t.start()
    seen = set()
    while len(seen) < len(jobs):
        for f in (root / "res").glob("*.json"):
            if f.name in seen:
                continue
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue  # still being written
            seen.add(f.name)
            rows.append(r)
            print(f"[rep] {len(rows)}/{len(jobs)} {r.get('task')} {r.get('seed')} env={str(r.get('env', ''))[:60]} "
                  f"{r.get('end_reason')} steps={r.get('steps')} score={float(r.get('score', 0) or 0):.1f} "
                  f"wall={r.get('wall_s')} {r.get('error', '')}", flush=True)
            if a.out and len(rows) % 10 == 0:
                pathlib.Path(a.out + ".part").write_text(json.dumps(rows))
        if not any(t.is_alive() for t in threads) and len(seen) < len(jobs):
            time.sleep(2)
            if len(list((root / "res").glob("*.json"))) == len(seen):
                break
        time.sleep(2)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows))
    print(f"[local] done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="9400-9403")
    ap.add_argument("--weights", default="perc/final2/weights")
    ap.add_argument("--weights-dir", default="/home/user/reality-check/work/reliab_weights/weights")
    ap.add_argument("--engine", default="/home/user/reality-check/reality-check-practice/engine/rc_engine")
    ap.add_argument("--env", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--one", default="")
    ap.add_argument("--result", default="")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--serve", default="")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--per-proc", type=int, default=6)
    ap.add_argument("--code", default=str(REPO))  # policy/ + infra/ (mock tasks) under test
    ap.add_argument("--alt-code", default="")  # policy/ for arms containing RC_CODE=alt
    a = ap.parse_args()
    if a.one:
        return one(a)
    if a.serve:
        return serve(a)
    if a.inner:
        if a.cfg:
            for k, v in json.loads(pathlib.Path(a.cfg).read_text()).items():
                setattr(a, k, v)
        return inner(a)
    out = pathlib.Path(a.out).resolve() if a.out else None
    # snapshot the code under test: the bind mount is live, so later edits would leak into a running sweep
    import shutil
    snap = (out.parent if out else pathlib.Path("/tmp")) / f".snap_{a.name or os.getpid()}"
    shutil.rmtree(snap, ignore_errors=True)
    code = pathlib.Path(a.code).resolve()
    for sub in ("policy", "infra"):
        shutil.copytree(code / sub, snap / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "perc"))
    for f in ("local_run.py", "claude_e2e.py"):  # this runner + harness, whatever --code holds
        shutil.copy(REPO / "infra" / f, snap / "infra" / f)
    alt_mount = []
    if a.alt_code:  # RC_CODE=alt arms import the policy from here (task files come from --code)
        alt = snap.parent / f".snapalt_{a.name or os.getpid()}"
        shutil.rmtree(alt, ignore_errors=True)
        shutil.copytree(pathlib.Path(a.alt_code) / "policy", alt / "policy",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        alt_mount = ["-v", f"{alt}:/alt:ro"]
    cmd = ["docker", "run", *(["-d"] if a.detach else ["--rm"]), "--gpus", "all", "--entrypoint", "python",
           *(["--name", a.name] if a.name else []),
           "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "MUJOCO_GL=egl", "-e", "OPENBLAS_NUM_THREADS=1",
           "-e", "OMP_NUM_THREADS=2", "-e", "PYTHONPATH=/submission:/opt/rc-eval",
           "-v", f"{snap}:/submission:ro", "-v", f"{a.engine}:/opt/rc-eval/rc_engine:ro",
           "-v", f"{a.weights_dir}:/artifacts/{a.weights}:ro", *alt_mount]
    if out:
        cmd += ["-v", f"{out.parent}:/out"]
    cfg = {"tasks": a.tasks, "seeds": a.seeds, "weights": a.weights, "env": a.env, "jobs": a.jobs, "per_proc": a.per_proc,
           "max_steps": a.max_steps, "out": f"/out/{out.name}" if out else ""}
    cfg_path = (out.parent if out else pathlib.Path("/tmp")) / f".lr_{a.name or os.getpid()}.cfg"
    cfg_path.write_text(json.dumps(cfg))
    cmd += [IMAGE, "/submission/infra/local_run.py", "--tasks", "x", "--inner", "--cfg", f"/out/{cfg_path.name}"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
