"""Fast end-to-end evaluation of a policy class against the official a4979fc engine, in parallel on Modal.

Each repetition runs in its own GPU container: the pinned judged policy image + the participant-pack engine
(rendering with EGL, protective stops enforced as in judging) + this repo. The policy is called in-process with
the exact /act envelope the runner builds, so the engine's own scorer (engine-v2) produces the points.
It is a fast iteration loop, not a replacement for the official practice runner.

    modal run infra/claude_e2e.py --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 9000-9015 \
        --entry policy.assembly:Policy --weights perception-v1/a4979fc-scenes-kp-r3-recall/weights --out out.json

Not part of the policy: judging never imports this file.
"""
from __future__ import annotations

import json
import pathlib
import hashlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
ENGINE = pathlib.Path(__import__("os").environ.get("RC_ENGINE_DIR", "/home/user/reality-check/reality-check-practice/engine"))  # pack a4979fc
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"

# Same base layers as infra/modal_eval.py so Modal reuses the cached 12 GB import. `ENTRYPOINT []` matters: the
# judged image's own entrypoint starts the policy server, which otherwise hijacks Modal's container start.
image = (
    modal.Image.from_registry(POLICY_IMAGE)
    .dockerfile_commands("ENTRYPOINT []")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl",
          "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2",
          "PYTHONPATH": "/submission:/opt/rc-eval"})
    .add_local_dir(ENGINE / "rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(REPO, "/submission", ignore=[".git", "**/__pycache__", "weights", "*.zip", ".venv", "runs"])
)
import os as _os
_GPUS = ["L4"]
# One GPU type per sweep: perc_net runs bf16 on compute capability >= 8 and fp32 on T4, and EGL rendering differs by GPU,
# so mixed types make identical code score differently between runs.
if _os.environ.get("RC_E2E_GPU"):
    _GPUS = _os.environ["RC_E2E_GPU"].split(",")
if _GPUS == ["cpu"]:  # GPU pool starved: software rendering + fp32 detector on CPU containers
    _GPUS = None
    image = image.env({"MUJOCO_GL": _os.environ.get("RC_E2E_GL", "egl"), "OMP_NUM_THREADS": "4"})
app = modal.App(_os.environ.get("RC_E2E_APP", "claude-e2e"), image=image)  # other agents prefix their runs
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@app.function(gpu=_GPUS, cpu=None if _GPUS else 4.0, memory=None if _GPUS else 8192,
              volumes={"/artifacts": artifacts}, timeout=1800 if _GPUS else 3600,
              max_containers=min(12, int(_os.environ.get("RC_E2E_MAX", "12"))))
def run_rep(task: str, seed: int, entry: str, weights: str, max_steps: int = 1200, env: str = "") -> dict:
    return evaluate_rep(task, seed, entry, weights, max_steps, env)


def evaluate_rep(task, seed, entry, weights, max_steps=1200, env=""):
    import contextlib
    import importlib
    import io
    import os
    import re
    import sys
    import time
    import traceback

    sys.path[:0] = ["/opt/rc-eval", "/submission"]
    # Containers are reused across inputs: drop the policy package so module-level switches (read at import) follow
    # this repetition's env, not the arm the container ran first.
    for name in [m for m in sys.modules if m == "policy" or m.startswith("policy.")]:
        del sys.modules[name]
    for key in [k for k in os.environ if k.startswith("ZS_")]:  # and the previous arm's switches
        del os.environ[key]
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}" if weights else "/tmp/none"
    if weights.startswith("v171/"):
        src = pathlib.Path("/submission")
        digest = hashlib.sha256()
        for file in sorted((src / "policy").rglob("*.py")):
            source = file.read_bytes().replace(b"\r\n", b"\n")
            digest.update(file.relative_to(src).as_posix().encode() + b"\0" + hashlib.sha256(source).digest())
        if digest.hexdigest() not in {
                "4041aa582905f340917c0dd9c6c47c09ffea2908d7aa6f7dfe190c81b757a1ae",  # pure c228b47
                "5a59dc0a91ddeaf1d7a01129dbde83cab9495ff1c0dedc6953483a0f0236b94f",  # optional release patch
        }:
            raise ValueError("v171 weights require the c228b47 policy tree (optionally with v171-direct-bore.patch)")
        for filename in ("perc/perc.safetensors", "perc_held/perc.safetensors", "perc_held2/perc.safetensors",
                         "pose.safetensors", "bench_calibration.safetensors"):
            if not pathlib.Path(os.environ["RC_WEIGHTS_DIR"], filename).is_file():
                raise FileNotFoundError(f"{weights}/{filename}")
    for kv in filter(None, env.split(",")):  # policy switches for A/B runs, e.g. ZS_SURVEY=0
        k, _, v = kv.partition("=")
        os.environ[k] = v
    os.makedirs("/scratch/tmp", exist_ok=True)
    from rc_engine.episode import EpisodeManager
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    catalog = builtin_catalog()
    mock_dir = "/submission/infra/mock_tasks"
    if os.path.isdir(mock_dir):
        try:
            load_packs(mock_dir, catalog)
        except Exception as exc:  # public tasks still run
            print(f"[harness] mock pack not loaded: {exc}", file=sys.stderr)
    out = {"task": task, "seed": seed, "entry": entry, "env": env, "weights": weights, "max_steps": max_steps}
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    log = io.StringIO()
    t0 = time.time()
    try:
        perc_log, live = [], {}
        if os.environ.get("RC_E2E_PERCLOG") == "1":  # evaluation only: every perception call vs ground truth
            import numpy as _np0
            import policy.perc_net as _pn

            def _truth():
                env, rows = live["mgr"].env, []
                for name in [tp.name for tp in env.task.parts] + list(getattr(env, "active_clutter", ())):
                    part = env._parts[name].part
                    pos, rot = env.part_pose(name)
                    row = {"name": name, "sku": part.part_id, "pos": _np0.round(pos, 4).tolist(),
                           "axis_z": round(float(abs(rot[2, 0 if part.shape == "bolt" else 2])), 3)}
                    if part.shape == "bolt":
                        ends = _bolt_ends(env, name)
                        if ends:
                            row["tip"], row["head"] = ends
                            row["pos"] = (0.5 * (_np0.array(ends[0]) + _np0.array(ends[1]))).round(4).tolist()
                    rows.append(row)
                return rows

            def _wrap(fn, kind):
                def inner(*a, **k):
                    res = fn(*a, **k)
                    try:
                        rec = {"kind": kind, "step": live["mgr"].env.step_count, "truth": _truth()}
                        if kind == "inventory":
                            rec["det"] = [{"sku": d.sku, "pose": d.pose, "pos": _np0.round(d.position, 4).tolist(),
                                           "score": round(float(d.score), 3)} for d in res]
                        elif res is None:
                            rec["det"] = None
                        elif isinstance(res, dict):
                            rec["det"] = {k: _np0.round(_np0.asarray(v, float), 4).tolist()
                                          for k, v in res.items() if k in ("tip", "head", "centre", "seat")}
                            rec["sku"] = res.get("sku")
                        else:
                            rec["det"] = {"tip": _np0.round(res[0], 4).tolist(), "head": _np0.round(res[1], 4).tolist(),
                                          "scores": _np0.round(_np0.asarray(res[2], float), 3).tolist()}
                        if len(perc_log) < 400:
                            perc_log.append(rec)
                    except Exception as exc:  # never break the episode
                        perc_log.append({"kind": kind, "err": repr(exc)[:160]})
                    return res
                return inner
            _pn.inventory = _wrap(_pn.inventory, "inventory")
            _pn.held_points = _wrap(_pn.held_points, "held_bolt")
            import policy.fixture_pose as _fp

            def _fix_wrap(fn):
                def inner(*a, **k):
                    res = fn(*a, **k)
                    try:
                        est = res[0] if k.get("with_cost") else res
                        fx = live["mgr"].env.fixture_pose
                        perc_log.append({"kind": "fixture", "step": live["mgr"].env.step_count,
                                         "est": _np0.round(_np0.asarray(est, float), 5).tolist(),
                                         "true": [round(float(fx.x), 5), round(float(fx.y), 5), round(float(fx.yaw), 5)],
                                         "views": list(k.get("views", (0, 2))), "prior": k.get("prior") is not None})
                        dump = _os.environ.get("RC_E2E_FIXDUMP")
                        if dump:
                            import gzip
                            import pickle
                            d = pathlib.Path("/artifacts") / dump
                            d.mkdir(parents=True, exist_ok=True)
                            name = f"{task}_{seed}_{live['mgr'].env.step_count}_{len(perc_log)}.pkl.gz"
                            with gzip.open(d / name, "wb", compresslevel=1) as fh:
                                pickle.dump({"args": a, "kwargs": k, "true": perc_log[-1]["true"], "est": perc_log[-1]["est"],
                                             "task": task, "seed": seed}, fh)
                    except Exception as exc:  # noqa: BLE001
                        perc_log.append({"kind": "fixture", "err": repr(exc)[:160]})
                    return res
                return inner
            _fp.estimate_fixture = _fix_wrap(_fp.estimate_fixture)
            if "policy.scene_perception" in sys.modules:
                sys.modules["policy.scene_perception"].estimate_fixture = _fp.estimate_fixture
        module, attr = entry.split(":")
        policy = getattr(importlib.import_module(module), attr)()
        with contextlib.redirect_stdout(log):
            tl = time.time()
            policy.load()
            out["load_s"] = round(time.time() - tl, 2)
            if weights.startswith("v171/"):
                from policy import assembly
                if os.environ.get("ZS_DIRECT_BOLT_PARTIAL") == "1" and not getattr(assembly, "DIRECT_BOLT_PARTIAL", False):
                    raise RuntimeError("direct-bore experiment patch is not installed")
                if (not assembly.PERC or not assembly.PERC_HELD or "load failed" in log.getvalue()
                        or "model unavailable" in log.getvalue()):
                    raise RuntimeError("v17.1 perception fallback during load: " + log.getvalue()[-500:])
        mgr = EpisodeManager({task: catalog.make(task)}, jpeg_quality=90)
        live["mgr"] = mgr
        payload = mgr.reset({"task_id": task, "seed": seed, "max_steps": max_steps})
        eid, obs, result = payload["episode_id"], payload["observation"], payload
        out["instruction"] = obs.get("instruction")
        act_s, calls, step = 0.0, 0, 0
        probes, seen, trace = [], 0, []
        import numpy as _np

        def _bolt_ends(env, name):  # ground truth (evaluation only): tip and head-top points of a bolt body
            pos, rot = env.part_pose(name)
            m, b = env.model, env.part_body[name]
            xs = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0 and m.geom_type[g] == 7:
                    mid = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    q = _np.zeros(9)
                    import mujoco as _mj
                    _mj.mju_quat2Mat(q, m.geom_quat[g])
                    xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
            if not xs:
                return None
            v = _np.concatenate(xs)
            lo, hi = v[:, 0].min(), v[:, 0].max()
            return (pos + rot @ _np.array([lo, 0, 0])).round(4).tolist(), (pos + rot @ _np.array([hi, 0, 0])).round(4).tolist()
        while not result.get("done"):
            envelope = {**obs, "episode_id": eid, "step": step}
            ta = time.time()
            with contextlib.redirect_stdout(log):
                action = policy.act(envelope)
            act_s += time.time() - ta
            text_now = log.getvalue()
            for line in text_now[seen:].splitlines():
                if line.startswith("[diag] probe"):
                    rec = {"step": step, "line": line[:300]}
                    try:
                        env = mgr.env
                        for tp in env.task.parts:
                            if tp.part.shape == "bolt":
                                rec[tp.name] = _bolt_ends(env, tp.name)
                            else:
                                rec["pos_" + tp.name] = env.part_pose(tp.name)[0].round(4).tolist()
                    except Exception as exc:
                        rec["err"] = repr(exc)[:120]
                    probes.append(rec)
            seen = len(text_now)
            calls += 1
            if act_s > 90.0:
                out["end_reason"] = "act_budget_exceeded"
                break
            result = mgr.step({"episode_id": eid, "step": step, "action": action})
            step = mgr.env.step_count
            obs = result.get("observation", obs)
            if _os.environ.get("RC_E2E_TRACE") and step % int(_os.environ["RC_E2E_TRACE"]) == 0:
                try:
                    env = mgr.env
                    import numpy as _npt
                    g = _npt.asarray(obs["proprio"].get("gripper", [_npt.nan]), float).ravel()
                    rec = {"step": step, "grip": round(float(g[0]), 3)}
                    try:
                        from policy.assembly import palm_kinematics as _pk
                        rec["palm"] = [round(float(v), 4) for v in _pk(obs["proprio"]["joint_pos"])[0]]
                    except Exception:  # noqa: BLE001
                        pass
                    for tp in env.task.parts:
                        pos, rot = env.part_pose(tp.name)
                        rec[tp.name] = [round(float(v), 4) for v in pos] + [round(float(abs(rot[2, 0 if tp.part.shape == "bolt" else 2])), 3)]
                    trace.append(rec)
                except Exception as exc:  # noqa: BLE001
                    trace.append({"step": step, "err": repr(exc)[:120]})
        info = result.get("info") or {}
        try:  # ground-truth placement diagnostics (evaluation only)
            env, goals = mgr.env, []
            for g in env.task.goals:
                seat_pos, _ = env.seated_pose(g)
                pos, _ = env.part_pose(g.part)
                goals.append({"part": g.part, "seat": g.seat or f"on:{g.on}", "met": bool(env._goal_ok(g)),
                              "dxy_mm": round(1000 * float(((pos[:2] - seat_pos[:2]) ** 2).sum() ** 0.5), 1),
                              "dz_mm": round(1000 * float(pos[2] - seat_pos[2]), 1),
                              "dxy_signed_mm": [round(1000 * float(v), 2) for v in (pos[:2] - seat_pos[:2])]})
            out["goals"] = goals
        except Exception as exc:
            out["goals_error"] = repr(exc)[:200]
        out["probes"] = probes[:60]
        out["trace"] = trace
        if perc_log:
            out["perc_log"] = perc_log
        out["quality"], out["quality_limit"] = result.get("quality"), result.get("quality_limit")
        out.update(success=bool(result.get("success")), score=float(result.get("score", 0.0)), steps=step,
                   act_s=round(act_s, 2), calls=calls)
        out["safety_peaks"] = info.get("safety_peaks")
        if "protective_stop" in info:
            out["end_reason"] = "protective_stop"
            out["stop"] = info["protective_stop"]
        out.setdefault("end_reason", "success" if out["success"] else ("step_limit" if step >= max_steps else "done"))
    except Exception as exc:  # report, never crash the sweep
        out.update(success=False, score=0.0, end_reason="policy_error", error=f"{type(exc).__name__}: {exc}",
                   trace=traceback.format_exc()[-1500:])
    text = log.getvalue()
    out["holds"] = sorted(set(re.findall(r"(?:hold|step_failed)=([a-z_]+)", text)))
    out["log_tail"] = text[-1200:]
    out["diag"] = [l for l in text.splitlines() if l.startswith("[diag]")][:150]
    try:  # in-process: read the planner's per-waypoint step accounting directly (successes end mid-plan)
        planner = getattr(policy, "planner", None)
        out["timing"] = dict(getattr(planner, "timing", {}) or {}, planned_at=getattr(planner, "planned_at", None))
    except Exception:
        out["timing"] = None
    out["wall_s"] = round(time.time() - t0, 1)
    if _os.environ.get("RC_E2E_FIXDUMP"):
        try:
            artifacts.commit()
        except Exception:  # noqa: BLE001
            pass
    return out


def _seeds(spec: str) -> list[int]:
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    return seeds


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "9000-9003",
         entry: str = "policy.assembly:Policy", weights: str = "perception-v1/a4979fc-scenes-kp-r3-recall/weights",
         max_steps: int = 1200, out: str = "", env: str = "", candidate: str = ""):
    if candidate:
        from collections import Counter
        if not out or pathlib.Path(out).exists():
            raise ValueError("supply a new output file for this comparison")
        envs = env.split(";")
        jobs = [(t, s, entry, arm, max_steps, e) for s in _seeds(seeds) for t in tasks.split(",")
                for e in envs for arm in (weights, candidate)]
        if weights == candidate or len(set(jobs)) != len(jobs) or len(_GPUS or []) != 1:
            raise ValueError("paired evaluation requires distinct arms, unique jobs and one GPU type")
        rows = []
        for row in run_rep.starmap(jobs, order_outputs=False):
            rows.append(row)
            pathlib.Path(out + ".tmp").write_text(json.dumps(rows))
            pathlib.Path(out + ".tmp").replace(out)
            if row.get("error"):
                raise RuntimeError(row["error"])
            if len(rows) % 16 == 0 or len(rows) == len(jobs):
                print(len(rows), "/", len(jobs), Counter(r["gpu"] for r in rows), flush=True)
        return
    envs = env.split(";") if env else [""]  # several A/B arms in one app: --env "ZS_X=0;ZS_X=1"
    jobs = [(t, s, entry, weights, max_steps, e) for e in envs for t in tasks.split(",") for s in _seeds(seeds)]
    rows = list(run_rep.starmap(jobs, return_exceptions=True))
    rows = [r if isinstance(r, dict) else {"task": "?", "end_reason": "infra_error", "error": repr(r)} for r in rows]
    from collections import Counter
    for e in envs:
      print(f"\nenv {e!r}\n{'task':32s} {'done':>6s} {'pts':>7s} {'steps':>6s} {'stops':>5s}  end reasons / holds")
      for t in tasks.split(","):
        rs = [r for r in rows if r.get("task") == t and r.get("env", "") == e]
        if not rs:
            continue
        done = sum(r.get("success", False) for r in rs)
        pts = sum(r.get("score", 0.0) for r in rs) / len(rs)
        steps = [r["steps"] for r in rs if r.get("success")]
        stops = sum(r.get("end_reason") == "protective_stop" for r in rs)
        ends = Counter(r.get("end_reason") for r in rs)
        holds = Counter(h for r in rs for h in r.get("holds", []))
        print(f"{t:32s} {done:3d}/{len(rs):<2d} {pts:7.2f} {(sum(steps) / len(steps)) if steps else 0:6.0f} {stops:5d}  "
              f"{dict(ends)} {dict(holds.most_common(4))}")
    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"\n{len(errs)} errors, first: {errs[0].get('error')}\n{errs[0].get('trace', '')[-600:]}")
    if out:
        pathlib.Path(out).write_text(json.dumps(rows, indent=1))
        print("wrote", out)
