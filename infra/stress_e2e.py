"""Stress harness (stress lane): infra/claude_e2e.py plus the stress pack (infra/stress_tasks: a wider-than-public
eval profile and wide-spawn w_* tasks), reset with `--profile eval`, and per-rep scene facts (fixture pose, clutter,
room, starts) for failure analysis. Evaluation only.

Fast end-to-end evaluation of a policy class against the official a4979fc engine, in parallel on Modal.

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
    .add_local_dir(REPO, "/submission", ignore=[".git", "**/__pycache__", "weights", "*.zip", ".venv"])
)
import os as _os
app = modal.App(_os.environ.get("STRESS_APP", "stress-e2e"), image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@app.function(gpu=["L4", "A10G", "L40S", "A100-40GB", "A100-80GB", "H100"],  # T4s left for a teammate
              volumes={"/artifacts": artifacts}, timeout=1800, max_containers=16)
def run_rep(task: str, seed: int, entry: str, weights: str, max_steps: int = 1200, env: str = "",
            profile: str = "eval") -> dict:
    import contextlib
    import importlib
    import io
    import os
    import re
    import sys
    import time
    import traceback

    sys.path[:0] = ["/opt/rc-eval", "/submission"]
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}" if weights else "/tmp/none"
    for kv in filter(None, env.split(",")):  # policy switches for A/B runs, e.g. ZS_SURVEY=0 (and STRESS_PROFILE_DIR)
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
    load_packs("/submission/infra/stress_tasks", catalog)  # eval profile + w_* tasks (must load: no silent public)
    if os.environ.get("STRESS_PROFILE_DIR"):  # another eval profile (a pack dir holding only profiles/eval.json)
        load_packs(f"/submission/infra/{os.environ['STRESS_PROFILE_DIR']}", catalog)
    out = {"task": task, "seed": seed, "entry": entry, "env": env}
    log = io.StringIO()
    t0 = time.time()
    try:
        module, attr = entry.split(":")
        policy = getattr(importlib.import_module(module), attr)()
        with contextlib.redirect_stdout(log):
            tl = time.time()
            policy.load()
            out["load_s"] = round(time.time() - tl, 2)
        mgr = EpisodeManager({task: catalog.make(task)}, jpeg_quality=90)
        payload = mgr.reset({"task_id": task, "seed": seed, "max_steps": max_steps, "options": {"profile": profile}})
        eid, obs, result = payload["episode_id"], payload["observation"], payload
        out["instruction"] = obs.get("instruction")
        out["profile"] = profile
        alias = task[2:] if task.startswith("w_") and not task.startswith("w_h_") else task  # policy sees the public id
        try:  # scene facts (evaluation only): fixture pose, room, clutter, starts
            e = mgr.env
            ep = e.episode
            out["scene"] = {
                "fixture": [round(float(ep.fixture.x), 4), round(float(ep.fixture.y), 4), round(float(ep.fixture.yaw), 4)],
                "room": ep.room, "variant": e.task_def.variant_index(seed),
                "clutter": {n: [e._parts[n].part.part_id, e.part_pose(n)[0].round(4).tolist()]
                            for n in e.active_clutter},
                "parts": {tp.name: [tp.part.part_id, e.part_pose(tp.name)[0].round(4).tolist(),
                                    round(float(e.part_pose(tp.name)[1][2, 0]), 3), round(float(e.part_pose(tp.name)[1][2, 2]), 3)]
                          for tp in e.task.parts},
                "cam": {k: [v[0].round(4).tolist(), _np_deg(v[1])] for k, v in ep.camera_offset.items()},
            }
        except Exception as exc:
            out["scene_error"] = repr(exc)[:200]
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
            if alias != task:
                envelope["task_id"] = alias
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
            try:  # flange trace (evaluation only): last 25 steps' ee position, for protective-stop forensics
                ee = (result.get("observation") or {}).get("proprio", {}).get("ee_pos")
                trace.append([step, [round(float(v), 4) for v in ee] if ee is not None else None,
                              text_now.splitlines()[-1][:120] if text_now else ""])
                del trace[:-25]
            except Exception:
                pass
            step = mgr.env.step_count
            obs = result.get("observation", obs)
        info = result.get("info") or {}
        try:  # ground-truth placement diagnostics (evaluation only)
            env, goals = mgr.env, []
            for g in env.task.goals:
                seat_pos, _ = env.seated_pose(g)
                pos, _ = env.part_pose(g.part)
                goals.append({"part": g.part, "seat": g.seat or f"on:{g.on}", "met": bool(env._goal_ok(g)),
                              "dxy_mm": round(1000 * float(((pos[:2] - seat_pos[:2]) ** 2).sum() ** 0.5), 1),
                              "dz_mm": round(1000 * float(pos[2] - seat_pos[2]), 1)})
            out["goals"] = goals
        except Exception as exc:
            out["goals_error"] = repr(exc)[:200]
        out["probes"] = probes[:20]
        out["quality"], out["quality_limit"] = result.get("quality"), result.get("quality_limit")
        out.update(success=bool(result.get("success")), score=float(result.get("score", 0.0)), steps=step,
                   act_s=round(act_s, 2), calls=calls)
        if "protective_stop" in info:
            out["end_reason"] = "protective_stop"
            out["stop"] = info["protective_stop"]
            out["trace"] = trace
        out.setdefault("end_reason", "success" if out["success"] else ("step_limit" if step >= max_steps else "done"))
    except Exception as exc:  # report, never crash the sweep
        out.update(success=False, score=0.0, end_reason="policy_error", error=f"{type(exc).__name__}: {exc}",
                   trace=traceback.format_exc()[-1500:])
    text = log.getvalue()
    out["holds"] = sorted(set(re.findall(r"(?:hold|step_failed)=([a-z_]+)", text)))
    out["log_tail"] = text[-1200:]
    if os.environ.get("STRESS_FULL_LOG") == "1":
        out["log"] = text[-30000:]
    out["diag"] = [l for l in text.splitlines() if l.startswith("[diag]")][:6]
    out["zs"] = [l[:600] for l in text.splitlines() if l.startswith("[zs]") or l.startswith("[assembly]")][:12]
    try:  # in-process: read the planner's per-waypoint step accounting directly (successes end mid-plan)
        planner = getattr(policy, "planner", None)
        out["timing"] = dict(getattr(planner, "timing", {}) or {}, planned_at=getattr(planner, "planned_at", None))
    except Exception:
        out["timing"] = None
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def _np_deg(v):
    import numpy as np
    return np.degrees(np.asarray(v, float)).round(2).tolist()


def _seeds(spec: str) -> list[int]:
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    return seeds


@app.local_entrypoint()
def main(tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", seeds: str = "9000-9003",
         entry: str = "policy.assembly:Policy", weights: str = "perception-v1/a4979fc-scenes-kp-r3-recall/weights",
         max_steps: int = 1200, out: str = "", env: str = "", profile: str = "eval"):
    jobs = [(t, s, entry, weights, max_steps, env, profile) for t in tasks.split(",") for s in _seeds(seeds)]
    rows = []
    for r in run_rep.starmap(jobs, return_exceptions=True, order_outputs=False):  # stream: one progress line per rep
        rows.append(r)
        if isinstance(r, dict):
            err = f" ERR {str(r.get('error', ''))[:160]}" if r.get("error") else ""
            print(f"[rep] {len(rows)}/{len(jobs)} {r.get('task')} {r.get('seed')} env={str(r.get('env', ''))[:40]} "
                  f"{r.get('end_reason')} steps={r.get('steps')} score={float(r.get('score', 0) or 0):.1f}{err}", flush=True)
        else:
            print(f"[rep] {len(rows)}/{len(jobs)} EXC {repr(r)[:200]}", flush=True)
    rows = [r if isinstance(r, dict) else {"task": "?", "end_reason": "infra_error", "error": repr(r)} for r in rows]
    print(f"\n{'task':32s} {'done':>6s} {'pts':>7s} {'steps':>6s} {'stops':>5s}  end reasons / holds")
    from collections import Counter
    for t in tasks.split(","):
        rs = [r for r in rows if r.get("task") == t]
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
