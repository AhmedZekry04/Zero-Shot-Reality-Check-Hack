"""Collect wrist frames of bolts held in the gripper (carry / hover over a hole) by running the policy closed loop.

Runs policy.assembly:Policy (ZS_PERC=1) on bolt tasks; every other step while a bolt is lifted off the table and the
gripper is closed, stores the wrist JPEG the policy received, the joints and the bolt's ground-truth tip/head points
(base frame). One shard per repetition under perc/data/held/<tag>/. Not part of the policy.

    modal run --detach infra/perc/held_collect.py --tasks h_bolt_and_nut,h_bolt_hole --seeds 20000-20063 --out perc/data/held/a
"""
from __future__ import annotations

import pathlib

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/")
ENGINE = pathlib.Path("/home/user/reality-check/reality-check-practice/engine")
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"

image = (
    modal.Image.from_registry(POLICY_IMAGE)
    .dockerfile_commands("ENTRYPOINT []")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl",
          "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2",
          "PYTHONPATH": "/submission:/opt/rc-eval"})
    .add_local_dir(ENGINE / "rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(REPO, "/submission", ignore=[".git", "**/__pycache__", "weights", "*.zip", ".venv"])
)
app = modal.App("perc-held2", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


def collect(task: str, seed: int, out: str, weights: str, env: str, every: int = 2) -> dict:
    import base64
    import contextlib
    import io
    import json
    import os
    import sys

    import mujoco
    import numpy as np

    sys.path[:0] = ["/opt/rc-eval", "/submission"]
    os.environ["RC_WEIGHTS_DIR"] = f"/artifacts/{weights}"
    for kv in filter(None, env.split(",")):
        k, _, v = kv.partition("=")
        os.environ[k] = v
    from rc_engine import cell
    from rc_engine.episode import EpisodeManager
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    from policy.assembly import Policy

    catalog = builtin_catalog()
    load_packs("/submission/infra/mock_tasks", catalog)
    policy = Policy()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        policy.load()
    mgr = EpisodeManager({task: catalog.make(task)}, jpeg_quality=90)
    payload = mgr.reset({"task_id": task, "seed": seed, "max_steps": 1200})
    eid, obs, result = payload["episode_id"], payload["observation"], payload
    env_ = mgr.env
    base_z = cell.BASE_Z

    def bolt_ends(name):
        pos, rot = env_.part_pose(name)
        m, b = env_.model, env_.part_body[name]
        xs = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                q = np.zeros(9)
                mujoco.mju_quat2Mat(q, m.geom_quat[g])
                xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
        v = np.concatenate(xs)
        lo, hi = v[:, 0].min(), v[:, 0].max()
        tip = pos + rot[:, 0] * lo - [0, 0, base_z]
        head = pos + rot[:, 0] * hi - [0, 0, base_z]
        return tip, head, rot

    import math
    names = [tp.name for tp in env_.task.parts]
    info = {}
    for name in names:
        m, b = env_.model, env_.part_body[name]
        xs = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                q = np.zeros(9)
                mujoco.mju_quat2Mat(q, m.geom_quat[g])
                xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
        v = np.concatenate(xs)
        c = v[np.argmax(np.hypot(v[:, 0], v[:, 1]))]
        info[name] = {"centre": (v.min(0) + v.max(0)) / 2, "lo": float(v[:, 0].min()), "hi": float(v[:, 0].max()),
                      "corner": math.atan2(c[1], c[0]), "verts": v[:: max(1, len(v) // 400)]}
    goals = {}
    for g in env_.task.goals:
        goals.setdefault(g.part, g)
    frames, rows = [], []
    step, act_s = 0, 0.0
    import time
    while not result.get("done"):
        envelope = {**obs, "episode_id": eid, "step": step}
        ta = time.time()
        with contextlib.redirect_stdout(log):
            action = policy.act(envelope)
        act_s += time.time() - ta
        if act_s > 90:
            break
        result = mgr.step({"episode_id": eid, "step": step, "action": action})
        step = env_.step_count
        obs = result.get("observation", obs)
        if step % every or obs["proprio"]["gripper"] > 0.6:
            continue
        touching = env_._contact_parts()
        for name in names:
            if name not in touching:
                continue
            pos, rot = env_.part_pose(name)
            part = env_._parts[name].part
            it = info[name]
            if float((it["verts"] @ rot.T + pos)[:, 2].min()) < 0.008:  # touching the table: not carried yet
                continue
            centre = pos + rot @ it["centre"] - [0, 0, base_z]
            row = {"task": task, "seed": seed, "step": step, "view": "held", "profile": "public",
                   "joints": list(obs["proprio"]["joint_pos"]), "gripper": obs["proprio"]["gripper"],
                   "part": name, "sku": part.part_id, "kind": part.shape, "centre": centre.tolist(),
                   "rot": rot.ravel().tolist()}
            if part.shape == "bolt":
                row["tip"] = (pos + rot[:, 0] * it["lo"] - [0, 0, base_z]).tolist()
                row["head"] = (pos + rot[:, 0] * it["hi"] - [0, 0, base_z]).tolist()
                row["axis"] = rot[:, 0].tolist()
            else:
                row["axis"] = rot[:, 2].tolist()
                if part.shape == "nut":
                    nb = np.array([math.cos(it["corner"] + math.pi / 6), math.sin(it["corner"] + math.pi / 6), 0.0])
                    nw = rot @ nb
                    row["yaw"] = math.atan2(nw[1], nw[0]) % (math.pi / 3)
            row["fixture"] = [float(env_.fixture_pose.x), float(env_.fixture_pose.y), float(env_.fixture_pose.yaw)]
            row["seats"] = [{"id": sid, "kind": st.kind, "point": [float(st.xy[0]), float(st.xy[1]), float(st.top_z) - base_z]}
                            for sid, st in env_.seats.items() if st.kind in ("hole_vertical", "hex_pocket")]
            g = goals.get(name)
            if g is not None and g.seat and g.seat in env_.seats:
                seat = env_.seats[g.seat]
                row["seat"] = {"id": g.seat, "kind": seat.kind,
                               "point": [float(seat.xy[0]), float(seat.xy[1]), float(seat.top_z) - base_z],
                               "yaw": float(getattr(seat, "flat_normal_yaw", 0.0))}
            elif g is not None and g.on:
                tip, head, _ = bolt_ends(g.on)
                top = tip if tip[2] > head[2] else head
                row["seat"] = {"id": "on:" + g.on, "kind": "bolt_top", "point": top.tolist(), "yaw": 0.0}
            jpg = base64.b64decode(obs["images"]["wrist"])
            frames.append(np.frombuffer(jpg, np.uint8))
            rows.append(row)
            break
    dest = pathlib.Path("/artifacts") / out
    dest.mkdir(parents=True, exist_ok=True)
    if frames:
        lengths = np.array([len(f) for f in frames], np.int64)
        np.savez(dest / f"shard_{task}_{seed}.npz", jpeg=np.concatenate(frames), lengths=lengths,
                 labels=np.frombuffer(json.dumps(rows).encode(), np.uint8))
        artifacts.commit()
    return {"task": task, "seed": seed, "frames": len(frames), "success": bool(result.get("success")), "steps": step}


collect_cpu = app.function(cpu=8, memory=16000, volumes={"/artifacts": artifacts}, timeout=3600,
                           max_containers=28, name="collect_cpu")(collect)


@app.local_entrypoint()
def main(tasks: str = "h_bolt_and_nut", seeds: str = "20000-20001", out: str = "perc/data/held/smoke",
         weights: str = "perception-v1/a4979fc-scenes-kp-r3-recall/weights",
         env: str = "ZS_PERC=1,ZS_PERC_DIR=/artifacts/perc/models/r34_quick/weights/perc"):
    a, _, b = seeds.partition("-")
    jobs = [(t, s, out, weights, env, 1) for t in tasks.split(",") for s in range(int(a), int(b or a) + 1)]
    total, ok = 0, 0
    for r in collect_cpu.starmap(jobs, return_exceptions=True):
        if isinstance(r, dict):
            total += r["frames"]
            ok += r["success"]
        else:
            print("error", repr(r)[:300])
    print(f"{len(jobs)} episodes, {ok} successes, {total} held frames")
