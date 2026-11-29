"""Wrist-camera perception dataset on Modal: survey and hover views of every start pose, part, room and clutter mix.

Each container renders scenes from a few tasks of the generated pack (infra/perc/pack, wide `eval` profile mixed
with the public one), teleports the arm to survey/hover poses, and writes one shard: JPEG q90 4:4:4 wrist frames
(exactly what the policy decodes) + per-part ground truth (base frame) + segmentation-based visibility.

    modal run --detach infra/perc/datagen.py --shards 64 --scenes 110 --out perc/data/v1

Not part of the policy.
"""
from __future__ import annotations

import pathlib

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/")
ENGINE = pathlib.Path("/home/user/reality-check/reality-check-practice/engine")  # pack a4979fc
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
app = modal.App("perc-datagen", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")

KINDS = ("bolt", "nut", "washer")


def _ik(target, rotation, q0):
    import numpy as np
    from policy.skills import palm_kinematics
    q = np.array(q0, float)
    for _ in range(400):
        p, r, jac = palm_kinematics(q)
        e = np.r_[target - p, 0.5 * sum(np.cross(r[:, i], rotation[:, i]) for i in range(3))]
        if np.linalg.norm(e) < 1e-7:
            break
        q += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
    p, r, _ = palm_kinematics(q)
    ok = np.linalg.norm(p - target) < 1e-4 and np.linalg.norm(r - rotation) < 1e-3
    return q, ok


def _rotz(a):
    import numpy as np
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _body_meshes(env, name):
    """Body-frame mesh vertices of a part (all its mesh geoms)."""
    import mujoco
    import numpy as np
    m, b = env.model, env.part_body[name]
    xs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            q = np.zeros(9)
            mujoco.mju_quat2Mat(q, m.geom_quat[g])
            xs.append(v @ q.reshape(3, 3).T + m.geom_pos[g])
    return np.concatenate(xs) if xs else None


def _part_info(env, name):
    """Static per-part geometry: body-frame bbox centre, extent along x, nut corner angle."""
    import math
    import numpy as np
    v = _body_meshes(env, name)
    part = env._parts[name].part
    info = {"centre_local": ((v.min(0) + v.max(0)) / 2).tolist() if v is not None else [0, 0, 0]}
    if part.shape == "bolt" and v is not None:
        info["x_lo"], info["x_hi"] = float(v[:, 0].min()), float(v[:, 0].max())
    if part.shape == "nut" and v is not None:
        c = v[np.argmax(np.hypot(v[:, 0], v[:, 1]))]
        info["corner"] = math.atan2(c[1], c[0])
    return info


def _labels(env, name, info, base_z):
    import math
    import numpy as np
    pos, rot = env.part_pose(name)
    part = env._parts[name].part
    centre = pos + rot @ np.asarray(info["centre_local"]) - [0, 0, base_z]
    kind = part.shape
    row = {"name": name, "sku": part.part_id, "kind": kind, "centre": centre.tolist(), "rot": rot.ravel().tolist()}
    if kind == "bolt":
        axis = rot[:, 0]
        az = float(axis[2])
        pose = "lying" if abs(az) < 0.26 else ("standing" if az < -0.94 else ("upright" if az > 0.94 else "leaning"))
        row["axis"] = axis.tolist()
        row["tip"] = (pos + rot[:, 0] * info["x_lo"] - [0, 0, base_z]).tolist()
        row["head"] = (pos + rot[:, 0] * info["x_hi"] - [0, 0, base_z]).tolist()
    else:
        axis = rot[:, 2]
        pose = "flat" if abs(float(axis[2])) > 0.9 else "edge"
        row["axis"] = axis.tolist()
        if kind == "nut":
            nb = np.array([math.cos(info["corner"] + math.pi / 6), math.sin(info["corner"] + math.pi / 6), 0.0])
            nw = rot @ nb
            row["yaw"] = math.atan2(nw[1], nw[0]) % (math.pi / 3)  # flat-normal yaw mod 60 (meaningful when flat)
    row["pose"] = pose
    return row


def _render_shard(shard: int, n_scenes: int, out: str, n_tasks: int = 64, tasks_per_shard: int = 3,
                 mode: str = "train") -> dict:
    import io
    import json
    import os
    import sys
    import time

    import mujoco
    import numpy as np
    from PIL import Image

    sys.path[:0] = ["/opt/rc-eval", "/submission"]
    from rc_engine import cell
    from rc_engine.packs import load_packs
    from rc_engine.schema import JointDelta
    from rc_engine.tasks import builtin_catalog
    from policy.camera_geometry import camera_rig
    from policy.skills import ROBOT_HOME_Q, TABLE_Z, palm_kinematics

    base_z = cell.BASE_Z
    catalog = builtin_catalog()
    ids = load_packs("/submission/infra/perc/pack", catalog)
    mock = load_packs("/submission/infra/mock_tasks", catalog)
    rng = np.random.default_rng(1000 + shard)
    # this shard's tasks: a few generated ones (+ one hidden-style mock every other shard for realism)
    mine = [ids[(shard * tasks_per_shard + k) % len(ids)] for k in range(tasks_per_shard)]
    hidden = sorted(t for t in mock if t.startswith("h_") or t.startswith("mock_")) + ["bolt_to_tray",
                                                                                        "bolt_and_nut_to_fixture"]
    if mode == "eval":  # held-out: the closed-loop task distribution, public profile, canonical survey + a hover
        mine = [hidden[shard % len(hidden)]]
    elif shard % 2 == 0 and hidden:
        mine.append(hidden[shard // 2 % len(hidden)])
    envs, segs, infos = {}, {}, {}
    home_rot = palm_kinematics(ROBOT_HOME_Q)[1]
    frames, rows = [], []
    t0 = time.time()
    fails = 0
    for i in range(n_scenes):
        task = mine[i % len(mine)]
        if task not in envs:
            env = catalog.make(task)
            env.configure_episode("three_view", 1200, None)
            env.render = False
            envs[task] = env
        env = envs[task]
        seed = 100000 + shard * 1000 + i
        p_eval = 0.85 if mode == "v3" else 0.65
        profile = "eval" if (rng.random() < p_eval and task.startswith("perc_gen")) else "public"
        try:
            env.reset(seed, {"profile": profile})
            for _ in range(int(rng.integers(4, 16))):  # let leaning/edge parts settle as during the approach
                env.step(JointDelta(tuple([0.0] * 6), 1.0))
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print("reset failed", task, seed, repr(exc)[:200], flush=True)
            continue
        key = (task, id(env.model))
        if key not in segs:
            r = mujoco.Renderer(env.model, 360, 640)
            r.enable_segmentation_rendering()
            segs[key] = r
        seg_r = segs[key]
        names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
        for n in names:  # keyed by SKU too: task variants reuse part names for different parts
            if (task, n, env._parts[n].part.part_id) not in infos:
                infos[(task, n, env._parts[n].part.part_id)] = _part_info(env, n)
        parts = [_labels(env, n, infos[(task, n, env._parts[n].part.part_id)], base_z) for n in names]
        body_to_part = {env.part_body[n]: k for k, n in enumerate(names)}
        geom_part = np.full(env.model.ngeom + 1, -1, int)
        for g in range(env.model.ngeom):
            geom_part[g] = body_to_part.get(int(env.model.geom_bodyid[g]), -1)
        # views: two canonical survey poses, two jittered survey poses, two hovers over random parts
        views = []
        for xy in ((0.70, -0.33), (0.70, -0.45)):
            views.append(("survey", np.array([xy[0], xy[1], TABLE_Z + 0.40]) + rng.normal(0, 0.004, 3), 0.0))
        for _ in range({"train": 2, "v3": 1}.get(mode, 0)):
            top = 0.62 if mode == "v3" else 0.48  # v3 also covers the HOME height (~0.58 m)
            views.append(("survey_j", np.array([rng.uniform(0.58, 0.86), rng.uniform(-0.56, -0.20),
                                                TABLE_Z + rng.uniform(0.30, top)]), rng.uniform(-0.3, 0.3)))
        for _ in range({"train": 2, "v3": 3}.get(mode, 1)):
            target = parts[int(rng.integers(len(parts)))]
            c = np.asarray(target["centre"])
            lo = 0.12 if mode == "v3" else 0.17  # v3: closer hovers too (real teleop hovers at ~0.13-0.16 m)
            views.append(("hover", np.array([c[0] + rng.normal(0, 0.02), c[1] + rng.normal(0, 0.02),
                                             TABLE_Z + rng.uniform(lo, 0.34)]), rng.uniform(-1.8, 1.8)))
        q_home = np.array(ROBOT_HOME_Q, float)
        saved = env.data.qpos[:6].copy()
        for vtype, palm, yaw in views:
            rot = _rotz(yaw) @ home_rot
            q, ok = _ik(palm, rot, q_home)
            if not ok:
                continue
            env.data.qpos[:6] = q
            env.data.qvel[:6] = 0
            mujoco.mj_forward(env.model, env.data)
            rgb = env._grab(env.data, "wrist", (640, 360))
            seg_r.update_scene(env.data, camera="wrist")
            seg = seg_r.render()
            geom_ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            owner = np.where(geom_ids >= 0, geom_part[np.clip(geom_ids, 0, env.model.ngeom)], -1)
            cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
            cam = np.r_[env.data.cam_xpos[cam_id] - [0, 0, base_z], env.data.cam_xmat[cam_id],
                        env.model.cam_fovy[cam_id]]
            vis = []
            for k in range(len(parts)):
                ys, xs = np.nonzero(owner == k)
                vis.append({"px": int(len(xs)),
                            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None})
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=90, subsampling=0, optimize=False,
                                      progressive=False)
            frames.append(np.frombuffer(buf.getvalue(), np.uint8))
            rows.append({"task": task, "seed": seed, "profile": profile, "view": vtype, "joints": q.tolist(),
                         "cam_mj": cam.tolist(), "cam_rig": camera_rig(q)[1].tolist(),
                         "fixture": [float(env.fixture_pose.x), float(env.fixture_pose.y), float(env.fixture_pose.yaw)],
                         "room": getattr(env.episode, "room", None), "parts": parts, "vis": vis})
        env.data.qpos[:6] = saved
        mujoco.mj_forward(env.model, env.data)
        if i % 20 == 0:
            print(f"shard {shard} scene {i}/{n_scenes} frames {len(frames)} {time.time() - t0:.0f}s", flush=True)
    dest = pathlib.Path("/artifacts") / out
    dest.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(f) for f in frames], np.int64)
    blob = np.concatenate(frames) if frames else np.zeros(0, np.uint8)
    np.savez(dest / f"shard_{shard:04d}.npz", jpeg=blob, lengths=lengths,
             labels=np.frombuffer(json.dumps(rows).encode(), np.uint8))
    artifacts.commit()
    return {"shard": shard, "frames": len(frames), "fails": fails, "secs": round(time.time() - t0, 1), "tasks": mine}


render_shard = app.function(gpu=["L4", "A10G", "L40S"], volumes={"/artifacts": artifacts}, timeout=3600,
                            max_containers=24, cpu=4, memory=12000, name="render_shard")(_render_shard)
render_shard_cpu = app.function(volumes={"/artifacts": artifacts}, timeout=3600, max_containers=100, cpu=6,
                                memory=12000, name="render_shard_cpu")(_render_shard)


@app.local_entrypoint()
def main(shards: int = 2, scenes: int = 6, out: str = "perc/data/smoke", start: int = 0, mode: str = "train",
         cpu: bool = False):
    jobs = [(s, scenes, out, 64, 3, mode) for s in range(start, start + shards)]
    fn = render_shard_cpu if cpu else render_shard
    total = 0
    for r in fn.starmap(jobs, return_exceptions=True):
        print(r)
        if isinstance(r, dict):
            total += r["frames"]
    print("total frames", total)
