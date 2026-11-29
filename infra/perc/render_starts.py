"""Render inventory views of saved demonstration starts, not new expert rollouts.

Requires the original dataset generator's training_sim module, task pack, wide
profile and matching practice engine on PYTHONPATH. Each input scene is an
existing (variant, seed) chosen from the successful-episode index.
"""
import argparse
import io
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from rc_engine.cell import BASE_Z
from training_sim import TrainingEnv, load_profile, load_tasks

from infra.perc.replay_geometry import _ik, _labels, _part_info, _rotz
from policy.camera_geometry import camera_rig
from policy.skills import ROBOT_HOME_Q, TABLE_Z, palm_kinematics


def render(scenes, tasks, profile):
    frames, rows = [], []
    env, seg, old_model = None, None, None
    home = np.array(ROBOT_HOME_Q)
    rotation = palm_kinematics(home)[1]
    for task, seed in scenes:
        if env is None or env.task.task_id != task:
            env = TrainingEnv(tasks[task], profile)
            env.configure_episode("three_view", 1200, None)
            env.render = False
        env.reset(seed, {"profile": "public"})
        model = env.model
        if model is not old_model:
            if seg is not None:
                seg.close()
            seg = mujoco.Renderer(model, 360, 640)
            seg.enable_segmentation_rendering()
            old_model = model
        names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
        parts = [_labels(env, n, _part_info(env, n), BASE_Z) for n in names]
        owners = {env.part_body[n]: i for i, n in enumerate(names)}
        owner = np.array([owners.get(b, -1) for b in model.geom_bodyid])
        fixture = [float(env.fixture_pose.x), float(env.fixture_pose.y), float(env.fixture_pose.yaw)]
        rng = np.random.default_rng(seed)
        targets = [p for p in parts if not p["name"].startswith("clutter")]
        target = targets[rng.integers(len(targets))]
        x, y = target["centre"][:2]
        for view, xyz, angle in [("survey", [.70, -.33, TABLE_Z+.40], 0),
                                 ("survey", [.70, -.45, TABLE_Z+.40], 0),
                                 ("hover", [x, y, TABLE_Z+.29], rng.uniform(-1, 1))]:
            q, ok = _ik(np.array(xyz) + rng.normal(0, .004, 3), _rotz(angle) @ rotation, home)
            if not ok:
                continue
            env.data.qpos[:6] = q
            env.data.qvel[:6] = 0
            mujoco.mj_forward(model, env.data)
            rgb = env._grab(env.data, "wrist", (640, 360))
            seg.update_scene(env.data, camera="wrist")
            ids = seg.render()
            part = np.where(ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, owner[ids[..., 0].clip(0, len(owner)-1)], -1)
            vis = []
            for i in range(len(parts)):
                yy, xx = np.nonzero(part == i)
                vis.append({"px": len(xx), "bbox": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]
                            if len(xx) else None})
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=90, subsampling=0)
            frames.append(buf.getvalue())
            rows.append(dict(task=task, seed=seed, view=view, stage="start", step=0, joints=q.tolist(),
                             cam_rig=camera_rig(q)[1].tolist(), fixture=fixture, parts=parts, vis=vis))
    if seg is not None:
        seg.close()
    return frames, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pack", required=True)
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    f, r = render(json.loads(args.index.read_text()), load_tasks(args.pack), load_profile(args.profile))
    if not r:
        raise ValueError("no frames rendered")
    with args.output.open("xb") as dest:
        np.savez(dest, lengths=np.array(list(map(len, f))), jpeg=np.frombuffer(b"".join(f), np.uint8),
                 labels=np.frombuffer(json.dumps(r).encode(), np.uint8))
    print(f"{len(r)} frames from {len({(row['task'], row['seed']) for row in r})} starts", flush=True)
