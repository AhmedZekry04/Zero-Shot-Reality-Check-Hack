"""Render labeled multi-view scenes without running an expert policy."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from rc_engine import cell
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

CAMERAS = ("left", "wrist", "right")
WIDTH, HEIGHT = 256, 144


def capture(env, data):
    images, cameras = [], []
    for name in CAMERAS:
        cam = env.model.camera(name).id
        images.append(env._grab(data, name, (WIDTH, HEIGHT)))
        cameras.append(np.r_[data.cam_xpos[cam] - [0, 0, cell.BASE_Z],
                             data.cam_xmat[cam], env.model.cam_fovy[cam]])
    return np.stack(images), np.asarray(cameras, dtype=np.float32)


def poses(env, data):
    rows = []
    for part in env.task.parts:
        pos, rot = env.part_pose(part.name, data)
        rows.append(np.r_[pos - [0, 0, cell.BASE_Z], rot.ravel()])
    return np.asarray(rows, dtype=np.float32)


def write_archive(output, columns):
    with TemporaryDirectory(prefix=".pose-", dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        with staged.open("wb") as archive:
            np.savez(archive, **columns)
        staged.replace(output)


def render_episode(env, seed):
    obs = env.reset(seed, {"profile": "public"})
    current, camera = capture(env, env.data)
    goal, goal_camera = capture(env, env._goal_data)
    start_pose, goal_pose = poses(env, env.data), poses(env, env._goal_data)
    rng = np.random.default_rng(seed)
    env.data.qpos[:6] = (obs.joint_pos + rng.uniform(0.2, 0.85)
                         * (env._goal_data.qpos[:6] - obs.joint_pos)
                         + rng.normal(0, 0.03, 6))
    mujoco.mj_forward(env.model, env.data)
    moved, moved_camera = capture(env, env.data)
    names = [p.name for p in env.task.parts]
    rank = np.full(len(names), -1, dtype=np.int8)
    on = np.full(len(names), -1, dtype=np.int8)
    seat = [""] * len(names)
    for i, target in enumerate(env.task.goals):
        index = names.index(target.part)
        rank[index] = i if env.task.ordered else 0
        on[index] = names.index(target.on) if target.on else -1
        seat[index] = target.seat
    return dict(
        seed=seed, images=np.stack((current, moved)), goal=goal,
        joints=np.asarray((obs.joint_pos, env.data.qpos[:6]), dtype=np.float32),
        camera=np.stack((camera, moved_camera)), goal_camera=goal_camera,
        part_id=[p.part.part_id for p in env.task.parts],
        clutter_id=[env._parts[name].part.part_id for name in env.active_clutter],
        kind=[p.part.shape for p in env.task.parts],
        pose=start_pose, goal_pose=goal_pose, seat=seat, rank=rank, on=on,
        ordered=env.task.ordered, instruction=env.spec.instruction or "",
    )


def render_shard(task, seeds, packs, output):
    catalog = builtin_catalog()
    for pack in packs:
        load_packs(pack, catalog)
    env = catalog.make(task)
    env.configure_episode("three_view", 1200, None)
    env.render = False
    try:
        rows = [render_episode(env, seed) for seed in seeds]
    finally:
        env.close()
    # Public tasks can have variants with different part counts.
    max_parts = max(len(row["pose"]) for row in rows)
    max_clutter = max(len(row["clutter_id"]) for row in rows)
    for row in rows:
        pad = max_parts - len(row["pose"])
        row["clutter_id"] = np.asarray(row["clutter_id"] + [""] * (max_clutter - len(row["clutter_id"])), dtype=str)
        for key in ("pose", "goal_pose"):
            row[key] = np.pad(row[key], ((0, pad), (0, 0)))
        for key in ("part_id", "kind", "seat"):
            row[key] += [""] * pad
        for key in ("rank", "on"):
            row[key] = np.pad(row[key], (0, pad), constant_values=-1)
    write_archive(output, {key: np.stack([row[key] for row in rows]) for key in rows[0]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--first", required=True, type=int)
    ap.add_argument("--last", required=True, type=int)
    ap.add_argument("--pack", action="append", default=[], type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if args.first > args.last:
        ap.error("--first must not exceed --last")
    render_shard(args.task, range(args.first, args.last + 1), args.pack, args.output)


if __name__ == "__main__":
    main()
