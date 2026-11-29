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

from policy.camera_geometry import CAMERAS, HEIGHT, WIDTH
from policy.skills import CLOSING_LOCAL, JOINT_LIMITS, OPEN_PAD_TIP, axis_turn, grasp_target, palm_kinematics

BASE = np.array([0, 0, cell.BASE_Z])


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


def _solve_palm(joints, target, rotation):
    q = joints.copy()
    for _ in range(55):
        p, r, jac = palm_kinematics(q)
        angle = 0.5 * np.cross(r.T, rotation.T).sum(axis=0)
        error = np.r_[target - p, 0.6 * angle]
        if np.linalg.norm(error) < 0.003 and np.linalg.norm(r - rotation) < 0.06:
            return q
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.002 * np.eye(6), error)
        q = np.clip(q + np.clip(dq, -0.18, 0.18), -JOINT_LIMITS, JOINT_LIMITS)
    return None


def contact_views(env, start_joints, start_pose, goal_pose, rng):
    names = [p.name for p in env.task.parts]
    base_qpos = env.data.qpos.copy()
    targets = rng.permutation([names.index(goal.part) for goal in env.task.goals])
    for index in targets:
        tp = env.task.parts[index]
        pos, rot = start_pose[index, :3], start_pose[index, 3:].reshape(3, 3)
        dest, dest_rot = goal_pose[index, :3], goal_pose[index, 3:].reshape(3, 3)
        is_bolt = tp.part.shape == "bolt"
        axis = rot[:, 0 if is_bolt else 2]
        reference = palm_kinematics(start_joints)[1]
        grasp = grasp_target(tp.part.part_id, pos, axis, reference)
        if grasp is None:
            continue
        palm, r = grasp
        local_offset = r.T @ (pos - palm)
        local_offset[2] = np.clip(local_offset[2], OPEN_PAD_TIP - 0.045, OPEN_PAD_TIP)
        local_rot = r.T @ rot
        turned = (axis_turn(axis, dest_rot[:, 0], r @ CLOSING_LOCAL) @ r if is_bolt else r)
        lift = pos + [rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(0.10, 0.18)]
        insert = dest + [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01),
                         rng.uniform(0.035, 0.10) + (0.65 * tp.part.length if is_bolt and dest_rot[2, 0] > 0.7 else 0)]
        held = _solve_palm(start_joints, lift - r @ local_offset, r)
        if held is None:
            continue
        approach = _solve_palm(held, insert - turned @ local_offset, turned)
        if approach is None:
            continue
        for q, frame, position in ((held, r, lift), (approach, turned, insert)):
            env.data.qpos[:] = base_qpos
            env.data.qpos[:6] = q
            env.data.qpos[env.grip_qadr] = 0.7 * env.grip_closed_q + 0.3 * env.grip_open_q
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (frame @ local_rot).ravel())
            env._set_part(env.data, tp.name, position + BASE, quat)
            mujoco.mj_forward(env.model, env.data)
            images, cameras = capture(env, env.data)
            yield images, cameras, q, poses(env, env.data), True
        return


def render_episode(env, seed, keypoints=False):
    obs = env.reset(seed, {"profile": "public"})
    current, camera = capture(env, env.data)
    goal, goal_camera = capture(env, env._goal_data)
    start_pose, goal_pose = poses(env, env.data), poses(env, env._goal_data)
    rng = np.random.default_rng(seed)
    if keypoints:
        near = list(contact_views(env, obs.joint_pos, start_pose, goal_pose, rng))
        views = [(current, camera, obs.joint_pos, start_pose, True)]
        views += near or [(current, camera, obs.joint_pos, start_pose, False)] * 2
        images, cameras, joints, current_pose, valid = (np.stack(column) for column in zip(*views))
    else:
        env.data.qpos[:6] = (obs.joint_pos + rng.uniform(0.2, 0.85)
                             * (env._goal_data.qpos[:6] - obs.joint_pos)
                             + rng.normal(0, 0.03, 6))
        mujoco.mj_forward(env.model, env.data)
        moved, moved_camera = capture(env, env.data)
        images, cameras, joints = (np.stack(values) for values in
                                    ((current, moved), (camera, moved_camera), (obs.joint_pos, env.data.qpos[:6])))
    names = [p.name for p in env.task.parts]
    rank = np.full(len(names), -1, dtype=np.int8)
    on = np.full(len(names), -1, dtype=np.int8)
    seat = [""] * len(names)
    for i, target in enumerate(env.task.goals):
        index = names.index(target.part)
        rank[index] = i if env.task.ordered else 0
        on[index] = names.index(target.on) if target.on else -1
        seat[index] = target.seat
    row = dict(
        seed=seed, images=images, goal=goal, joints=joints.astype(np.float32),
        camera=cameras, goal_camera=goal_camera,
        part_id=[p.part.part_id for p in env.task.parts],
        clutter_id=[env._parts[name].part.part_id for name in env.active_clutter],
        kind=[p.part.shape for p in env.task.parts],
        pose=start_pose, goal_pose=goal_pose, seat=seat, rank=rank, on=on,
        ordered=env.task.ordered, instruction=env.spec.instruction or "",
    )
    if keypoints:
        row.update(current_pose=current_pose, valid=valid)
    return row


def render_shard(task, seeds, packs, output, keypoints=False):
    catalog = builtin_catalog()
    for pack in packs:
        load_packs(pack, catalog)
    env = catalog.make(task)
    env.configure_episode("three_view", 1200, None)
    env.render = False
    try:
        rows = [render_episode(env, seed, keypoints) for seed in seeds]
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
        if keypoints:
            row["current_pose"] = np.pad(row["current_pose"], ((0, 0), (0, pad), (0, 0)))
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
    ap.add_argument("--keypoints", action="store_true")
    args = ap.parse_args()
    if args.first > args.last:
        ap.error("--first must not exceed --last")
    render_shard(args.task, range(args.first, args.last + 1), args.pack, args.output, args.keypoints)


if __name__ == "__main__":
    main()
