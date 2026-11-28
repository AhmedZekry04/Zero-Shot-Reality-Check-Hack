"""Cache a4979fc HOME and pre-contact views and benchmark camera-only estimates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

from infra.recording_schema import PHASES
from infra.suite import MOCK, PACK, PUBLIC
from policy.camera_geometry import calibrated_rig, camera_rig, project
from policy.fixture_pose import SEATS, seat_observations
from policy.pose_estimator import RGBViews
from policy.scene_perception import ScenePerception
from policy.skills import CLOSING_LOCAL, arm_box_margin, palm_down_rotation, palm_kinematics
from policy.skills import branch_ik
from tools.check_side_calibration import BASE, images, rig


def hover(env, point, *, render=images):
    """Render a pre-contact view from reachable IK, without changing parts or stepping physics."""
    home = env.data.qpos[:6].copy()
    _, r, _ = palm_kinematics(home)
    rotation = palm_down_rotation([0, 1, 0], r, CLOSING_LOCAL)
    target = point - BASE + [0., 0., 0.24]
    q = home
    for _ in range(3):
        def fk(joints):
            nonlocal jac
            p, rot, jac = palm_kinematics(joints)
            return p, rot

        jac = None
        q = branch_ik(q, target, rotation, fk, lambda: jac, iters=40)
        cam = camera_rig(q)[1]
        center = cam[:3] - 0.25 * cam[3:12].reshape(3, 3)[:, 2]
        target[:2] += (point - BASE - center)[:2]
    xy, visible = project(point - BASE, camera_rig(q)[1])
    if not visible or np.max(np.abs(xy - 0.5)) > 0.42 or arm_box_margin(q) < 0.0:
        return home, None
    env.data.qpos[:6] = q
    mujoco.mj_forward(env.model, env.data)
    try:
        return q, render(env)
    finally:
        env.data.qpos[:6] = home
        mujoco.mj_forward(env.model, env.data)


def native_images(env):
    return RGBViews(images(env), env._grab(env.data, "wrist", (512, 288)))


def capture(task, first, last, path, *, native=False):
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    env = catalog.make(task)
    env.configure_episode("three_view", 1200)
    env.render = False
    path.mkdir(parents=True, exist_ok=True)
    try:
        for seed in range(first, last + 1):
            env.reset(seed, {"profile": "public"})
            render = native_images if native else images
            frames, joints = render(env), env.data.qpos[:6].copy()
            names, positions, axes, yaws = [], [], [], []
            hover_frames, hover_joints, hover_valid = [], [], []
            for part in env.task.parts:
                pt, rot = env.part_pose(part.name)
                names.append(part.part.part_id)
                positions.append(pt - BASE)
                axis, angle = part_orientation(part.part.shape, rot)
                axes.append(axis)
                yaws.append(angle)
                q, frame = hover(env, pt, render=render)
                hover_frames.append(frame if frame is not None else frames)
                hover_joints.append(q)
                hover_valid.append(frame is not None)
            goal = next((env.seats[g.seat] for g in env.task.goals if g.seat), env.seats["tray"])
            seat_q, seat_frame = hover(env, np.r_[goal.xy, goal.top_z])
            extra = {}
            if native:
                extra = dict(wrist=frames.wrist, hover_wrist=[frame.wrist for frame in hover_frames],
                             cameras=rig(env))
                frames = frames.standard
                hover_frames = [frame.standard for frame in hover_frames]
            np.savez_compressed(path / f"{seed}.npz", frames=frames, joints=joints, names=names, xyz=positions,
                                axes=axes, yaws=yaws, hover_frames=hover_frames, hover_joints=hover_joints,
                                hover_valid=hover_valid, fixture=[env.fixture_pose.x, env.fixture_pose.y,
                                                                  env.fixture_pose.yaw],
                                seat_frame=seat_frame if seat_frame is not None else frames,
                                seat_q=seat_q, seat_valid=seat_frame is not None, **extra)
    finally:
        env.close()
    print(f"{task}: cached {last - first + 1} seeds in [{first}, {last}]", flush=True)


def timing(fn, timings, key, *args):
    start = time.perf_counter()
    result = fn(*args)
    timings[key].append((time.perf_counter() - start) * 1000)
    return result


def angle_delta(a, b, period=2 * np.pi):
    return abs(float(np.rad2deg((a - b + period / 2) % period - period / 2)))


def part_orientation(kind, rotation):
    axis = rotation[:, 0 if kind == "bolt" else 2]
    defined = ((kind == "bolt" and np.linalg.norm(axis[:2]) > 0.25) or
               (kind == "nut" and abs(axis[2]) > 0.92))
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0])) if defined else np.nan
    return axis, yaw


def part_row(estimate, truth, truth_yaw, stage, sku, task, seed, refined):
    kind = sku.split("_", 1)[0]
    return dict(task=task, seed=seed, stage=stage, kind=kind, object=sku, refined=refined,
                probability=float(estimate.probability) if estimate is not None else None,
                mm=float(1000 * np.linalg.norm(np.subtract(estimate.part.position, truth)))
                if estimate is not None else None,
                yaw=angle_delta(estimate.yaw_rad, truth_yaw, np.pi / 3 if kind == "nut" else 2 * np.pi)
                if estimate is not None and estimate.yaw_rad is not None and np.isfinite(truth_yaw) else None)


def fixture_rows(fixture, truth, label, task, seed):
    actual = {s.seat_id: s.position for s in seat_observations(truth)}
    fit = {s.seat_id: s.position for s in seat_observations(fixture)} if fixture is not None else {}
    yield dict(task=task, seed=seed, stage=label, kind="fixture", object="fixture",
               mm=float(1000 * np.linalg.norm(fixture[:2] - truth[:2])) if fixture is not None else None,
               yaw=angle_delta(fixture[2], truth[2]) if fixture is not None else None)
    for name, kind, _, _ in SEATS:
        yield dict(task=task, seed=seed, stage=label, kind=kind, object=name,
                   mm=float(1000 * np.linalg.norm(np.subtract(actual[name], fit[name]))) if name in fit else None,
                   yaw=angle_delta(fixture[2], truth[2]) if name in fit else None)


def calibration_rows(model, frames, truth, joints, task, seed, counts):
    learned = model.detector.side_correction(frames)
    selected = "runtime" if model.detector.learned_calibration else "bench"
    for method, delta in ((selected, model.correction), ("learned", np.insert(learned, 1, 0., axis=0))):
        estimated = calibrated_rig(joints, delta)
        for i, name in enumerate(("left", "right")):
            index = 2 * i
            rel = truth[index, 3:12].reshape(3, 3).T @ estimated[index, 3:12].reshape(3, 3)
            yield dict(method=method, side=name, task=task, seed=seed, inliers=counts[i],
                       mm=float(1000 * np.linalg.norm(truth[index, :3] - estimated[index, :3])),
                       deg=float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(rel)[0]))),
                       bounded=bool(np.isfinite(delta[index]).all() and np.max(np.abs(delta[index])) <= 2))


def episode_paths(directory, expected_seeds=None):
    paths = sorted(directory.glob("*.npz"))
    if expected_seeds is not None:
        expected = {f"{seed}.npz" for seed in expected_seeds}
        actual = {path.name for path in paths}
        if actual != expected:
            raise ValueError(f"{directory}: missing episodes {sorted(expected - actual)}, "
                             f"unexpected episodes {sorted(actual - expected)}")
    return paths


def require_native_wrist(path, data):
    if (np.shape(data.get("wrist")) != (288, 512, 3)
            or np.shape(data.get("hover_wrist")) != (len(data["names"]), 288, 512, 3)):
        raise ValueError(f"{path}: native 512x288 HOME and part-hover wrist frames are required")


def checkpoint_report_name(report, weights):
    report = Path(report)
    digest = hashlib.sha256()
    for file in ("pose.json", "pose.safetensors"):
        with (weights / file).open("rb") as stream:
            digest.update(hashlib.sha256(stream.read()).digest())
    return f"{report.stem}-{digest.hexdigest()[:16]}{report.suffix}"


def evaluate(root, weights, *, tasks=PUBLIC + MOCK, expected_seeds=None):
    model = ScenePerception(weights, device="cpu")
    timings, rows, calibration = defaultdict(list), [], []
    unmatched, unmatched_usable = Counter(), Counter()
    for task in tasks:
        paths = episode_paths(root / task, expected_seeds)
        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        env = catalog.make(task)
        env.render = False
        for path in paths:
            seed = int(path.stem)
            with np.load(path) as archive:
                d = {key: archive[key] for key in archive.files}
            if expected_seeds is not None and model.detector.native_wrist:
                require_native_wrist(path, d)
            frames, joints = d["frames"], d["joints"]
            if "yaws" not in d:
                if any(s.startswith("nut_") for s in d["names"]):
                    env.reset(seed, {"profile": "public"})
                    d["yaws"] = [part_orientation(p.part.shape, env.part_pose(p.name)[1])[1] for p in env.task.parts]
                else:
                    d["yaws"] = [np.arctan2(a[1], a[0]) if s.startswith("bolt_") and
                                 np.linalg.norm(a[:2]) > 0.25 else np.nan
                                 for s, a in zip(d["names"], d["axes"], strict=True)]
            counts = timing(model.calibrate, timings, "calibrate_with_fixture", frames, joints)
            if "cameras" in d and model.detector.metric_offsets:
                calibration.extend(calibration_rows(model, frames, d["cameras"], joints, task, seed, counts))
            if "wrist" in d and model.detector.native_wrist:
                frames = RGBViews(frames, d["wrist"])
            coarse = timing(model.coarse, timings, "coarse", frames, joints)
            extra = set(coarse) - set(d["names"])
            unmatched.update(sku.split("_", 1)[0] for sku in extra)
            unmatched_usable.update(sku.split("_", 1)[0] for sku in extra if coarse[sku].probability >= .50)
            fixture_refined = (timing(model.refine_fixture, timings, "refine_fixture", d["seat_frame"], d["seat_q"])
                               if d["seat_valid"] else model.fixture)
            rows.extend(fixture_rows(model.fixture, d["fixture"], "coarse", task, seed))
            rows.extend(fixture_rows(fixture_refined, d["fixture"], "wrist", task, seed))
            for i, sku in enumerate(d["names"]):
                fit = coarse.get(sku)
                hover_frame = d["hover_frames"][i]
                if "hover_wrist" in d and model.detector.native_wrist:
                    hover_frame = RGBViews(hover_frame, d["hover_wrist"][i])
                refined = (timing(model.refine_part, timings, "refine_part",
                                  hover_frame, d["hover_joints"][i], fit)
                           if fit is not None and d["hover_valid"][i] else fit)
                for stage, estimate in (("coarse", fit), ("wrist", refined)):
                    rows.append(part_row(estimate, d["xyz"][i], d["yaws"][i], stage, sku, task, seed,
                                         stage == "wrist" and refined is not fit))
        env.close()
        print(f"Scored {task}: {len(paths)} episodes", flush=True)
    return dict(rows=rows, timings=timings, unmatched_task_sku=unmatched,
                unmatched_usable=unmatched_usable, calibration=calibration)


def evaluate_recorder(root, weights):
    paths = [path for path in sorted(root.rglob("*.npz"))
             if path.stem.isdigit() and 60651 <= int(path.stem) < 60684]
    if not paths:
        raise ValueError(f"No recorder shards from the excluded seed slice [60651, 60684) under {root}")
    model = ScenePerception(weights, device="cpu")
    timings, rows = defaultdict(list), []
    for path in paths:
        seed = int(path.stem)
        with np.load(path) as data:
            frames = np.stack(np.split(data["imgs"], 3, axis=-1), axis=1)[:, [1, 0, 2]]
            joints = data["props"][:, :6]
            phases = np.asarray(PHASES)[data["phase"]]
            goal, active = data["goal_part"], data["active_goal"]
            sku, names, poses = data["part_id"], data["part_name"], data["part_pose"]
            fixture = data["fixture_pose"][0]
        task = "recorder-heldout"
        timing(model.calibrate, timings, "calibrate_with_fixture", frames[0], joints[0])
        rows.extend(fixture_rows(model.fixture, fixture, "coarse", task, seed))
        seat_views = np.flatnonzero(np.isin(phases, ("lower", "insert")))
        fixture_refined = model.fixture
        if len(seat_views):
            i = seat_views[0]
            fixture_refined = timing(model.refine_fixture, timings, "refine_fixture", frames[i], joints[i])
        rows.extend(fixture_rows(fixture_refined, fixture, "wrist", task, seed))
        for index in np.unique(active[active >= 0]):
            hovering = np.flatnonzero((active == index) & (phases == "hover"))
            if not len(hovering):
                continue
            first, last = hovering[0], hovering[-1]
            part = np.flatnonzero(names[first] == goal[first, index])
            if len(part) != 1:
                raise ValueError(f"{path}: ambiguous active goal part")
            part = part.item()
            label = sku[first, part]
            fit = timing(model.coarse, timings, "coarse", frames[first], joints[first]).get(label)
            refined = timing(model.refine_part, timings, "refine_part", frames[last], joints[last], fit) if fit else None
            for stage, estimate, frame in (("coarse", fit, first), ("wrist", refined, last)):
                truth = poses[frame, part]
                rot = Rotation.from_quat(truth[3:], scalar_first=True).as_matrix()
                _, angle = part_orientation(label.split("_", 1)[0], rot)
                rows.append(part_row(estimate, truth[:3] - BASE, angle, stage, label, task, seed,
                                     stage == "wrist" and refined is not fit))
    print(f"Scored recorder holds: {len(set(r['seed'] for r in rows))} episodes", flush=True)
    return dict(rows=rows, timings=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--task", choices=PUBLIC + MOCK)
    parser.add_argument("--first", type=int, default=50200)
    parser.add_argument("--last", type=int, default=50263)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--recorder", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.task:
        if not 50200 <= args.first <= args.last <= 50263:
            parser.error("use the held-out 50200–50263 range")
        capture(args.task, args.first, args.last, args.cache / args.task)
    else:
        if args.weights is None or args.report is None:
            parser.error("provide weights and report when scoring")
        evaluator = evaluate_recorder if args.recorder else evaluate
        result = evaluator(args.cache, args.weights)
        args.report.write_text(json.dumps(result))
        print(f"Wrote {len(result['rows'])} pose records to {args.report}")


if __name__ == "__main__":
    main()
