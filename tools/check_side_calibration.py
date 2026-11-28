"""Build a fixed-bench RGB reference bank and evaluate it on disjoint a4979fc seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np
from safetensors.numpy import save_file

from rc_engine import cell
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

from infra.suite import MOCK, PACK, PUBLIC
from policy.camera_geometry import CAMERAS, calibrated_rig, calibration, project, triangulate
from policy.side_calibration import SIZE, SideCalibrator, unproject
from tools.check_camera_geometry import landmarks

BASE = np.array([0, 0, cell.BASE_Z])


def rig(env):
    return np.stack([calibration(env.data.cam_xpos[env.model.camera(name).id] - BASE,
                                 env.data.cam_xmat[env.model.camera(name).id], env.model.camera(name).fovy[0])
                     for name in CAMERAS])


def images(env):
    return np.stack([env._grab(env.data, name, tuple(SIZE)) for name in CAMERAS])


def static_geometry(model):
    base = model.body("base_link").id
    accepted = []
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name == "table" or geom.name.startswith("pedestal"):
            accepted.append(i)
            continue
        parent = int(geom.bodyid[0])
        while parent and parent != base:
            parent = int(model.body_parentid[parent])
        if parent == base:
            accepted.append(i)
    return accepted


def build(catalog, path):
    bank = defaultdict(list)
    env = catalog.make(PUBLIC[0])
    env.configure_episode("three_view", 1200)
    env.render = False
    try:
        for seed in range(50300, 50310):
            env.reset(seed, {"profile": "public"})
            cameras = rig(env)
            for view in (0, 2):
                name = CAMERAS[view]
                rgb = env._grab(env.data, name, tuple(SIZE))
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                renderer = env._renderer(*SIZE)
                renderer.enable_segmentation_rendering()
                seg = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                fixed_geom = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 0], static_geometry(env.model))
                mask = cv2.erode(fixed_geom.astype(np.uint8), np.ones((7, 7), np.uint8))
                corners = cv2.goodFeaturesToTrack(gray, 90, 0.012, 7, mask=mask)
                fixed = np.full((90, 2), np.nan)
                xyz = np.full((90, 3), np.nan)
                if corners is not None:
                    xy = corners.reshape(-1, 2)
                    x, y = xy.astype(int).T
                    fixed[:len(xy)] = xy
                    xyz[:len(xy)] = unproject(xy, depth[y, x], cameras[view])
                bank[f"{name}_rgb"].append(gray)
                bank[f"{name}_xy"].append(fixed)
                bank[f"{name}_xyz"].append(xyz)
            print(f"Bench reference: {seed}", flush=True)
    finally:
        env.close()
    save_file({key: np.stack(values) for key, values in bank.items()}, str(path))


def evaluate(catalog, calibrator, first, last, tasks):
    result = defaultdict(list)
    for task in tasks:
        env = catalog.make(task)
        env.configure_episode("three_view", 1200)
        env.render = False
        try:
            for seed in range(first, last + 1):
                env.reset(seed, {"profile": "public"})
                truth = rig(env)
                frames = images(env)
                start = time.perf_counter()
                delta, counts = calibrator.estimate(frames)
                ms = (time.perf_counter() - start) * 1000
                estimated = calibrated_rig(env.data.qpos[:6], delta)
                points = np.array(list(landmarks(env, env.data).values())) - BASE
                for index in (0, 2):
                    a, visible = project(points, truth[index])
                    b, _ = project(points, estimated[index])
                    rot = truth[index, 3:12].reshape(3, 3).T @ estimated[index, 3:12].reshape(3, 3)
                    result[CAMERAS[index]].append({
                        "task": task, "seed": seed, "inliers": counts[index // 2], "ms": ms,
                        "position_mm": float(np.linalg.norm(truth[index, :3] - estimated[index, :3]) * 1000),
                        "angle_deg": float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(rot)[0]))),
                        "pixel_error": np.linalg.norm((a[visible] - b[visible]) * SIZE, axis=1).tolist(),
                    })
                for point in points:
                    obs = [project(point, truth[i]) for i in (0, 2)]
                    if all(visible for _, visible in obs):
                        p = triangulate(np.stack([xy for xy, _ in obs]), estimated[[0, 2]], np.ones(2))
                        if p is not None:
                            result["3d_mm"].append(float(np.linalg.norm(p - point) * 1000))
        finally:
            env.close()
        print(f"Calibrated {task}, {last - first + 1} seeds", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--first", type=int, default=50200)
    parser.add_argument("--last", type=int, default=50263)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--task", choices=PUBLIC + MOCK)
    args = parser.parse_args()
    if not 50200 <= args.first <= args.last <= 50263:
        parser.error("use the disjoint 50200–50263 evaluation range")
    cv2.setNumThreads(1)
    args.weights.mkdir(parents=True, exist_ok=True)
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    if args.build:
        build(catalog, args.weights / "bench_calibration.safetensors")
    tasks = (args.task,) if args.task else PUBLIC if args.public_only else PUBLIC + MOCK
    rows = evaluate(catalog, SideCalibrator(args.weights), args.first, args.last, tasks)
    args.report.write_text(json.dumps(rows))
    for side in ("left", "right"):
        fits = rows[side]
        pct = lambda values: np.round(np.quantile(values, [0.5, 0.9]), 3).tolist()
        print(side, f"{sum(bool(r['inliers']) for r in fits)}/{len(fits)} fit",
              {key: pct([r[key] for r in fits]) for key in ("position_mm", "angle_deg", "ms")},
              "pixels", pct([px for row in fits for px in row["pixel_error"]]))
    print("side triangulation mm", np.quantile(rows["3d_mm"], [0.5, 0.9]).tolist())


if __name__ == "__main__":
    main()
