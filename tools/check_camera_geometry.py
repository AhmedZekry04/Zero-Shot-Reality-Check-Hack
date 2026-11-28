"""Audit policy geometry with privileged data from the attached practice engine."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from rc_engine import cell
from rc_engine.cameras import frame_size
from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog

from policy.camera_geometry import CAMERAS, WRIST_MOUNT, calibrated_rig, calibration, camera_rig
from policy.camera_geometry import project, side_corrections, triangulate
from policy.skills import MotionLimiter, ROBOT_HOME_Q, TOOL_MOUNT_YAW, yaw

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
BASE = np.array([0, 0, cell.BASE_Z])
RIGS = ("engine", "policy nominal", "policy oracle side")


def landmarks(env, data):
    points = {}
    for part in env.task.parts:
        xyz, rot = env.part_pose(part.name, data)
        sku = part.part.part_id
        bolt = part.part.shape == "bolt"
        axis = rot[:, 0 if bolt else 2]
        if not bolt and axis[2] < 0:
            axis = -axis
        distance = int(sku.rsplit("x", 1)[1]) / 2000 if bolt else 0.035
        for label, point in zip(("origin", "axis-", "axis+"),
                                (xyz, xyz - distance * axis, xyz + distance * axis), strict=True):
            points[f"{part.name}:{sku}/{label}"] = point
    points["fixture/origin"] = data.mocap_pos[env.fixture_mocap].copy()
    for name, seat in env.seats.items():
        points[f"seat:{name}/mouth" if seat.kind != "tray" else f"seat:{name}/floor"] = np.r_[
            seat.xy, seat.top_z if seat.kind != "tray" else seat.floor_z]
    return points


def engine_projection(points, position, rotation, fovy, size):
    """MuJoCo camera's -Z forward, +Y up; top-left pixel-edge coordinates."""
    width, height = size
    x, y, z = rotation.T @ (points - position).T
    depth = -z
    focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    return np.column_stack((width / 2 + focal * x / depth, height / 2 - focal * y / depth)), depth, focal


def marker_pixels(renderer, points, projected, depth, focal, size):
    """Rasterize isolated fiducials; a part's visible silhouette centroid is not its origin."""
    scene = renderer.scene
    width, height = size
    centers = np.full_like(projected, np.nan)
    pending = list(np.flatnonzero((depth > scene.camera[0].frustum_near)
                                  & ((projected >= 5) & (projected < [width - 5, height - 5])).all(axis=1)))
    renderer.enable_segmentation_rendering()
    try:
        while pending:
            batch, remaining = [], []
            for i in pending:
                if any(np.linalg.norm(projected[i] - projected[j]) < 10 for j in batch):
                    remaining.append(i)
                else:
                    batch.append(i)
            scene.ngeom = len(batch)
            for segid, index in enumerate(batch):
                geom = scene.geoms[segid]
                radius = 3.5 * depth[index] / focal
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                                    points[index], np.eye(3).ravel(), np.ones(4, dtype=np.float32))
                geom.segid, geom.objid, geom.objtype = segid, index, mujoco.mjtObj.mjOBJ_GEOM
            mask = renderer.render()[..., 0]
            for i in batch:
                rows, columns = np.where(mask == i)
                if len(rows):
                    centers[i] = [columns.mean() + 0.5, rows.mean() + 0.5]
            pending = remaining
    finally:
        renderer.disable_segmentation_rendering()
    return centers


def overlay(rgb, names, reference, marker, nominal, calibrated, output):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    legend = "green: engine   white: raster probe   magenta: nominal   cyan: oracle-side"
    draw.rectangle((0, 0, image.width, 18), fill="black")
    draw.text((4, 3), legend, fill="white")
    for i, (u, v) in enumerate(reference):
        if not (1 <= u < image.width - 1 and 1 <= v < image.height - 1):
            continue
        for uv, color, radius in ((nominal[i], "magenta", 4), (calibrated[i], "cyan", 6),
                                  (marker[i], "white", 2), (reference[i], "lime", 1)):
            if np.isfinite(uv).all():
                x, y = uv - 0.5
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color)
        name, anchor = names[i].split("/")
        if not anchor.startswith("axis") and name != "fixture":
            draw.text((u + 6, v + 2), name.split(":")[-1], fill="white", stroke_width=1, stroke_fill="black")
    image.save(output)


def sample(env, data, seed, task, mode, output, rows, poses, overlays):
    points = landmarks(env, data)
    names, xyz = list(points), np.array(list(points.values()))
    model = env.model
    joints = data.qpos[:6].copy()
    engine = np.stack([calibration(data.cam_xpos[model.camera(cam).id] - BASE,
                                   data.cam_xmat[model.camera(cam).id], model.camera(cam).fovy[0])
                       for cam in CAMERAS])
    nominal = camera_rig(joints)
    oracle = calibrated_rig(joints, np.insert(side_corrections(engine), 1, 0, axis=0))
    tool = data.xmat[model.body("tool0").id].reshape(3, 3)
    actual_mount = tool.T @ engine[1, 3:12].reshape(3, 3) @ WRIST_MOUNT.T
    poses.append((task, seed, mode, np.linalg.norm(joints - ROBOT_HOME_Q),
                  np.linalg.norm(engine[1, :3] - nominal[1, :3]) * 1000,
                  np.linalg.norm(actual_mount - yaw(TOOL_MOUNT_YAW)),
                  np.linalg.norm(actual_mount - np.eye(3))))
    rig = dict(zip(RIGS, (engine, nominal, oracle), strict=True))
    projections, rendered, in_frame = [], [], []
    for i, cam in enumerate(CAMERAS):
        size = np.asarray(frame_size(cam))
        pos, rot, fovy = engine[i, :3] + BASE, engine[i, 3:12].reshape(3, 3), engine[i, 12]
        truth, depth, focal = engine_projection(xyz, pos, rot, fovy, size)
        visible = (depth > 0.01) & ((truth >= 0) & (truth < size)).all(axis=1)
        uv = [project(xyz - BASE, cameras[i])[0] * size for cameras in (nominal, oracle)]
        renderer = env._renderer(*size)
        show = seed in overlays
        if show:
            rgb = env._grab(data, cam, tuple(size))
        else:
            renderer.update_scene(data, camera=cam)
        marker = marker_pixels(renderer, xyz, truth, depth, focal, size)
        if show:
            overlay(rgb, names, np.where(visible[:, None], truth, np.nan), marker, *uv,
                    output / f"{task}-{seed}-{mode}-{cam}.png")
        for j in np.flatnonzero(visible):
            marker_ok = np.isfinite(marker[j]).all()
            for label, estimate in zip(RIGS, (truth, *uv), strict=True):
                rows.append((task, seed, mode, names[j], cam, label,
                             np.linalg.norm(estimate[j] - truth[j]),
                             np.linalg.norm(estimate[j] - marker[j]) if marker_ok else None, None))
        projections.append(truth / size)
        rendered.append(marker / size)
        in_frame.append(visible)
    projections, rendered, in_frame = map(np.asarray, (projections, rendered, in_frame))
    for indexes in (*combinations(range(len(CAMERAS)), 2), tuple(range(len(CAMERAS)))):
        views = list(indexes)
        pair = " + ".join(CAMERAS[i] for i in views)
        for j, point in enumerate(xyz - BASE):
            if not in_frame[views, j].all():
                continue
            for label, cameras in rig.items():
                pixel = projections[views, j]
                raster = rendered[views, j]
                weights = np.ones(len(views))
                estimated = triangulate(pixel, cameras[views], weights)
                measured = triangulate(raster, cameras[views], weights) if np.isfinite(raster).all() else None
                rows.append((task, seed, mode, names[j], pair, label, None,
                             np.linalg.norm(measured - point) * 1000 if measured is not None else None,
                             np.linalg.norm(estimated - point) * 1000 if estimated is not None else None))


def states(env, seed):
    env.reset(seed, {"profile": "public"})
    yield "start", env.data
    yield "goal", env._goal_data
    limiter = MotionLimiter()
    for name, request in (("moved_a", [0.02, 0.018, -0.010, 0.012, 0.009, -0.012]),
                          ("moved_b", [-0.013, 0.009, 0.009, -0.009, -0.006, 0.018])):
        for _ in range(12):
            delta = limiter.step(env.target, request)
            result = env.step(JointDelta(tuple(delta), 1.0))
            if result.done or env.protective_stop is not None:
                raise RuntimeError(f"Seed {seed}: motion ended while collecting {name}: {result.limits}")
        yield name, env.data


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def stats(values):
    if not values:
        return "—"
    median, p90 = np.quantile(values, [0.5, 0.9])
    return f"{len(values)}: {median:.4f} / {p90:.4f} / {max(values):.4f}"


def write_tables(path, rows, poses, first, count):
    tables = defaultdict(lambda: defaultdict(list))
    for _, _, mode, point, views, rig, analytic_px, raster, analytic_mm in rows:
        is_pixel = analytic_px is not None
        quantity = "reprojection (px)" if is_pixel else "3D error (mm)"
        anchor = point.rsplit("/", 1)[1]
        point = point.split("/", 1)[0] + ("/axis anchors" if anchor.startswith("axis") else "")
        for source, value in (("engine projection", analytic_px if is_pixel else analytic_mm), ("raster", raster)):
            for group in ("all states", mode) if mode in ("start", "goal") else ("all states", "moved"):
                key = (quantity, source, group, views, point)
                dest = tables[key]
                if value is not None:
                    dest[rig].append(value)
    lines = [
        "# Camera geometry on a4979fc",
        "",
        f"Public variation, both public tasks, seeds {first}–{first + count - 1}, {len(poses)} framesets.",
        "Each cell is N: median / p90 / max; missing values are out of frame, clipped probes or rejected rays.",
        "Each row uses views where the exact point is in frame; this is not an occlusion test.",
        "Engine projection uses MuJoCo's saved camera poses/FOV; raster uses isolated segmented spheres",
        "at each true landmark, not centroids of naturally occluded parts. RGB overlays are unmodified",
        "practice-engine renders before probes. Oracle side uses true side-camera jitter to test the",
        "correction math; that jitter is not an input available to the policy.",
        "",
        f"Wrist center maximum difference: {max(p[4] for p in poses):.3g} mm.",
        f"Wrist mount rotation max matrix error with 7π/8: {max(p[5] for p in poses):.3g}; "
        f"with no yaw: {min(p[6] for p in poses):.3g} (minimum).",
        f"Moved-state joint L2 distance from HOME_Q: "
        f"{min(p[3] for p in poses if p[2].startswith('moved')):.3f}–"
        f"{max(p[3] for p in poses if p[2].startswith('moved')):.3f} rad.",
        "",
        "| Quantity | Reference pixels | States | View(s) | Landmark | " + " | ".join(RIGS) + " |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for key, values in sorted(tables.items()):
        lines.append("| " + " | ".join((*key, *(stats(values[rig]) for rig in RIGS))) + " |")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, default=50000)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--overlays", type=int, nargs="*", default=(50000, 50010))
    args = parser.parse_args()
    if args.count <= 0 or not 50000 <= args.first <= args.first + args.count - 1 <= 59999:
        parser.error("seeds must be in 50000–59999 and count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = builtin_catalog()
    rows, poses = [], []
    for task in TASKS:
        env = catalog.make(task)
        env.configure_episode("three_view", 1200)
        env.render = False
        try:
            for seed in range(args.first, args.first + args.count):
                for mode, data in states(env, seed):
                    sample(env, data, seed, task, mode, args.output, rows, poses, args.overlays)
                print(f"{task}: seed {seed}, four framesets", flush=True)
        finally:
            env.close()
    write_csv(args.output / "geometry.csv",
              ("task", "seed", "state", "landmark", "views", "rig", "analytic_px", "raster_px_or_mm", "analytic_mm"),
              rows)
    write_csv(args.output / "wrist.csv",
              ("task", "seed", "state", "home_joint_distance_rad", "wrist_center_error_mm",
               "wrist_mount_rotation_error", "zero_yaw_rotation_error"), poses)
    write_tables(args.output / "geometry.md", rows, poses, args.first, args.count)
    print(f"Wrote {len(rows)} measurements over {len(poses)} framesets to {args.output}")


if __name__ == "__main__":
    main()
