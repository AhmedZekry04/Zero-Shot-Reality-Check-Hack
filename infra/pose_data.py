"""Self-labelled native-resolution renders for the perception-only experiments."""
from __future__ import annotations

import io
import json
import math
import tarfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

POSE_CLASSES = (
    "lying",
    "head_down_standing",
    "head_up_upright",
    "leaning",
    "nut_on_edge",
    "seated",
)
CAMERA_ROLES = ("wrist", "left", "right")
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 360
HOLDOUT_FAMILY = "multi_nut"
TRAIN_SEED_FIRST = 30000
EVAL_SEED_FIRST = 32000
_CLASS_INDEX = {name: index for index, name in enumerate(POSE_CLASSES)}
_SHAPE_INDEX = {"bolt": 0, "nut": 1, "washer": 2}
_FIXTURE_GEOMETRY = json.loads(
    (Path(__file__).resolve().parents[1] / "perception" / "fixture_geometry.json").read_text()
)
_FIXTURE_KEYPOINTS = _FIXTURE_GEOMETRY["fixture_keypoints"]


def keypoint_names(slots: list[str]) -> list[str]:
    names = [point["name"] for point in _FIXTURE_KEYPOINTS]
    for sku in slots:
        names.append(f"part:{sku}:center")
        if sku.startswith("bolt_"):
            names.extend((f"part:{sku}:head", f"part:{sku}:tip"))
        elif sku.startswith("nut_"):
            names.append(f"part:{sku}:hex_corner")
    return names


def task_family(task_id: str) -> str:
    if not task_id.startswith("train_"):
        return "public"
    return task_id.removeprefix("train_").rsplit("_", 1)[0]


def _image_jpeg(frame: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(output, format="JPEG", quality=90, optimize=True)
    return output.getvalue()


class ShardWriter:
    def __init__(self, directory: Path, prefix: str, shard_size: int = 64):
        self.directory = directory
        self.prefix = prefix
        self.shard_size = shard_size
        self.shard_index = 0
        self.records_in_shard = 0
        self.total_records = 0
        self.split_counts: Counter[str] = Counter()
        self.view_group_counts: Counter[str] = Counter()
        self.tar: tarfile.TarFile | None = None

    def _open(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.prefix}-{self.shard_index:05d}.tar.gz"
        self.tar = tarfile.open(path, mode="w:gz", compresslevel=1)
        self.records_in_shard = 0

    def _add(self, name: str, payload: bytes) -> None:
        assert self.tar is not None
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        info.mtime = 0
        self.tar.addfile(info, io.BytesIO(payload))

    def add(self, record: dict[str, Any], frames: dict[str, np.ndarray]) -> None:
        if self.tar is None:
            self._open()
        record_id = record["id"]
        self._add(f"records/{record_id}/labels.json", json.dumps(record, separators=(",", ":")).encode())
        for camera in CAMERA_ROLES:
            self._add(f"records/{record_id}/{camera}.jpg", _image_jpeg(frames[camera]))
        self.records_in_shard += 1
        self.total_records += 1
        self.split_counts[record["split"]] += 1
        self.view_group_counts[record["view_group"]] += 1
        if self.records_in_shard >= self.shard_size:
            self.close()

    def close(self) -> None:
        if self.tar is not None:
            self.tar.close()
            self.tar = None
            self.shard_index += 1


def _verify_unique_skus(task: Any) -> None:
    parts = (*task.parts, *task.clutter)
    ids = [part.part.part_id for part in parts]
    duplicates = sorted(sku for sku, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"{task.task_id}: kit SKU occurs more than once in a scene: {duplicates}")


def _present_names(env: Any) -> list[str]:
    return [part.name for part in env.task.parts] + list(env.active_clutter)


def _pose_label(shape: str, axis: np.ndarray, rotation: np.ndarray, seated: bool) -> int:
    if seated:
        return _CLASS_INDEX["seated"]
    if shape == "bolt":
        z = float(axis[2])
        if z >= math.cos(math.radians(15)):
            return _CLASS_INDEX["head_down_standing"]
        if z <= -math.cos(math.radians(15)):
            return _CLASS_INDEX["head_up_upright"]
        if abs(z) <= math.sin(math.radians(15)):
            return _CLASS_INDEX["lying"]
        return _CLASS_INDEX["leaning"]
    if shape == "nut" and abs(float(rotation[2, 2])) <= math.sin(math.radians(15)):
        return _CLASS_INDEX["nut_on_edge"]
    return _CLASS_INDEX["lying"]


def _scene_labels(env: Any, data: Any, *, goal_scene: bool, slots: list[str]) -> dict[str, Any]:
    present_names = _present_names(env)
    sku_to_name: dict[str, str] = {}
    for name in present_names:
        sku = env._parts[name].part.part_id
        if sku in sku_to_name:
            raise ValueError(f"{env.task.task_id}: active scene repeats kit SKU {sku!r}")
        sku_to_name[sku] = name

    goal_by_name = {goal.part: goal for goal in env.task.goals}
    fixture = env.fixture_pose
    fixture_yaw = float(fixture.yaw)
    c, s = math.cos(fixture_yaw), math.sin(fixture_yaw)
    present, positions, axes, yaws, pose_classes, shapes = [], [], [], [], [], []
    for sku in slots:
        name = sku_to_name.get(sku)
        if name is None:
            present.append(0)
            positions.append([0.0, 0.0, 0.0])
            axes.append([0.0, 0.0, 0.0])
            yaws.append([0.0, 1.0])
            pose_classes.append(0)
            shapes.append(_SHAPE_INDEX[sku.split("_", 1)[0]])
            continue

        position, rotation = env.part_pose(name, data)
        part = env._parts[name].part
        axis = np.zeros(3, dtype=np.float64)
        yaw = 0.0
        if part.shape == "bolt":
            points = env.bolt_points(name, data)
            world_axis = np.asarray(points["tip"] - points["head"], dtype=np.float64)
            world_axis /= max(float(np.linalg.norm(world_axis)), 1e-12)
            axis = np.array([c * world_axis[0] + s * world_axis[1],
                             -s * world_axis[0] + c * world_axis[1], world_axis[2]])
        elif part.shape == "nut":
            yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0])) - fixture_yaw

        goal = goal_by_name.get(name)
        seated = (goal_scene and goal is not None and goal.pose != "standing"
                  and (bool(goal.on) or bool(goal.seat and goal.seat != "tray")))
        pose_class = _pose_label(part.shape, axis, rotation, seated)
        present.append(1)
        positions.append(position.tolist())
        axes.append(axis.tolist())
        yaws.append([math.sin(6.0 * yaw), math.cos(6.0 * yaw)])
        pose_classes.append(pose_class)
        shapes.append(_SHAPE_INDEX[part.shape])

    relative_positions = []
    for position in positions:
        dx, dy = position[0] - float(fixture.x), position[1] - float(fixture.y)
        relative_positions.append([c * dx + s * dy, -s * dx + c * dy, position[2]])
    return {
        "fixture": [float(fixture.x), float(fixture.y), math.sin(fixture_yaw), math.cos(fixture_yaw)],
        "present": present,
        "positions": positions,
        "relative_positions": relative_positions,
        "axes": axes,
        "yaws": yaws,
        "pose_classes": pose_classes,
        "shapes": shapes,
        "wrist_offset": [0.0, 0.0, 0.0],
        "wrist_offset_valid": 0,
    }


def _camera_diagnostics(env: Any, data: Any) -> dict[str, Any]:
    import mujoco

    result = {}
    for role in CAMERA_ROLES:
        camera_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, role)
        width, height = IMAGE_WIDTH, IMAGE_HEIGHT
        fovy = float(env.model.cam_fovy[camera_id])
        fy = height / (2.0 * math.tan(math.radians(fovy) / 2.0))
        result[role] = {
            "position": data.cam_xpos[camera_id].astype(float).tolist(),
            "rotation": data.cam_xmat[camera_id].reshape(3, 3).astype(float).tolist(),
            "fovy_deg": fovy,
            "intrinsics": [fy, fy, width / 2.0, height / 2.0],
        }
        if role in {"left", "right"}:
            nominal_pos = env._camera_defaults[0][camera_id]
            nominal_quat = env._camera_defaults[1][camera_id]
            nominal_rot = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(nominal_rot, nominal_quat)
            result[role]["nominal_position"] = nominal_pos.astype(float).tolist()
            result[role]["nominal_rotation"] = nominal_rot.reshape(3, 3).astype(float).tolist()
    return result


def project_world(point: np.ndarray, camera: dict[str, Any]) -> tuple[float, float, float] | None:
    """Pinhole projection using MuJoCo's camera-to-world rotation and vertical field of view."""
    position = np.asarray(camera["position"], dtype=np.float64)
    rotation = np.asarray(camera["rotation"], dtype=np.float64).reshape(3, 3)
    camera_point = rotation.T @ (np.asarray(point, dtype=np.float64) - position)
    depth = -float(camera_point[2])
    if depth <= 1e-6:
        return None
    fx, fy, cx, cy = camera["intrinsics"]
    return cx + fx * camera_point[0] / depth, cy - fy * camera_point[1] / depth, depth


def _keypoint_world_points(env: Any, data: Any, slots: list[str]) -> tuple[list[str], list[list[float] | None]]:
    names = keypoint_names(slots)
    points: list[list[float] | None] = []
    for item in _FIXTURE_KEYPOINTS:
        xy = env.fixture_pose.to_world(item["xy"])
        points.append([float(xy[0]), float(xy[1]), float(item["z"])])

    sku_to_name = {
        env._parts[name].part.part_id: name
        for name in _present_names(env)
    }
    for sku in slots:
        name = sku_to_name.get(sku)
        if name is None:
            points.append(None)
            if sku.startswith("bolt_"):
                points.extend((None, None))
            elif sku.startswith("nut_"):
                points.append(None)
            continue
        center, rotation = env.part_pose(name, data)
        points.append(np.asarray(center, dtype=np.float64).tolist())
        part = env._parts[name].part
        if part.shape == "bolt":
            bolt = env.bolt_points(name, data)
            points.extend((np.asarray(bolt["head"], dtype=np.float64).tolist(),
                           np.asarray(bolt["tip"], dtype=np.float64).tolist()))
        elif part.shape == "nut":
            corner = center + rotation @ np.array([part.across_flats / math.sqrt(3.0), 0.0, 0.0])
            points.append(np.asarray(corner, dtype=np.float64).tolist())
    if len(names) != len(points):
        raise ValueError(f"keypoint schema has {len(names)} names but {len(points)} points")
    return names, points


def _keypoint_labels(env: Any, data: Any, slots: list[str]) -> dict[str, Any]:
    names, world_points = _keypoint_world_points(env, data, slots)
    camera_poses = _camera_diagnostics(env, data)
    views = {}
    for camera in CAMERA_ROLES:
        xy, visible, depths = [], [], []
        pose = camera_poses[camera]
        for point in world_points:
            projection = None if point is None else project_world(np.asarray(point), pose)
            in_frame = (projection is not None and 0.0 <= projection[0] < IMAGE_WIDTH
                        and 0.0 <= projection[1] < IMAGE_HEIGHT)
            xy.append([float(projection[0]), float(projection[1])] if in_frame else [0.0, 0.0])
            visible.append(int(in_frame))
            depths.append(float(projection[2]) if in_frame else None)
        views[camera] = {"xy": xy, "visible": visible, "depth_m": depths}
    return {"names": names, "world_points": world_points, "views": views,
            "visibility_rule": "positive camera depth and inside 640x360 frame"}


def _overlay(frame: np.ndarray, labels: dict[str, Any], camera: dict[str, Any],
             slots: list[str], directory: Path, name: str) -> int:
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    colors = ((245, 40, 40), (30, 210, 70), (30, 100, 245), (240, 180, 30),
              (220, 30, 220), (30, 210, 210), (245, 245, 40))
    count = 0
    for index, is_present in enumerate(labels["present"]):
        if not is_present:
            continue
        projection = project_world(np.asarray(labels["positions"][index]), camera)
        if projection is None:
            continue
        x, y, _depth = projection
        if not (0 <= x < IMAGE_WIDTH and 0 <= y < IMAGE_HEIGHT):
            continue
        color = colors[index % len(colors)]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=color, width=3)
        draw.text((x + 7, y - 7), slots[index], fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
        count += 1
    directory.mkdir(parents=True, exist_ok=True)
    image.save(directory / f"{name}.png", format="PNG")
    return count


def _keypoint_overlay(frame: np.ndarray, keypoints: dict[str, Any], camera: str,
                      directory: Path, name: str) -> None:
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    view = keypoints["views"][camera]
    for index, (point, visible) in enumerate(zip(view["xy"], view["visible"])):
        if not visible:
            continue
        x, y = point
        color = (245, 40, 40) if index < len(_FIXTURE_KEYPOINTS) else (30, 220, 80)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(0, 0, 0), width=1)
        draw.text((x + 4, y - 7), str(index), fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
    directory.mkdir(parents=True, exist_ok=True)
    image.save(directory / f"{name}.png", format="PNG")


def _hover_target(env: Any, rng: np.random.Generator) -> tuple[np.ndarray, float, dict[str, Any]]:
    names = _present_names(env)
    goal_candidates = [goal for goal in env.task.goals
                       if goal.seat and goal.seat != "tray" and goal.seat in env.seats]
    if goal_candidates and rng.random() < 0.7:
        goal = goal_candidates[int(rng.integers(0, len(goal_candidates)))]
        seat = env.seats[goal.seat]
        target = np.array([seat.xy[0], seat.xy[1], seat.top_z], dtype=np.float64)
        target_meta = {
            "kind": "seat",
            "seat": goal.seat,
            "sku": env._parts[goal.part].part.part_id,
            "goal_part": goal.part,
            "tolerance_mm": 2.0 if seat.kind == "hole_vertical" else
                            2.5 if seat.kind == "hex_pocket" else None,
        }
    else:
        name = names[int(rng.integers(0, len(names)))]
        target = env.data.xpos[env.part_body[name]].copy()
        target_meta = {
            "kind": "part",
            "seat": None,
            "sku": env._parts[name].part.part_id,
            "goal_part": name,
            "tolerance_mm": None,
        }
    target_meta["world_position"] = target.tolist()
    clearance = float(rng.uniform(0.08, 0.35))
    target_meta["target_pixel_fraction"] = [
        float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8)),
    ]
    target_meta["tool_yaw_rad"] = float(rng.uniform(-math.pi, math.pi))
    tilt = math.radians(float(rng.uniform(0.0, 15.0)))
    tilt_direction = float(rng.uniform(-math.pi, math.pi))
    target_meta["tool_tilt_rad"] = [
        tilt * math.cos(tilt_direction), tilt * math.sin(tilt_direction),
    ]
    return target, clearance, target_meta


def _wrist_offset(env: Any, target: np.ndarray) -> list[float]:
    import mujoco

    mujoco.mj_forward(env.model, env.data)
    rotation = env.data.site_xmat[env.tip].reshape(3, 3)
    return (rotation.T @ (target - env.data.site_xpos[env.tip])).astype(float).tolist()


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    relative = target @ current.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array([relative[2, 1] - relative[1, 2],
                     relative[0, 2] - relative[2, 0],
                     relative[1, 0] - relative[0, 1]])
    if angle < 1e-8:
        return 0.5 * skew
    sine = math.sin(angle)
    if abs(sine) < 1e-7:
        axis = np.linalg.eigh(0.5 * (relative + relative.T))[1][:, -1]
        return axis * angle
    return skew * (0.5 * angle / sine)


def _solve_hover_ik_once(env: Any, target: np.ndarray, clearance: float,
                         target_meta: dict[str, Any], rng: np.random.Generator,
                         *, _placement_attempt: int = 0) -> tuple[np.ndarray, float]:
    import mujoco
    from rc_engine.embodiment import HOME_Q

    model, data = env.model, env.data
    joint_count = 6
    joint_ids = [model.joint(name).id for name in (
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    )]
    qadr = [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
    lo, hi = model.jnt_range[joint_ids].T
    tool_body = model.body("tool0").id
    camera_id = model.camera("wrist").id
    data.qpos[qadr] = HOME_Q
    mujoco.mj_forward(model, data)
    home_rotation = data.xmat[tool_body].reshape(3, 3).copy()
    local_camera_rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(local_camera_rotation, model.cam_quat[camera_id])
    local_camera_rotation = local_camera_rotation.reshape(3, 3)
    tool_yaw = float(target_meta["tool_yaw_rad"])
    tilt_x, tilt_y = target_meta["tool_tilt_rad"]
    c, s = math.cos(tool_yaw), math.sin(tool_yaw)
    yaw_rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(tilt_x), -math.sin(tilt_x)],
                   [0.0, math.sin(tilt_x), math.cos(tilt_x)]])
    ry = np.array([[math.cos(tilt_y), 0.0, math.sin(tilt_y)], [0.0, 1.0, 0.0],
                   [-math.sin(tilt_y), 0.0, math.cos(tilt_y)]])
    desired_rotation = yaw_rotation @ home_rotation @ rx @ ry
    desired_camera_rotation = desired_rotation @ local_camera_rotation
    fovy = float(model.cam_fovy[camera_id])
    focal = IMAGE_HEIGHT / (2.0 * math.tan(math.radians(fovy) / 2.0))
    target_u = target_meta["target_pixel_fraction"][0] * IMAGE_WIDTH
    target_v = target_meta["target_pixel_fraction"][1] * IMAGE_HEIGHT
    camera_ray = np.array([(target_u - IMAGE_WIDTH / 2.0) / focal,
                           -(target_v - IMAGE_HEIGHT / 2.0) / focal, -1.0])
    world_ray = desired_camera_rotation @ camera_ray
    if world_ray[2] >= -1e-4:
        raise RuntimeError("requested wrist view does not point toward the target")
    camera_origin = target - world_ray * (clearance / -float(world_ray[2]))
    desired_position = camera_origin - desired_rotation @ model.cam_pos[camera_id]
    best_q = np.asarray(HOME_Q, dtype=np.float64)
    best_position_error = math.inf
    best_score = math.inf
    jacp, jacr = (np.zeros((3, model.nv), dtype=np.float64) for _ in range(2))
    for attempt in range(12):
        q = np.asarray(HOME_Q, dtype=np.float64).copy()
        if attempt:
            q += rng.uniform(-0.7, 0.7, joint_count)
        q = np.clip(q, lo + 0.02, hi - 0.02)
        for _ in range(90):
            data.qpos[qadr] = q
            mujoco.mj_forward(model, data)
            position_error = desired_position - data.xpos[tool_body]
            rotation_error = _rotation_error(desired_rotation, data.xmat[tool_body].reshape(3, 3))
            position_norm = float(np.linalg.norm(position_error))
            rotation_norm = float(np.linalg.norm(rotation_error))
            score = position_norm + 0.12 * rotation_norm
            if score < best_score:
                best_position_error, best_score, best_q = position_norm, score, q.copy()
            if position_norm <= 0.004 and rotation_norm <= math.radians(2.0):
                break
            mujoco.mj_jacBody(model, data, jacp, jacr, tool_body)
            jacobian = np.vstack((jacp[:, :joint_count], 0.12 * jacr[:, :joint_count]))
            error = np.concatenate((position_error, 0.12 * rotation_error))
            damped = jacobian @ jacobian.T + 0.001 * np.eye(6)
            delta = jacobian.T @ np.linalg.solve(damped, error)
            q = np.clip(q + np.clip(delta, -0.12, 0.12), lo + 0.02, hi - 0.02)
    data.qpos[qadr] = best_q
    data.ctrl[:joint_count] = best_q
    data.qvel[:joint_count] = 0.0
    mujoco.mj_forward(model, data)
    actual_rotation = data.xmat[tool_body].reshape(3, 3)
    rotation_residual = float(np.linalg.norm(_rotation_error(desired_rotation, actual_rotation)))
    camera_position = data.cam_xpos[camera_id]
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3)
    tool_approach = actual_rotation[:, 2]
    tilt_deg = math.degrees(math.acos(float(np.clip(-tool_approach[2], -1.0, 1.0))))
    camera_height = float(camera_position[2] - target[2])
    camera_info = _camera_diagnostics(env, data)["wrist"]
    projected = project_world(target, camera_info)
    if best_position_error > 0.02 or rotation_residual > math.radians(5.0):
        raise RuntimeError(f"engine-model pose IK missed hover target: {best_position_error:.3f} m, "
                           f"{math.degrees(rotation_residual):.1f} deg")
    if not 0.08 <= camera_height <= 0.35 or tilt_deg > 15.5:
        raise RuntimeError(f"wrist hover pose outside height/tilt limits: {camera_height:.3f} m, "
                           f"{tilt_deg:.1f} deg")
    if projected is None or not (0.2 * IMAGE_WIDTH <= projected[0] <= 0.8 * IMAGE_WIDTH
                                 and 0.2 * IMAGE_HEIGHT <= projected[1] <= 0.8 * IMAGE_HEIGHT):
        if _placement_attempt < 5:
            if projected is None:
                corrected = rng.uniform(0.3, 0.7, size=2)
            else:
                requested = np.asarray(target_meta["target_pixel_fraction"], dtype=np.float64)
                actual = np.asarray(projected[:2], dtype=np.float64) / np.array([IMAGE_WIDTH, IMAGE_HEIGHT])
                corrected = np.clip(requested + requested - actual, 0.23, 0.77)
                if np.allclose(corrected, requested):
                    corrected = rng.uniform(0.3, 0.7, size=2)
            target_meta["target_pixel_fraction"] = corrected.tolist()
            return _solve_hover_ik_once(env, target, clearance, target_meta, rng,
                                       _placement_attempt=_placement_attempt + 1)
        actual_pixel = None if projected is None else projected[:2]
        raise RuntimeError(
            "hover target fell outside the central 60% of the wrist frame after placement retries: "
            f"requested={target_meta['target_pixel_fraction']}, actual={actual_pixel}"
        )
    target_meta["actual_camera_height_m"] = camera_height
    target_meta["actual_tool_tilt_deg"] = tilt_deg
    target_meta["actual_target_pixel"] = [float(projected[0]), float(projected[1])]
    return best_q, best_position_error


def _solve_hover_ik(env: Any, target: np.ndarray, clearance: float,
                    target_meta: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, float]:
    last_error: RuntimeError | None = None
    target = np.asarray(target, dtype=np.float64)
    for target_attempt in range(3):
        if target_attempt:
            target, clearance, replacement = _hover_target(env, rng)
            target_meta.clear()
            target_meta.update(replacement)
        for pose_attempt in range(4):
            if pose_attempt:
                clearance = float(rng.uniform(0.08, 0.35))
                target_meta["target_pixel_fraction"] = [
                    float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8)),
                ]
                target_meta["tool_yaw_rad"] = float(rng.uniform(-math.pi, math.pi))
                tilt = math.radians(float(rng.uniform(0.0, 15.0)))
                tilt_direction = float(rng.uniform(-math.pi, math.pi))
                target_meta["tool_tilt_rad"] = [
                    tilt * math.cos(tilt_direction), tilt * math.sin(tilt_direction),
                ]
            try:
                result = _solve_hover_ik_once(env, target, clearance, target_meta, rng)
                target_meta["hover_clearance_m"] = clearance
                target_meta["hover_retry_count"] = target_attempt * 4 + pose_attempt
                return result
            except RuntimeError as error:
                last_error = error
    raise RuntimeError(f"could not solve a reachable wrist hover pose after retries: {last_error}")


def _record(env: Any, seed: int, group: str, data: Any, frames: dict[str, np.ndarray],
            slots: list[str], *, goal_scene: bool, split: str, ik_error_m: float | None = None,
            clearance_m: float | None = None, target_offset: list[float] | None = None,
            target_meta: dict[str, Any] | None = None, room: str | None = None) -> dict[str, Any]:
    labels = _scene_labels(env, data, goal_scene=goal_scene, slots=slots)
    labels["keypoints"] = _keypoint_labels(env, data, slots)
    labels["wrist_offset"] = target_offset or [0.0, 0.0, 0.0]
    labels["wrist_offset_valid"] = int(target_offset is not None)
    return {
        "id": f"{env.task.task_id}-{seed}-{group}",
        "task": env.task.task_id,
        "family": task_family(env.task.task_id),
        "seed": int(seed),
        "split": split,
        "view_group": group,
        "joint_pos": data.qpos[:6].astype(float).tolist(),
        "fixture": labels["fixture"],
        "labels": labels,
        "camera_poses": _camera_diagnostics(env, data),
        "ik_position_error_m": ik_error_m,
        "hover_clearance_m": clearance_m,
        "target": target_meta,
        "room": room,
    }


def generate_experiment(root: Path, train_per_task: int = 120, eval_seeds: int = 16,
                        selected_task_id: str | None = None) -> dict[str, Any]:
    """Render train/eval samples with native 640x360 cameras, saving compressed JPEG shards."""
    from rc_engine.embodiment import HOME_Q
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    from rc_engine.tasks.rooms import ROOM_NAMES
    from rc_engine.tasks.tabletop import KIT, PUBLIC_IDS

    from infra.perception_pack import write_perception_pack

    if train_per_task < 1 or eval_seeds < 1:
        raise ValueError("train_per_task and eval_seeds must be positive")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty; choose a fresh experiment tag")
    root.mkdir(parents=True, exist_ok=True)
    pack_dir = Path("/scratch/perception-training-pack")
    pack_dir.mkdir(parents=True, exist_ok=True)
    catalog = builtin_catalog()
    _pack_path, _declared_ids = write_perception_pack(pack_dir)
    train_ids = load_packs(pack_dir, catalog)
    all_ids = list(PUBLIC_IDS) + train_ids
    train_ids = [task_id for task_id in all_ids if task_family(task_id) != HOLDOUT_FAMILY]
    if selected_task_id is not None:
        if selected_task_id not in all_ids:
            raise ValueError(f"unknown perception task {selected_task_id!r}")
        task_ids = [selected_task_id]
    else:
        task_ids = all_ids
    selected_train_ids = [task_id for task_id in task_ids if task_id in train_ids]
    slots = sorted(KIT)
    train_writer = ShardWriter(root / "train", "train")
    eval_writer = ShardWriter(root / "eval", "eval")
    overlay_dir = root / "overlays"
    train_scene_count = 0
    eval_scene_count = 0
    home_records = wrist_records = goal_records = 0
    ik_errors: list[float] = []
    hover_checks: list[dict[str, Any]] = []
    overlay_written = False
    keypoint_overlay_written = False
    train_seeds = list(range(TRAIN_SEED_FIRST, TRAIN_SEED_FIRST + train_per_task))
    eval_seed_list = list(range(EVAL_SEED_FIRST, EVAL_SEED_FIRST + eval_seeds))
    room_counts: Counter[str] = Counter()
    errors = []

    for task_id in task_ids:
        env = catalog.make(task_id)
        env.render = True
        for scene in env.task_def.scenes:
            _verify_unique_skus(scene)
        if task_id not in train_ids:
            task_train_seeds: list[int] = []
        else:
            task_train_seeds = train_seeds
        try:
            for split, seeds in (("train", task_train_seeds), ("eval", eval_seed_list)):
                for seed in seeds:
                    room_code = zlib.crc32(task_id.encode()) & 0xFFFFFFFF
                    room = ROOM_NAMES[(seed + room_code) % len(ROOM_NAMES)]
                    room_counts[f"{split}:{room}"] += 1
                    obs = env.reset(seed, {"profile": "public", "room": room})
                    if set(obs.images) != set(CAMERA_ROLES):
                        raise ValueError(f"{task_id}: reset images are not the native three-view frames")
                    if any(frame.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) for frame in obs.images.values()):
                        raise ValueError(f"{task_id}: reset did not render 640x360 RGB frames")
                    if not np.allclose(obs.joint_pos, HOME_Q, atol=1e-5):
                        raise ValueError(f"{task_id}: reset did not leave arm at the home configuration")

                    goal_frames = env.spec.episode_goal.frames()
                    if set(goal_frames) != set(CAMERA_ROLES):
                        raise ValueError(f"{task_id}: goal frame set does not contain the three policy views")
                    if any(frame.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) for frame in goal_frames.values()):
                        raise ValueError(f"{task_id}: goal images are not native 640x360 RGB")

                    current_home_labels = _scene_labels(env, env.data, goal_scene=False, slots=slots)
                    goal_data = env._goal_data
                    goal_labels = _scene_labels(env, goal_data, goal_scene=True, slots=slots)
                    current_home_labels["keypoints"] = _keypoint_labels(env, env.data, slots)
                    goal_labels["keypoints"] = _keypoint_labels(env, goal_data, slots)
                    if not overlay_written and task_id == PUBLIC_IDS[0] and split == "train":
                        for camera in ("left", "right"):
                            camera_data = _camera_diagnostics(env, env.data)[camera]
                            visible = _overlay(obs.images[camera], current_home_labels, camera_data, slots,
                                               overlay_dir, f"{task_id}-{seed}-current-{camera}")
                            if not visible:
                                raise ValueError(f"label projection found no visible parts in {camera} view")
                            goal_camera = _camera_diagnostics(env, goal_data)[camera]
                            goal_visible = _overlay(goal_frames[camera], goal_labels, goal_camera, slots,
                                                    overlay_dir, f"{task_id}-{seed}-goal-{camera}")
                            if not goal_visible:
                                raise ValueError(f"label projection found no visible goal parts in {camera} view")
                        overlay_written = True

                    if split == "train":
                        seed_code = zlib.crc32(task_id.encode()) & 0xFFFFFFFF
                        rng = np.random.default_rng(np.random.SeedSequence([seed, seed_code]))
                        use_home = rng.random() < 0.30
                        if use_home:
                            group, data, frames = "current_home", env.data, obs.images
                            home_records += 1
                        else:
                            target, clearance, target_meta = _hover_target(env, rng)
                            _qpos, ik_error = _solve_hover_ik(env, target, clearance, target_meta, rng)
                            clearance = float(target_meta["hover_clearance_m"])
                            ik_errors.append(ik_error)
                            hover_checks.append({
                                "height_m": target_meta["actual_camera_height_m"],
                                "tilt_deg": target_meta["actual_tool_tilt_deg"],
                                "pixel": target_meta["actual_target_pixel"],
                            })
                            target_offset = _wrist_offset(
                                env, np.asarray(target_meta["world_position"], dtype=np.float64)
                            )
                            current_obs = env._obs()
                            group, data, frames = "current_wrist", env.data, current_obs.images
                            wrist_records += 1
                        record = _record(env, seed, group, data, frames, slots, goal_scene=False,
                                         split=split,
                                         ik_error_m=None if use_home else ik_error,
                                         clearance_m=None if use_home else clearance,
                                         target_offset=None if use_home else target_offset,
                                         target_meta=None if use_home else target_meta, room=room)
                        record["slots"] = slots
                        train_writer.add(record, frames)
                        goal_record = _record(env, seed, "train_goal", goal_data, goal_frames, slots,
                                              goal_scene=True, split=split, room=room)
                        goal_record["labels"] = goal_labels
                        goal_record["slots"] = slots
                        train_writer.add(goal_record, goal_frames)
                        if not keypoint_overlay_written and group == "current_wrist":
                            for camera in CAMERA_ROLES:
                                _keypoint_overlay(
                                    frames[camera], record["labels"]["keypoints"], camera, overlay_dir,
                                    f"keypoints-{task_id}-{seed}-wrist-{camera}",
                                )
                                _keypoint_overlay(
                                    goal_frames[camera], goal_record["labels"]["keypoints"], camera,
                                    overlay_dir, f"keypoints-{task_id}-{seed}-goal-{camera}",
                                )
                            keypoint_overlay_written = True
                        train_scene_count += 1
                    else:
                        home_record = _record(env, seed, "current_home", env.data, obs.images, slots,
                                              goal_scene=False, split=split, room=room)
                        home_record["labels"] = current_home_labels
                        home_record["slots"] = slots
                        eval_writer.add(home_record, obs.images)
                        hover_rng = np.random.default_rng(np.random.SeedSequence([seed, room_code, 3]))
                        target, clearance, target_meta = _hover_target(env, hover_rng)
                        _qpos, ik_error = _solve_hover_ik(
                            env, target, clearance, target_meta,
                            np.random.default_rng(np.random.SeedSequence([seed, room_code, 9])),
                        )
                        clearance = float(target_meta["hover_clearance_m"])
                        ik_errors.append(ik_error)
                        hover_checks.append({
                            "height_m": target_meta["actual_camera_height_m"],
                            "tilt_deg": target_meta["actual_tool_tilt_deg"],
                            "pixel": target_meta["actual_target_pixel"],
                        })
                        target_offset = _wrist_offset(
                            env, np.asarray(target_meta["world_position"], dtype=np.float64)
                        )
                        wrist_obs = env._obs()
                        wrist_record = _record(env, seed, "current_wrist", env.data, wrist_obs.images, slots,
                                               goal_scene=False, split=split, ik_error_m=ik_error,
                                               clearance_m=clearance,
                                               target_offset=target_offset, target_meta=target_meta, room=room)
                        wrist_record["slots"] = slots
                        eval_writer.add(wrist_record, wrist_obs.images)
                        goal_record = _record(env, seed, "goal", goal_data, goal_frames, slots,
                                              goal_scene=True, split=split, room=room)
                        goal_record["labels"] = goal_labels
                        goal_record["slots"] = slots
                        eval_writer.add(goal_record, goal_frames)
                        eval_scene_count += 1
        except BaseException as exc:
            errors.append({"task": task_id, "error": f"{type(exc).__name__}: {exc}"})
            raise
        finally:
            env.close()

    train_writer.close()
    eval_writer.close()
    if (train_writer.split_counts.get("train", 0) != train_writer.total_records
            or any(split != "train" for split in train_writer.split_counts)):
        raise ValueError(f"training shards contain unexpected split labels: {dict(train_writer.split_counts)}")
    if (eval_writer.split_counts.get("eval", 0) != eval_writer.total_records
            or any(split != "eval" for split in eval_writer.split_counts)):
        raise ValueError(f"evaluation shards contain unexpected split labels: {dict(eval_writer.split_counts)}")
    summary = {
        "train": {
            "scene_samples": train_scene_count,
            "records": train_writer.total_records,
            "records_by_view_group": dict(train_writer.view_group_counts),
            "tasks": selected_train_ids,
            "seed_range": [train_seeds[0], train_seeds[-1]],
            "home_current_records": home_records,
            "wrist_current_records": wrist_records,
            "goal_records": train_scene_count,
        },
        "eval": {
            "scene_samples": eval_scene_count,
            "records": eval_writer.total_records,
            "records_by_view_group": dict(eval_writer.view_group_counts),
            "tasks": task_ids,
            "heldout_family": HOLDOUT_FAMILY,
            "seed_range": [eval_seed_list[0], eval_seed_list[-1]],
            "records_by_view": {"current_home": eval_scene_count, "current_wrist": eval_scene_count,
                                "goal": eval_scene_count},
        },
        "slots": slots,
        "keypoint_names": keypoint_names(slots),
        "fixture_geometry": "perception/fixture_geometry.json",
        "pose_classes": list(POSE_CLASSES),
        "resolution": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "jpeg_quality": 90,
        "modal_render_backend": "egl",
        "no_explicit_physics_steps": True,
        "rooms": dict(room_counts),
        "ik_position_error_m": {
            "count": len(ik_errors),
            "median": float(np.median(ik_errors)) if ik_errors else None,
            "p90": float(np.percentile(ik_errors, 90)) if ik_errors else None,
            "max": float(max(ik_errors)) if ik_errors else None,
        },
        "wrist_hover_checks": {
            "count": len(hover_checks),
            "camera_height_m": {
                "min": float(min(item["height_m"] for item in hover_checks)) if hover_checks else None,
                "median": float(np.median([item["height_m"] for item in hover_checks]))
                if hover_checks else None,
                "max": float(max(item["height_m"] for item in hover_checks)) if hover_checks else None,
            },
            "tool_tilt_deg": {
                "median": float(np.median([item["tilt_deg"] for item in hover_checks]))
                if hover_checks else None,
                "p90": float(np.percentile([item["tilt_deg"] for item in hover_checks], 90))
                if hover_checks else None,
                "max": float(max(item["tilt_deg"] for item in hover_checks)) if hover_checks else None,
            },
            "target_pixel_fraction": {
                "u_min": float(min(item["pixel"][0] for item in hover_checks) / IMAGE_WIDTH)
                if hover_checks else None,
                "u_max": float(max(item["pixel"][0] for item in hover_checks) / IMAGE_WIDTH)
                if hover_checks else None,
                "v_min": float(min(item["pixel"][1] for item in hover_checks) / IMAGE_HEIGHT)
                if hover_checks else None,
                "v_max": float(max(item["pixel"][1] for item in hover_checks) / IMAGE_HEIGHT)
                if hover_checks else None,
            },
        },
        "projection_overlays": sorted(path.name for path in overlay_dir.glob("*.png")),
        "errors": errors,
    }
    (root / "dataset.json").write_text(json.dumps(summary, indent=2))
    (root / "ik_position_errors.json").write_text(json.dumps(ik_errors))
    return summary
