"""Perception-driven execution of the shared manipulation skills."""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
from PIL import Image
from rc_sdk.policy import Policy

from perception.geometry import (
    backproject_to_plane,
    camera_intrinsics,
    fit_fixture_pose,
    load_fixture_geometry,
    load_part_geometry,
    part_resting_height,
    project_world,
    triangulate_pixels,
)
from policy.skills import PartGeometry, PerceivedWorld, SkillController, StepFeedback

CAMERAS = ("wrist", "left", "right")
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
PEAK_THRESHOLD = 0.25
MAX_REPROJECTION_PX = 18.0
JOINT_LIMIT = 0.05


def _decode_heatmaps(logits):
    count, keypoints, height, width = logits.shape
    flat = logits.flatten(-2)
    peak_logits, indices = flat.max(dim=-1)
    x0 = indices.remainder(width)
    y0 = indices // width
    offsets = __import__("torch").arange(-2, 3, device=logits.device)
    dx = offsets.view(1, 1, 1, 5).expand(count, keypoints, 5, 5)
    dy = offsets.view(1, 1, 5, 1).expand(count, keypoints, 5, 5)
    xx = (x0[:, :, None, None] + dx).clamp(0, width - 1)
    yy = (y0[:, :, None, None] + dy).clamp(0, height - 1)
    n_idx = __import__("torch").arange(count, device=logits.device).view(count, 1, 1, 1).expand_as(xx)
    k_idx = __import__("torch").arange(keypoints, device=logits.device).view(1, keypoints, 1, 1).expand_as(xx)
    local = logits[n_idx, k_idx, yy, xx].flatten(-2)
    weights = __import__("torch").softmax(local, dim=-1)
    px = (weights * xx.flatten(-2)).sum(-1) * 4.0
    py = (weights * yy.flatten(-2)).sum(-1) * 4.0
    return np.stack((px.cpu().numpy(), py.cpu().numpy()), axis=-1), \
        __import__("torch").sigmoid(peak_logits).cpu().numpy()


def _yaw_quat(yaw):
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


class PolicyExecutor:
    """Action coroutine that resumes only when the next observation arrives."""

    stall_from_q = True
    reobserve_enabled = True

    def __init__(self, joint_pos):
        self.target_q = np.asarray(joint_pos, dtype=np.float64).copy()
        self.measured_q = self.target_q.copy()
        self.reobserving = False
        self.gripper = 1.0
        self.done = False

    def send(self, dq, grip, *, noisy=False):
        delta = np.clip(np.asarray(dq, dtype=np.float64), -JOINT_LIMIT, JOINT_LIMIT)
        self.target_q += delta
        self.gripper = float(np.clip(grip, 0.0, 1.0))
        observation = yield {
            "type": "joint_delta",
            "values": delta.astype(float).tolist(),
            "gripper": self.gripper,
        }
        proprio = observation.get("proprio") or {}
        self.measured_q = np.asarray(proprio.get("joint_pos", self.target_q), dtype=np.float64)
        stalled = bool(np.max(np.abs(self.measured_q - self.target_q)) > 0.035)
        return StepFeedback(self.measured_q.copy(), stalled=stalled,
                            done=bool(self.done))


class PerceiveExpertPolicy(Policy):
    def load(self) -> None:
        import torch

        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        perception_dir = root / "perception"
        checkpoint = torch.load(perception_dir / "keypoint_model.pt",
                                map_location="cpu", weights_only=True)
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(4)
        from perception.keypoint_net import KeypointNet

        self.keypoint_names = list(checkpoint["keypoint_names"])
        self.keypoint_index = {name: i for i, name in enumerate(self.keypoint_names)}
        self.net = KeypointNet(len(self.keypoint_names), pretrained=False)
        self.net.load_state_dict(checkpoint["state_dict"])
        self.net.to(self.device).eval()
        self.episode_id = None
        self.fixture = load_fixture_geometry(perception_dir / "fixture_geometry.json")
        self.part_geometry_data = load_part_geometry(perception_dir / "part_geometry.json")["parts"]
        self.fastener_manifest = json.loads((perception_dir / "fastener_manifest.json").read_text())
        camera_data = json.loads((perception_dir / "camera_geometry.json").read_text())["cameras"]
        self.camera_static = {
            name: (np.asarray(camera["position"], dtype=np.float64),
                   np.asarray(camera["rotation"], dtype=np.float64).reshape(3, 3),
                   np.asarray(camera["intrinsics"], dtype=np.float64))
            for name, camera in camera_data.items()
        }
        model_path = root / "kinematics" / "robot.xml"
        if not model_path.is_file():
            raise RuntimeError(f"{model_path} is missing from the weight snapshot")
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.palm_site = self.model.site("gripperframe").id
        self.wrist_camera = self.model.camera("wrist").id
        self.arm_qpos = [int(self.model.jnt_qposadr[self.model.joint(name).id])
                         for name in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")]
        self.fixture_local = {
            point["name"]: np.asarray(point["xy"], dtype=np.float64)
            for point in self.fixture["fixture_keypoints"]
        }
        self.seat_geometry = {seat["name"]: seat for seat in self.fixture["seats"]}
        self.part_specs = self._load_part_specs()
        self.world = None
        self.executor = None
        self.skills = None
        self.current_points = None
        self.current_peaks = None
        self.goal_points = None
        self.goal_peaks = None
        self.last_fixture = None
        self.last_part_poses = {}
        self.last_bolts = {}
        self.completed_checks = {}
        self._was_reobserving = False
        self._refine_point_sum = None
        self._refine_peak_sum = None
        self._refine_count = 0
        self.target_sku = None
        self._last_gripper_target = 1.0
        self._carry_offset = None
        self._carry_rotation = None
        self._carry_bolt_offsets = None

    def _reset_episode(self, episode_id):
        self.episode_id = episode_id
        self.world = self.executor = self.skills = None
        self.current_points = self.current_peaks = None
        self.goal_points = self.goal_peaks = None
        self.last_fixture = None
        self.last_part_poses, self.last_bolts = {}, {}
        self.completed_checks = {}
        self._was_reobserving = False
        self._refine_point_sum = self._refine_peak_sum = None
        self._refine_count = 0
        self.target_sku = None
        self._last_gripper_target = 1.0
        self._carry_offset = None
        self._carry_rotation = None
        self._carry_bolt_offsets = None

    def _update_carried_part(self, observation):
        if self._carry_offset is None or self.world is None or self.target_sku is None:
            return
        self.world.set_joint_state(observation["proprio"]["joint_pos"])
        palm_pos, palm_rot = self.world.palm()
        part_pos = palm_pos + palm_rot @ self._carry_offset
        part_rot = palm_rot @ self._carry_rotation
        self.last_part_poses[self.target_sku] = (part_pos, part_rot)
        self.world._part_poses[self.target_sku] = (part_pos, part_rot)
        if self._carry_bolt_offsets is not None:
            bolt_points = {
                key: palm_pos + palm_rot @ offset
                for key, offset in self._carry_bolt_offsets.items()
                if key != "axis"
            }
            bolt_points["axis"] = palm_rot @ self._carry_bolt_offsets["axis"]
            bolt_points["centre"] = part_pos
            self.last_bolts[self.target_sku] = bolt_points
            self.world._bolts[self.target_sku] = bolt_points

    def _track_gripper_action(self, observation, action):
        grip = float(action.get("gripper", 1.0))
        if (self._carry_offset is None and self._last_gripper_target >= 0.5 and grip < 0.5
                and self.world is not None and self.target_sku in self.last_part_poses):
            self.world.set_joint_state(observation["proprio"]["joint_pos"])
            palm_pos, palm_rot = self.world.palm()
            part_pos, part_rot = self.world.part_pose(self.target_sku)
            self._carry_offset = palm_rot.T @ (part_pos - palm_pos)
            self._carry_rotation = palm_rot.T @ part_rot
            points = self.last_bolts.get(self.target_sku)
            self._carry_bolt_offsets = None if points is None else {
                key: palm_rot.T @ value if key == "axis" else palm_rot.T @ (value - palm_pos)
                for key, value in points.items()
            }
        elif self._carry_offset is not None and self._last_gripper_target < 0.5 and grip >= 0.5:
            self._carry_offset = self._carry_rotation = self._carry_bolt_offsets = None
        self._last_gripper_target = grip

    def _load_part_specs(self):
        records = self.fastener_manifest.get("parts", {})
        if isinstance(records, list):
            records = {Path(part["file"]).stem: part for part in records}
        result = {}
        for sku, geometry in self.part_geometry_data.items():
            spec = records.get(sku, {})
            match = re.search(r"m(\d+)(?:x(\d+))?", sku)
            diameter = float(spec.get("diameter", int(match.group(1)) / 1000 if match else 0.02))
            length = float(spec.get("length", int(match.group(2)) / 1000 if match and match.group(2) else 0.0))
            thickness = float(spec.get("thickness", geometry.get("standing_z", 0.01)))
            across_flats = float(spec.get("across_flats", diameter * 0.8))
            result[sku] = PartGeometry(
                shape=str(geometry["shape"]), diameter=diameter, length=length,
                thickness=thickness, across_flats=across_flats,
            )
        return result

    def _wrist_pose(self, joint_pos):
        self.data.qpos[self.arm_qpos] = np.asarray(joint_pos, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        return (
            self.data.cam_xpos[self.wrist_camera].copy(),
            self.data.cam_xmat[self.wrist_camera].reshape(3, 3).copy(),
            camera_intrinsics(float(self.model.cam_fovy[self.wrist_camera]), 640, 360),
        )

    def _camera_poses(self, joint_pos, *, goal=False):
        wrist = self._wrist_pose(HOME_Q if goal else joint_pos)
        return {"wrist": wrist, **self.camera_static}

    def _image_tensor(self, observation, field, cameras):
        frames = []
        for camera in cameras:
            image = Image.open(io.BytesIO(base64.b64decode(observation[field][camera]))).convert("RGB")
            if image.size != (640, 360):
                image = image.resize((640, 360), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
            frames.append((array - MEAN) / STD)
        return self.torch.from_numpy(np.stack(frames)).to(self.device)

    def _infer(self, observation, field, *, wrist_only=False, update_current=True):
        cameras = ("wrist",) if wrist_only else CAMERAS
        images = self._image_tensor(observation, field, cameras)
        with self.torch.inference_mode():
            logits = self.net(images)
        points, peaks = _decode_heatmaps(logits.float())
        if wrist_only and update_current:
            self.current_points[0] = points[0]
            self.current_peaks[0] = peaks[0]
        return points, peaks

    def _triangulate(self, keypoint, points, peaks, cameras, poses, *, required=2):
        pixels, positions, rotations, intrinsics, weights = [], [], [], [], []
        for view_index, camera in enumerate(cameras):
            index = self.keypoint_index.get(keypoint)
            if index is None or peaks[view_index, index] < PEAK_THRESHOLD:
                continue
            pixels.append(points[view_index, index])
            pos, rot, intr = poses[camera]
            positions.append(pos)
            rotations.append(rot)
            intrinsics.append(intr)
            weights.append(float(peaks[view_index, index]))
        if len(pixels) < required:
            return None
        pixels = np.asarray(pixels)
        positions = np.asarray(positions)
        rotations = np.asarray(rotations)
        intrinsics = np.asarray(intrinsics)
        weights = np.asarray(weights)
        estimate = triangulate_pixels(pixels, positions, rotations, intrinsics, weights)
        if estimate is None:
            return None
        errors = []
        for pixel, pos, rot, intr in zip(pixels, positions, rotations, intrinsics):
            projected = project_world(estimate, pos, rot, intr)
            errors.append(float(np.linalg.norm(projected[0] - pixel)) if projected else math.inf)
        inliers = np.asarray(errors) <= MAX_REPROJECTION_PX
        if int(inliers.sum()) >= required and not np.all(inliers):
            estimate = triangulate_pixels(pixels[inliers], positions[inliers], rotations[inliers],
                                          intrinsics[inliers], weights[inliers])
        return estimate

    def _fixture_estimate(self, points, peaks, cameras, poses):
        local, observed, weights = [], [], []
        fixture_points = self.fixture["fixture_keypoints"][:6]
        for view_index, camera in enumerate(cameras):
            pos, rot, intr = poses[camera]
            for point in fixture_points:
                index = self.keypoint_index[point["name"]]
                if peaks[view_index, index] < PEAK_THRESHOLD:
                    continue
                estimate = backproject_to_plane(points[view_index, index], pos, rot, intr,
                                                float(point["z"]))
                if estimate is None:
                    continue
                local.append(point["xy"])
                observed.append(estimate[:2])
                weights.append(float(peaks[view_index, index]))
        if len(local) < 2:
            return self.last_fixture
        fitted = fit_fixture_pose(np.asarray(local), np.asarray(observed), np.asarray(weights),
                                  inlier_threshold_m=0.012)
        if fitted is None:
            return self.last_fixture
        return np.array([fitted["x"], fitted["y"], fitted["yaw"]], dtype=np.float64)

    def _part_estimates(self, points, peaks, cameras, poses):
        poses_out, bolts_out = {}, {}
        for sku, geometry in self.part_geometry_data.items():
            prefix = f"part:{sku}:"
            center = self._triangulate(prefix + "center", points, peaks, cameras, poses)
            if center is None:
                continue
            rotation = np.eye(3)
            if geometry["shape"] == "bolt":
                head = self._triangulate(prefix + "head", points, peaks, cameras, poses)
                tip = self._triangulate(prefix + "tip", points, peaks, cameras, poses)
                if head is not None and tip is not None:
                    tip_axis = tip - head
                    tip_axis /= max(float(np.linalg.norm(tip_axis)), 1e-9)
                    bolts_out[sku] = {
                        "head": head, "under_head": head + tip_axis * 0.012,
                        "tip": tip, "axis": -tip_axis, "centre": center,
                    }
                    x_axis = -tip_axis
                    z_axis = np.array([0.0, 0.0, 1.0])
                    y_axis = np.cross(z_axis, x_axis)
                    if np.linalg.norm(y_axis) > 1e-6:
                        y_axis /= np.linalg.norm(y_axis)
                        z_axis = np.cross(x_axis, y_axis)
                        rotation = np.column_stack((x_axis, y_axis, z_axis))
            elif geometry["shape"] == "nut":
                corner = self._triangulate(prefix + "hex_corner", points, peaks, cameras, poses)
                if corner is not None:
                    direction = corner[:2] - center[:2]
                    if np.linalg.norm(direction) > 1e-4:
                        yaw = math.atan2(float(direction[1]), float(direction[0])) + math.pi / 6
                        rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                                             [math.sin(yaw), math.cos(yaw), 0.0],
                                             [0.0, 0.0, 1.0]])
            resting_class = None
            if geometry["shape"] == "bolt" and sku in bolts_out:
                axis = bolts_out[sku]["tip"] - bolts_out[sku]["head"]
                vertical_fraction = abs(float(axis[2])) / max(float(np.linalg.norm(axis)), 1e-9)
                if vertical_fraction < 0.25:
                    resting_class = 0
                elif vertical_fraction > 0.75:
                    resting_class = 1
            elif geometry["shape"] == "washer":
                resting_class = 0
            if resting_class is not None:
                height = part_resting_height(sku, resting_class, self.part_geometry_data)
                if height is not None:
                    delta_z = float(height - center[2])
                    center = center.copy()
                    center[2] = height
                    if sku in bolts_out:
                        bolts_out[sku] = {
                            key: value + np.array([0.0, 0.0, delta_z]) if key != "axis" else value
                            for key, value in bolts_out[sku].items()
                        }
            poses_out[sku] = (center, rotation)
        if poses_out:
            self.last_part_poses = poses_out
            self.last_bolts.update(bolts_out)
        return self.last_part_poses, self.last_bolts

    def _refine_target_from_wrist(self, poses):
        sku = self.target_sku
        if sku is None or sku not in self.last_part_poses:
            return
        geometry = self.part_geometry_data[sku]
        if geometry["shape"] == "bolt":
            bolt = self.last_bolts.get(sku)
            if bolt is not None and abs(float(bolt["axis"][2])) >= 0.5:
                return
        index = self.keypoint_index.get(f"part:{sku}:center")
        if index is None or self.current_peaks[0, index] < PEAK_THRESHOLD:
            return
        height = part_resting_height(sku, 0, self.part_geometry_data)
        camera_pos, camera_rot, camera_intr = poses["wrist"]
        estimate = backproject_to_plane(
            self.current_points[0, index], camera_pos, camera_rot, camera_intr, height)
        previous = self.last_part_poses[sku][0]
        if estimate is None or np.linalg.norm(estimate[:2] - previous[:2]) > 0.05:
            return
        rotation = self.last_part_poses[sku][1]
        self.last_part_poses[sku] = (estimate, rotation)
        if geometry["shape"] == "bolt":
            head_index = self.keypoint_index.get(f"part:{sku}:head")
            tip_index = self.keypoint_index.get(f"part:{sku}:tip")
            if (head_index is None or tip_index is None
                    or min(self.current_peaks[0, head_index], self.current_peaks[0, tip_index])
                    < PEAK_THRESHOLD):
                return
            head = backproject_to_plane(
                self.current_points[0, head_index], camera_pos, camera_rot, camera_intr, height)
            tip = backproject_to_plane(
                self.current_points[0, tip_index], camera_pos, camera_rot, camera_intr, height)
            if head is None or tip is None:
                return
            axis = tip - head
            axis_length = float(np.linalg.norm(axis))
            if not np.isfinite(axis_length) or axis_length <= 0.005:
                return
            coarse_bolt = self.last_bolts.get(sku)
            coarse_length = (float(np.linalg.norm(coarse_bolt["tip"] - coarse_bolt["head"]))
                             if coarse_bolt is not None else 0.0)
            if coarse_length > 0.005 and not 0.5 * coarse_length <= axis_length <= 1.5 * coarse_length:
                return
            axis /= axis_length
            self.last_bolts[sku] = {
                "head": head, "under_head": head + axis * 0.012, "tip": tip,
                "axis": -axis, "centre": estimate,
            }
            x_axis = -axis
            y_axis = np.cross(np.array([0.0, 0.0, 1.0]), x_axis)
            if np.linalg.norm(y_axis) > 1e-6:
                y_axis /= np.linalg.norm(y_axis)
                rotation = np.column_stack((x_axis, y_axis, np.cross(x_axis, y_axis)))
                self.last_part_poses[sku] = (estimate, rotation)

    def _seat_poses(self):
        if self.last_fixture is None:
            return {}
        x, y, yaw = self.last_fixture
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        result = {}
        for seat in self.fixture["seats"]:
            xy = np.array([x, y]) + rotation @ np.asarray(seat["xy"], dtype=np.float64)
            result[seat["name"]] = (np.array([xy[0], xy[1], seat["top_z"]]), _yaw_quat(yaw))
        def tray_pose(goal, slot=0, slots=1):
            tray_xy = np.array([x, y]) + rotation @ np.asarray(self.fixture["tray"]["center_xy"])
            sku = goal.part
            height = float(self.part_geometry_data[sku]["lying_z"])
            part = self.part_specs[sku]
            part_yaw = yaw + (math.pi / 2 if part.shape == "bolt" else 0.0)
            return np.array([tray_xy[0], tray_xy[1], height]), _yaw_quat(part_yaw)

        result["tray"] = tray_pose
        return result

    def _update_perception(self, observation, *, initial=False):
        joint_pos = np.asarray(observation["proprio"]["joint_pos"], dtype=np.float64)
        poses = self._camera_poses(joint_pos)
        if initial:
            current_points, current_peaks = self._infer(observation, "images")
            self.current_points, self.current_peaks = current_points, current_peaks
            goal_points, goal_peaks = self._infer(observation, "goal")
            self.goal_points, self.goal_peaks = goal_points, goal_peaks
        else:
            points, peaks = self._infer(observation, "images", wrist_only=True)
            if self._was_reobserving:
                if self._refine_point_sum is None:
                    self._refine_point_sum = points[0].copy()
                    self._refine_peak_sum = peaks[0].copy()
                else:
                    self._refine_point_sum += points[0]
                    self._refine_peak_sum += peaks[0]
                self._refine_count += 1
                self.current_points[0] = self._refine_point_sum / self._refine_count
                self.current_peaks[0] = self._refine_peak_sum / self._refine_count
        self.last_fixture = self._fixture_estimate(
            self.current_points, self.current_peaks, CAMERAS, poses)
        part_poses, bolts = self._part_estimates(
            self.current_points, self.current_peaks, CAMERAS, poses)
        if not initial and self._refine_count:
            self._refine_target_from_wrist(poses)
            part_poses, bolts = dict(self.last_part_poses), dict(self.last_bolts)
        if self.world is not None:
            self.world.set_joint_state(joint_pos)
            self.world._part_poses.update(part_poses)
            self.world._bolts.update(bolts)
            self.world.fixture_pose = self.last_fixture
            self.world._seat_poses.update(self._seat_poses())

    def _goal_target(self, sku, instruction):
        poses = self._camera_poses(HOME_Q, goal=True)
        fixture = self._fixture_estimate(self.goal_points, self.goal_peaks, CAMERAS, poses)
        estimate = self._triangulate(f"part:{sku}:center", self.goal_points, self.goal_peaks,
                                     CAMERAS, poses)
        if fixture is None or estimate is None:
            words = instruction.lower()
            return "tray" if "tray" in words else "bore_m30", "lying"
        x, y, yaw = fixture
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[c, s], [-s, c]]) @ (estimate[:2] - np.array([x, y]))
        instruction = instruction.lower()
        candidates = ["tray", *self.seat_geometry]
        centers = {"tray": np.asarray(self.fixture["tray"]["center_xy"], dtype=np.float64)}
        centers.update({name: np.asarray(seat["xy"], dtype=np.float64)
                        for name, seat in self.seat_geometry.items()})
        def goal_cost(name):
            distance = float(np.linalg.norm(local - centers[name]))
            kind = self.seat_geometry.get(name, {}).get("kind", "tray")
            if "tray" in instruction and name != "tray":
                distance += 0.03
            if ("pocket" in instruction or "nut" in instruction) and kind != "hex_pocket":
                distance += 0.03
            if ("hole" in instruction or "bore" in instruction) and kind != "bore":
                distance += 0.03
            return distance

        seat = ("tray" if "tray" in instruction else min(candidates, key=goal_cost))
        pose = "standing" if any(word in instruction for word in ("stand", "upright", "vertical")) else "lying"
        if self.part_geometry_data[sku]["shape"] == "bolt":
            head = self._triangulate(f"part:{sku}:head", self.goal_points, self.goal_peaks,
                                     CAMERAS, poses)
            tip = self._triangulate(f"part:{sku}:tip", self.goal_points, self.goal_peaks,
                                    CAMERAS, poses)
            if head is not None and tip is not None and abs(float((tip - head)[2])) > 0.65 * np.linalg.norm(tip - head):
                pose = "standing"
            elif head is not None and tip is not None:
                pose = "lying"
        return seat, pose

    def _goal_candidates(self, observation):
        instruction = str(observation.get("instruction", ""))
        words = instruction.lower()
        wanted_shape = next((shape for shape in ("bolt", "nut", "washer") if shape in words), None)
        candidates = []
        for sku, geometry in self.part_geometry_data.items():
            if wanted_shape and geometry["shape"] != wanted_shape:
                continue
            index = self.keypoint_index.get(f"part:{sku}:center")
            if index is None:
                continue
            current_peak = float(np.max(self.current_peaks[:, index]))
            if geometry["shape"] == "bolt":
                if sku not in self.last_bolts:
                    continue
                h = self.keypoint_index.get(f"part:{sku}:head")
                t = self.keypoint_index.get(f"part:{sku}:tip")
                if h is None or t is None:
                    continue
                evidence = min(float(np.max(self.current_peaks[:, h])),
                               float(np.max(self.current_peaks[:, t]))
                               )
                current_peak = min(current_peak, evidence)
            if current_peak >= PEAK_THRESHOLD:
                candidates.append((current_peak, sku))
        return candidates

    def _make_world(self, observation):
        candidates = self._goal_candidates(observation)
        if not candidates:
            raise RuntimeError("no instruction-compatible part has confident keypoints")
        _, sku = max(candidates)
        self.target_sku = sku
        goals_seat, pose = self._goal_target(sku, str(observation.get("instruction", "")))
        goal_on = None
        goal = SimpleNamespace(part=sku, seat=goals_seat, pose=pose, on=goal_on)
        seat_poses = self._seat_poses()
        seat_specs = {name: SimpleNamespace(
            kind=("tray" if name == "tray" else
                  "hex_pocket" if spec["kind"] == "hex_pocket" else "hole_vertical"),
        ) for name, spec in self.seat_geometry.items()}
        seat_specs["tray"] = SimpleNamespace(kind="tray")
        part_poses = {key: value for key, value in self.last_part_poses.items()}
        bolts = {key: value for key, value in self.last_bolts.items()}
        goals = [goal]
        self.completed_checks = {}

        def goal_check(target):
            attempts = self.completed_checks.get(target.part, 0)
            self.completed_checks[target.part] = attempts + 1
            return attempts >= 1

        instruction = str(observation.get("instruction", ""))
        self.data.qpos[self.arm_qpos] = np.asarray(observation["proprio"]["joint_pos"], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        self.world = PerceivedWorld(
            part_poses=part_poses, bolts=bolts, goals=goals, seats=seat_specs,
            fixture_pose=self.last_fixture, part_geometries=self.part_specs,
            model=self.model, data=self.data, tip=self.palm_site,
            joint_pos=observation["proprio"]["joint_pos"], instruction=instruction,
            ordered=False, seat_poses=seat_poses, goal_check=goal_check,
        )
        self.executor = PolicyExecutor(observation["proprio"]["joint_pos"])
        self.controller = SkillController(self.world, self.executor)
        self.skills = self.controller.execute(goals)
        return next(self.skills)

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs.get("episode_id") != self.episode_id:
            self._reset_episode(obs.get("episode_id"))
        if self.skills is None:
            self._update_perception(obs, initial=True)
            return self._make_world(obs)
        if self.executor.reobserving:
            if not self._was_reobserving:
                self._refine_point_sum = None
                self._refine_peak_sum = None
                self._refine_count = 0
            self._was_reobserving = True
            self._update_perception(obs)
        else:
            self._was_reobserving = False
            self._refine_point_sum = None
            self._refine_peak_sum = None
            self._refine_count = 0
            self.world.set_joint_state(obs["proprio"]["joint_pos"])
        self._update_carried_part(obs)
        try:
            action = self.skills.send(obs)
        except StopIteration:
            self.executor.done = True
            action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
        self._track_gripper_action(obs, action)
        return action

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        return self._act(obs)
