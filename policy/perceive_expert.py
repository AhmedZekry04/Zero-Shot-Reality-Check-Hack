"""Perception-driven execution of the shared manipulation skills."""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import re
import traceback
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
from PIL import Image
from PIL import ImageDraw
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
        self.debug_oracle = os.environ.get("RC_DEBUG_ORACLE") == "1"
        self.debug_dir = Path(os.environ.get("RC_DEBUG_DIR", "/scratch/oracle-debug"))
        self.debug_ablation = os.environ.get("RC_DEBUG_ABLATION", "oracle")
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
        self._refine_point_samples = []
        self._refine_peak_samples = []
        self._refine_count = 0
        self.target_sku = None
        self._debug_oracle_state = None
        self._debug_seated_poses = {}
        self._debug_seats = {}
        self._debug_last_gripper = 1.0
        self._debug_saved_closures = set()
        self._debug_perceived_part_poses = {}
        self._debug_perceived_bolts = {}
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
        self._refine_point_samples = []
        self._refine_peak_samples = []
        self._refine_count = 0
        self.target_sku = None
        self._debug_oracle_state = None
        self._debug_seated_poses = {}
        self._debug_seats = {}
        self._debug_last_gripper = 1.0
        self._debug_perceived_part_poses = {}
        self._debug_perceived_bolts = {}
        self._last_gripper_target = 1.0
        self._carry_offset = None
        self._carry_rotation = None
        self._carry_bolt_offsets = None

    def _update_carried_part(self, observation):
        if (self._carry_offset is None or self.world is None or self.target_sku is None
                or (self.debug_oracle and self.debug_ablation == "oracle")):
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

    def _apply_debug_oracle(self, observation):
        if not self.debug_oracle:
            return
        oracle = observation.get("_debug_oracle")
        if not isinstance(oracle, dict):
            raise RuntimeError("oracle debug mode requires harness-provided _debug_oracle data")
        self._debug_oracle_state = oracle
        mode = self.debug_ablation
        modes = {"oracle", "none", "fixture", "part_xy", "part_z", "bolt_axis",
                 "pose_class", "seat_assignment"}
        if mode not in modes:
            raise RuntimeError(f"unknown debug ablation {mode!r}")
        if mode == "none":
            return
        self._debug_seats = oracle["seats"]
        self._debug_seated_poses = {
            sku: (np.asarray(value["position"], dtype=np.float64),
                  np.asarray(value["quaternion"], dtype=np.float64))
            for sku, value in oracle["seated_poses"].items()
        }
        if mode == "fixture":
            self.last_fixture = tuple(float(x) for x in oracle["fixture_pose"])
            return
        if mode == "oracle":
            self.last_fixture = tuple(float(x) for x in oracle["fixture_pose"])
            for sku, name in oracle["sku_to_name"].items():
                truth = oracle["part_poses"][name]
                self.last_part_poses[sku] = (
                    np.asarray(truth["position"], dtype=np.float64),
                    np.asarray(truth["rotation"], dtype=np.float64),
                )
                points = oracle["bolt_points"].get(name)
                if points:
                    self.last_bolts[sku] = {
                        key: np.asarray(value, dtype=np.float64) for key, value in points.items()
                    }
            return
        if self.target_sku is None:
            return
        name = oracle["sku_to_name"].get(self.target_sku)
        if name is None:
            raise RuntimeError(f"oracle has no engine part for SKU {self.target_sku!r}")
        truth = oracle["part_poses"][name]
        truth_pos = np.asarray(truth["position"], dtype=np.float64)
        truth_rot = np.asarray(truth["rotation"], dtype=np.float64)
        perceived = self.last_part_poses.get(self.target_sku)
        points = self.last_bolts.get(self.target_sku)
        truth_points = {
            key: np.asarray(value, dtype=np.float64)
            for key, value in oracle["bolt_points"].get(name, {}).items()
        }
        if mode == "oracle":
            self.last_part_poses[self.target_sku] = (truth_pos, truth_rot)
            if truth_points:
                self.last_bolts[self.target_sku] = truth_points
            self.last_fixture = tuple(float(x) for x in oracle["fixture_pose"])
        elif mode in {"part_xy", "part_z"} and perceived is not None:
            pos, rot = np.asarray(perceived[0]).copy(), np.asarray(perceived[1]).copy()
            delta = np.zeros(3)
            indices = (0, 1) if mode == "part_xy" else (2,)
            for index in indices:
                delta[index] = truth_pos[index] - pos[index]
                pos[index] = truth_pos[index]
            self.last_part_poses[self.target_sku] = (pos, rot)
            if points:
                self.last_bolts[self.target_sku] = {
                    key: value + delta if key != "axis" else value
                    for key, value in points.items()
                }
        elif mode == "bolt_axis" and perceived is not None and truth_points and points:
            pos = np.asarray(perceived[0]).copy()
            center = np.asarray(points.get("centre", perceived[0]), dtype=np.float64)
            truth_center = truth_points["centre"]
            offset = center - truth_center
            self.last_part_poses[self.target_sku] = (pos, truth_rot)
            self.last_bolts[self.target_sku] = {
                key: value + offset if key != "axis" else value
                for key, value in truth_points.items()
            }
        elif mode == "pose_class" and perceived is not None:
            pos = np.asarray(perceived[0]).copy()
            self.last_part_poses[self.target_sku] = (pos, truth_rot)
            if points and truth_points and "axis" in points:
                predicted_axis = np.asarray(points["axis"], dtype=np.float64).copy()
                truth_axis = truth_points["axis"]
                predicted_axis /= max(np.linalg.norm(predicted_axis), 1e-12)
                class_z = 0.0 if abs(truth_axis[2]) < 0.25 else math.copysign(0.35, truth_axis[2])
                horiz = predicted_axis.copy()
                horiz[2] = 0.0
                horiz /= max(np.linalg.norm(horiz), 1e-12)
                axis = horiz * math.sqrt(1.0 - class_z * class_z) + np.array([0.0, 0.0, class_z])
                center = np.asarray(points.get("centre", pos), dtype=np.float64)
                length = float(np.linalg.norm(points["tip"] - points["head"]))
                head = center - 0.5 * length * axis
                tip = center + 0.5 * length * axis
                self.last_bolts[self.target_sku] = {
                    **points, "head": head, "under_head": head + 0.012 * axis,
                    "tip": tip, "axis": axis,
                }

    def _trace_debug_action(self, observation, action):
        oracle = self._debug_oracle_state
        if not self.debug_oracle or oracle is None:
            return action
        seed = int(oracle["seed"])
        step = int(observation.get("step", oracle["step"]))
        record = {
            "event": "action",
            "seed": seed,
            "episode_id": observation.get("episode_id"),
            "step": step,
            "oracle_step": oracle["step"],
            "debug_ablation": self.debug_ablation,
            "sku": self.target_sku,
            "delta": action.get("values"),
            "gripper": action.get("gripper"),
            "reobserving": bool(self.executor.reobserving),
            "observation_q": observation["proprio"]["joint_pos"],
            "measured_q": self.executor.measured_q.tolist(),
            "policy_target_q": self.executor.target_q.tolist(),
            "engine_target_q": oracle["engine_target_q"],
            "engine_measured_q": oracle["engine_measured_q"],
        }
        if self.world is not None and step == 0:
            record["goals"] = [
                {"part": goal.part, "seat": goal.seat, "pose": goal.pose, "on": goal.on}
                for goal in self.world.task.goals
            ]
            record["ordered"] = self.world.task.ordered
            record["candidate_peaks"] = {
                sku: {
                    "current": float(np.max(self.current_peaks[:, self.keypoint_index[f"part:{sku}:center"]])),
                    "goal": float(np.max(self.goal_peaks[:, self.keypoint_index[f"part:{sku}:center"]])),
                }
                for sku in self.part_geometry_data
                if f"part:{sku}:center" in self.keypoint_index
            }
        if self.target_sku in self._debug_perceived_part_poses:
            pos, rot = self._debug_perceived_part_poses[self.target_sku]
            record["perceived_part_pose"] = {"position": pos.tolist(), "rotation": rot.tolist()}
        if self.target_sku in self._debug_perceived_bolts:
            record["perceived_bolt_points"] = {
                key: value.tolist() for key, value in self._debug_perceived_bolts[self.target_sku].items()
            }
        name = oracle["sku_to_name"].get(self.target_sku)
        if name in oracle["part_poses"]:
            record["ground_truth_part_pose"] = oracle["part_poses"][name]
        path = self.debug_dir / f"seed-{seed}-actions.jsonl"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        if (float(action.get("gripper", 1.0)) < 0.5 and self._debug_last_gripper >= 0.5
                and seed not in self._debug_saved_closures):
            self._save_closure_overlay(observation, oracle, seed)
            self._debug_saved_closures.add(seed)
        self._debug_last_gripper = float(action.get("gripper", 1.0))
        return action

    def _save_closure_overlay(self, observation, oracle, seed):
        name = oracle["sku_to_name"].get(self.target_sku)
        if name is None:
            return
        frame = Image.open(io.BytesIO(base64.b64decode(observation["images"]["wrist"]))).convert("RGB")
        draw = ImageDraw.Draw(frame)
        q = np.asarray(observation["proprio"]["joint_pos"], dtype=np.float64)
        camera_pos, camera_rot, camera_intr = self._wrist_pose(q)
        predicted_points, predicted_peaks = self._infer(
            observation, "images", wrist_only=True, update_current=False)
        truth_points = {
            "center": oracle["part_poses"][name]["position"],
            **{key: value for key, value in oracle["bolt_points"].get(name, {}).items()
               if key in ("head", "tip")},
        }
        truth_colors = {"center": "red", "head": "orange", "tip": "yellow"}
        predicted_colors = {"center": "lime", "head": "cyan", "tip": "blue"}
        projected_truth, current_keypoints, keypoint_errors = {}, {}, {}
        indices = {}
        for key in ("center", "head", "tip"):
            index = self.keypoint_index.get(f"part:{self.target_sku}:{key}")
            if index is None:
                continue
            indices[key] = index
            pixel = predicted_points[0, index]
            current_keypoints[key] = {
                "xy": pixel.astype(float).tolist(),
                "peak": float(predicted_peaks[0, index]),
            }
        for key, world in truth_points.items():
            projection = project_world(np.asarray(world), camera_pos, camera_rot, camera_intr)
            if projection is None:
                continue
            x, y = projection[0]
            projected_truth[key] = [float(x), float(y)]
            draw.line((x - 7, y, x + 7, y), fill=truth_colors[key], width=2)
            draw.line((x, y - 7, x, y + 7), fill=truth_colors[key], width=2)
            if key in indices:
                px, py = predicted_points[0, indices[key]]
                draw.ellipse((px - 4, py - 4, px + 4, py + 4),
                             outline=predicted_colors[key], width=2)
                keypoint_errors[key] = float(np.linalg.norm(
                    np.asarray([px, py]) - np.asarray([x, y])))
        draw.rectangle((4, 4, 525, 22), fill="black")
        draw.text((8, 7), "GT cross: center/head/tip red/orange/yellow; model circles lime/cyan/blue",
                  fill="white")
        path = self.debug_dir / f"seed-{seed}-closure.png"
        frame.save(path)
        perceived_pose = self._debug_perceived_part_poses.get(self.target_sku)
        perceived_bolts = self._debug_perceived_bolts.get(self.target_sku)
        ground_truth_pose = oracle["part_poses"][name]
        truth_position = np.asarray(ground_truth_pose["position"], dtype=np.float64)
        perceived_position = (None if perceived_pose is None else
                              np.asarray(perceived_pose[0], dtype=np.float64))
        pose_error = None
        if perceived_pose is not None:
            relative_rotation = np.asarray(perceived_pose[1]) @ np.asarray(ground_truth_pose["rotation"]).T
            cosine = np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0)
            pose_error = {
                "position_xyz_mm": ((perceived_position - truth_position) * 1000.0).tolist(),
                "position_norm_mm": float(np.linalg.norm(perceived_position - truth_position) * 1000.0),
                "rotation_deg": float(math.degrees(math.acos(cosine))),
            }
        fixture_truth = np.asarray(oracle["fixture_pose"], dtype=np.float64)
        fixture_error = None
        if self.last_fixture is not None:
            fixture_estimate = np.asarray(self.last_fixture, dtype=np.float64)
            yaw_error = (fixture_estimate[2] - fixture_truth[2] + math.pi) % (2 * math.pi) - math.pi
            fixture_error = {
                "xy_mm": float(np.linalg.norm(fixture_estimate[:2] - fixture_truth[:2]) * 1000.0),
                "yaw_deg": float(math.degrees(yaw_error)),
            }
        predicted_goal = None
        if self.world is not None and self.world.task.goals:
            goal = next((item for item in self.world.task.goals if item.part == self.target_sku),
                        self.world.task.goals[0])
            predicted_goal = {"seat": goal.seat, "pose": goal.pose}
        goal_truth = next((value for value in oracle["goals"] if value["part"] == self.target_sku), None)
        axis_error = None
        if perceived_bolts is not None and name in oracle["bolt_points"]:
            perceived_axis = perceived_bolts["tip"] - perceived_bolts["head"]
            truth_axis = np.asarray(oracle["bolt_points"][name]["tip"]) - np.asarray(
                oracle["bolt_points"][name]["head"])
            perceived_axis /= max(float(np.linalg.norm(perceived_axis)), 1e-12)
            truth_axis /= max(float(np.linalg.norm(truth_axis)), 1e-12)
            axis_error = float(math.degrees(math.acos(np.clip(perceived_axis @ truth_axis, -1.0, 1.0))))
        used_pose = self.last_part_poses.get(self.target_sku)
        closure = {
            "seed": seed,
            "episode_id": observation.get("episode_id"),
            "step": observation.get("step"),
            "sku": self.target_sku,
            "perceived_part_pose": None if perceived_pose is None else {
                "position": perceived_pose[0].tolist(), "rotation": perceived_pose[1].tolist()},
            "ground_truth_part_pose": ground_truth_pose,
            "perceived_bolt_points": None if perceived_bolts is None else {
                key: value.tolist() for key, value in perceived_bolts.items()},
            "ground_truth_bolt_points": oracle["bolt_points"].get(name),
            "projected_ground_truth_keypoints": projected_truth,
            "perceived_closure_keypoints": current_keypoints,
            "closure_keypoint_error_px": keypoint_errors,
            "perceived_vs_ground_truth": {
                "part_pose": pose_error,
                "bolt_axis_deg": axis_error,
                "fixture_pose": fixture_error,
                "goal_assignment": {
                    "perceived": predicted_goal,
                    "ground_truth": None if goal_truth is None else {
                        "seat": goal_truth["seat"], "pose": goal_truth["pose"], "on": goal_truth["on"]},
                    "seat_match": None if goal_truth is None or predicted_goal is None
                    else predicted_goal["seat"] == goal_truth["seat"],
                },
                "policy_part_pose_used": None if used_pose is None else {
                    "position": np.asarray(used_pose[0]).tolist(),
                    "rotation": np.asarray(used_pose[1]).tolist(),
                },
            },
        }
        with (self.debug_dir / f"seed-{seed}-closure.json").open("w") as stream:
            json.dump(closure, stream, indent=2)

    def _update_perception(self, observation, *, initial=False):
        if self.debug_oracle:
            oracle = observation.get("_debug_oracle")
            if not isinstance(oracle, dict):
                raise RuntimeError("oracle debug mode requires harness-provided _debug_oracle data")
            self._debug_oracle_state = oracle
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
                self._refine_point_samples.append(points[0].copy())
                self._refine_peak_samples.append(peaks[0].copy())
                self._refine_count += 1
                point_samples = np.stack(self._refine_point_samples)
                peak_samples = np.stack(self._refine_peak_samples)
                keypoint_ids = np.arange(peak_samples.shape[1])
                best_ids = np.argmax(peak_samples, axis=0)
                best_points = point_samples[best_ids, keypoint_ids]
                residuals = np.linalg.norm(point_samples - best_points[None, :, :], axis=-1)
                inliers = (peak_samples >= PEAK_THRESHOLD) & (residuals <= 8.0)
                inliers[best_ids, keypoint_ids] = True
                weights = peak_samples * inliers
                weight_sum = np.maximum(weights.sum(axis=0), 1e-8)
                self.current_points[0] = (
                    (point_samples * weights[:, :, None]).sum(axis=0) / weight_sum[:, None])
                self.current_peaks[0] = (
                    (peak_samples * inliers).sum(axis=0) / np.maximum(inliers.sum(axis=0), 1))
        self.last_fixture = self._fixture_estimate(
            self.current_points, self.current_peaks, CAMERAS, poses)
        part_poses, bolts = self._part_estimates(
            self.current_points, self.current_peaks, CAMERAS, poses)
        if not initial and self._refine_count:
            self._refine_target_from_wrist(poses)
            part_poses, bolts = dict(self.last_part_poses), dict(self.last_bolts)
        if self.debug_oracle:
            self._debug_perceived_part_poses = {
                sku: (np.asarray(value[0]).copy(), np.asarray(value[1]).copy())
                for sku, value in part_poses.items()
            }
            self._debug_perceived_bolts = {
                sku: {key: np.asarray(value).copy() for key, value in points.items()}
                for sku, points in bolts.items()
            }
        if self.debug_oracle and self.target_sku is not None:
            self._apply_debug_oracle(observation)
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
        shape = self.part_geometry_data[sku]["shape"]
        instruction = instruction.lower()
        tray_destination = re.search(r"\b(?:in|into|on)\s+(?:the\s+)?tray\b", instruction)
        if fixture is None or estimate is None:
            if tray_destination:
                return "tray", "lying"
            seat_prefix = "hex_" if shape == "nut" else "bore_"
            matching = next((name for name in self.seat_geometry
                             if name.startswith(seat_prefix)
                             and name.split("_", 1)[1] in sku), None)
            if matching:
                return matching, "lying"
            return ("hex_m30" if shape == "nut" else "bore_m30"), "lying"
        x, y, yaw = fixture
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[c, s], [-s, c]]) @ (estimate[:2] - np.array([x, y]))
        candidates = ["tray", *self.seat_geometry]
        centers = {"tray": np.asarray(self.fixture["tray"]["center_xy"], dtype=np.float64)}
        centers.update({name: np.asarray(seat["xy"], dtype=np.float64)
                        for name, seat in self.seat_geometry.items()})
        def goal_cost(name):
            distance = float(np.linalg.norm(local - centers[name]))
            kind = self.seat_geometry.get(name, {}).get("kind", "tray")
            if tray_destination and name != "tray":
                distance += 0.03
            if shape == "nut" and kind != "hex_pocket":
                distance += 0.03
            if shape in {"bolt", "washer"} and ("hole" in instruction or "bore" in instruction) \
                    and kind != "bore":
                distance += 0.03
            return distance

        seat = ("tray" if tray_destination else min(candidates, key=goal_cost))
        if shape == "nut" and not tray_destination and \
                re.search(r"\b(?:matching|pocket)\b", instruction):
            size_match = re.search(r"_m(\d+)", sku)
            matching = f"hex_m{size_match.group(1)}" if size_match else None
            if matching in self.seat_geometry:
                seat = matching
        pose = ("standing" if shape == "bolt" and
                any(word in instruction for word in ("stand", "upright", "vertical")) else "lying")
        if shape == "bolt":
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
        candidates = []
        for sku, geometry in self.part_geometry_data.items():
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

    def _instruction_goal_specs(self, instruction, candidates):
        by_shape = {}
        confidence = {sku: peak for peak, sku in candidates}
        for sku in confidence:
            by_shape.setdefault(self.part_geometry_data[sku]["shape"], []).append(sku)
        goal_confidence = {
            sku: float(np.max(self.goal_peaks[:, self.keypoint_index[f"part:{sku}:center"]]))
            for sku in self.part_geometry_data
            if f"part:{sku}:center" in self.keypoint_index
        }

        def goal_visible(options):
            visible = [sku for sku in options
                       if goal_confidence.get(sku, 0.0) >= PEAK_THRESHOLD]
            return visible or options

        specs, used = [], set()
        pieces = re.split(r"(\b(?:then|before|after|next|and)\b|[;,.])", instruction.lower())
        carry_action = False
        connector = ""
        action_words = re.compile(
            r"\b(?:insert(?:ing)?|seat(?:ing)?|place|placing|put|putting|center(?:ing)?|"
            r"slide|sliding|stand|lay|laying|position|positioning|set|setting)\b")
        relation_words = re.compile(r"\b(?:through|down|onto|on|over|under|with|against)\b")
        for piece in pieces:
            if not piece or not piece.strip():
                continue
            if re.fullmatch(r"\s*(?:then|before|after|next|and|[;,.])\s*", piece):
                connector = piece.strip()
                if connector != "and":
                    carry_action = False
                continue
            text = piece.strip()
            actions = list(action_words.finditer(text))
            if re.search(r"\b(?:leave|keep|avoid)\b", text):
                carry_action = False
                continue
            if actions:
                carry_action = True
            if not carry_action:
                continue
            mentions = list(re.finditer(r"\b(bolt|nut|washer)\b", text))
            for mention in mentions:
                shape = mention.group(1)
                prefix = text[:mention.start()]
                last_relation = max((m.start() for m in relation_words.finditer(prefix)), default=-1)
                last_action = max((m.end() for m in actions if m.end() <= mention.start()), default=-1)
                if last_relation > last_action:
                    continue
                options = by_shape.get(shape, [])
                if not options:
                    continue
                context_start = max(
                    (m.end() for m in re.finditer(r"\b(?:then|before|after|next|and)\b", text[:mention.start()])),
                    default=0,
                )
                context = text[context_start:mention.start()]
                size = re.search(r"\bm\s*(\d{2,3})\b", context)
                if size:
                    sized = [sku for sku in options
                             if re.search(rf"_m{int(size.group(1))}(?:x|$)", sku)]
                    if sized:
                        options = sized
                    options = goal_visible(options)
                elif re.search(r"\b(?:smaller|smallest|shorter|shortest)\b", context):
                    options = goal_visible(options)
                    shorter = bool(re.search(r"\b(?:shorter|shortest)\b", context))
                    def measure(sku):
                        if shorter:
                            length = self.part_geometry_data[sku].get("length")
                            match = re.search(r"_m\d+x(\d+)", sku)
                            return float(length) if length is not None else (
                                float(match.group(1)) if match else 0.0)
                        match = re.search(r"_m(\d+)", sku)
                        return float(match.group(1)) if match else 0.0
                    best = min(measure(sku) for sku in options)
                    options = [sku for sku in options if measure(sku) == best]
                elif re.search(r"\b(?:larger|largest|bigger|biggest|longer|longest)\b", context):
                    options = goal_visible(options)
                    longer = bool(re.search(r"\b(?:longer|longest)\b", context))
                    def measure(sku):
                        if longer:
                            length = self.part_geometry_data[sku].get("length")
                            match = re.search(r"_m\d+x(\d+)", sku)
                            return float(length) if length is not None else (
                                float(match.group(1)) if match else 0.0)
                        match = re.search(r"_m(\d+)", sku)
                        return float(match.group(1)) if match else 0.0
                    best = max(measure(sku) for sku in options)
                    options = [sku for sku in options if measure(sku) == best]
                elif re.search(r"\b(?:nearer|nearest|closer|closest)\b", text):
                    options = goal_visible(options)
                    tray = np.asarray(self.fixture["tray"]["center_xy"], dtype=np.float64)
                    if self.last_fixture is not None:
                        x, y, yaw = self.last_fixture
                        c, s = math.cos(yaw), math.sin(yaw)
                        tray = np.array([x, y]) + np.array([[c, -s], [s, c]]) @ tray
                    def distance(sku):
                        part = self.last_part_poses.get(sku)
                        return (float(np.linalg.norm(np.asarray(part[0])[:2] - tray))
                                if part is not None else float("inf"))
                    options = [min(options, key=distance)]
                else:
                    options = goal_visible(options)
                available = [sku for sku in options if sku not in used]
                if not available:
                    continue
                sku = max(available, key=lambda item: confidence[item])
                end = min((m.start() for m in re.finditer(
                    r"\b(?:then|before|after|next|and)\b|[;,.]", text[mention.end():])),
                    default=len(text) - mention.end()) + mention.end()
                clause = text[:end]
                support = None
                for other in mentions:
                    if other.start() <= mention.end():
                        continue
                    between = text[mention.end():other.start()]
                    if not relation_words.search(between):
                        continue
                    support_options = by_shape.get(other.group(1), [])
                    support_prefix = text[max(0, other.start() - 18):other.start()]
                    support_size = re.search(r"\bm\s*(\d{2,3})\b", support_prefix)
                    if support_size:
                        support_options = [item for item in support_options
                                           if re.search(rf"_m{int(support_size.group(1))}(?:x|$)", item)]
                    support_options = goal_visible(support_options)
                    support = support_options[0] if len(support_options) == 1 else None
                    if support:
                        break
                if support is None and re.search(r"\b(?:through|onto|on|down)\s+it\b", clause):
                    support = specs[-1][0] if specs else None
                specs.append((sku, clause, support))
                used.add(sku)
        return specs

    def _make_world(self, observation):
        candidates = self._goal_candidates(observation)
        oracle_goals = None
        if self.debug_oracle and self.debug_ablation in {"oracle", "seat_assignment"}:
            oracle_goals = self._debug_oracle_state["goals"]
        if not candidates and oracle_goals is None:
            raise RuntimeError("no instruction-compatible part has confident keypoints")
        instruction = str(observation.get("instruction", ""))
        specs = self._instruction_goal_specs(instruction, candidates)
        if oracle_goals is not None:
            specs = [(goal["part"], instruction,
                      next((sku for sku, name in self._debug_oracle_state["sku_to_name"].items()
                            if name == goal["on"]), None))
                     for goal in oracle_goals]
        if not specs:
            _, sku = max(candidates)
            specs = [(sku, instruction, None)]
        self.target_sku = specs[0][0]
        self._apply_debug_oracle(observation)
        goals, goal_poses = [], {}
        for sku, clause, support in specs:
            seat, pose = self._goal_target(sku, clause)
            goal = SimpleNamespace(part=sku, seat=seat, pose=pose, on=support)
            if oracle_goals is not None:
                truth = next(value for value in oracle_goals if value["part"] == sku)
                goal.seat, goal.pose = truth["seat"], truth["pose"]
                goal_poses[sku] = (
                    np.asarray(self._debug_oracle_state["seated_poses"][sku]["position"], dtype=float),
                    np.asarray(self._debug_oracle_state["seated_poses"][sku]["quaternion"], dtype=float),
                )
            elif support is not None:
                estimate = self._triangulate(f"part:{sku}:center", self.goal_points, self.goal_peaks,
                                             CAMERAS, self._camera_poses(HOME_Q, goal=True))
                if estimate is not None:
                    rotation = self.last_part_poses.get(sku, (None, np.eye(3)))[1]
                    goal_poses[sku] = (estimate, rotation)
                goal.seat = None
            goals.append(goal)
        seat_poses = self._seat_poses()
        seat_specs = {name: SimpleNamespace(
            kind=("tray" if name == "tray" else
                  "hex_pocket" if spec["kind"] == "hex_pocket" else "hole_vertical"),
        ) for name, spec in self.seat_geometry.items()}
        seat_specs["tray"] = SimpleNamespace(kind="tray")
        if self.debug_oracle and self._debug_seats:
            seat_specs = {name: SimpleNamespace(**spec) for name, spec in self._debug_seats.items()}
        part_poses = {key: value for key, value in self.last_part_poses.items()}
        bolts = {key: value for key, value in self.last_bolts.items()}
        self.completed_checks = {}

        def goal_check(target):
            attempts = self.completed_checks.get(target.part, 0)
            self.completed_checks[target.part] = attempts + 1
            return attempts >= 1

        instruction = str(observation.get("instruction", ""))
        self.data.qpos[self.arm_qpos] = np.asarray(observation["proprio"]["joint_pos"], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        ordered = bool(oracle_goals is not None and self._debug_oracle_state.get("ordered"))
        ordered = ordered or any(goal.on for goal in goals) or bool(
            re.search(r"\b(?:then|before|first|next)\b", instruction.lower()))
        self.world = PerceivedWorld(
            part_poses=part_poses, bolts=bolts, goals=goals, seats=seat_specs,
            fixture_pose=self.last_fixture, part_geometries=self.part_specs,
            model=self.model, data=self.data, tip=self.palm_site,
            joint_pos=observation["proprio"]["joint_pos"], instruction=instruction,
            ordered=ordered, seat_poses=seat_poses, goal_poses=goal_poses,
            goal_check=goal_check,
        )
        self.executor = PolicyExecutor(observation["proprio"]["joint_pos"])
        self.controller = SkillController(self.world, self.executor)
        self.skills = self.controller.execute(goals)
        return next(self.skills)

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs.get("episode_id") != self.episode_id:
            self._reset_episode(obs.get("episode_id"))
        if self.debug_oracle:
            oracle = obs.get("_debug_oracle")
            if not isinstance(oracle, dict):
                raise RuntimeError("oracle debug mode requires harness-provided _debug_oracle data")
            self._debug_oracle_state = oracle
        if self.skills is None:
            self._update_perception(obs, initial=True)
            return self._trace_debug_action(obs, self._make_world(obs))
        if self.executor.reobserving:
            if not self._was_reobserving:
                self._refine_point_samples = []
                self._refine_peak_samples = []
                self._refine_count = 0
            self._was_reobserving = True
            self._update_perception(obs)
        else:
            self._was_reobserving = False
            self._refine_point_samples = []
            self._refine_peak_samples = []
            self._refine_count = 0
            self.world.set_joint_state(obs["proprio"]["joint_pos"])
            if self.debug_oracle:
                self._apply_debug_oracle(obs)
                self.world._part_poses.update(self.last_part_poses)
                self.world._bolts.update(self.last_bolts)
                self.world.fixture_pose = self.last_fixture
                self.world._seat_poses.update(self._seat_poses())
        self._update_carried_part(obs)
        try:
            action = self.skills.send(obs)
        except StopIteration:
            self.executor.done = True
            action = {"type": "joint_delta", "values": [0.0] * 6,
                      "gripper": self.executor.gripper}
        if self.controller.active_part is not None:
            self.target_sku = self.controller.active_part
        self._track_gripper_action(obs, action)
        return self._trace_debug_action(obs, action)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._act(obs)
        except Exception:
            if self.debug_oracle and self.debug_dir is not None:
                oracle = obs.get("_debug_oracle") or {}
                seed = oracle.get("seed", "unknown")
                path = self.debug_dir / f"seed-{seed}-policy-traceback.log"
                with path.open("a") as stream:
                    stream.write(f"episode_id={obs.get('episode_id')} step={obs.get('step')}\n")
                    traceback.print_exc(file=stream)
            raise
