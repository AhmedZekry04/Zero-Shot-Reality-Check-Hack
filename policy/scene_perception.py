"""Stateful calibration and camera-only coarse/hover scene estimates."""
from dataclasses import dataclass
import os
from pathlib import Path
import re

import cv2
import numpy as np

from .camera_geometry import calibrated_rig, project, triangulate
from .fixture_pose import estimate_fixture, seat_observations
from .instruction_parser import PartObservation
from .keypoints import reconstruct
from .pose_estimator import PoseEstimator, frame_triplet
from .side_calibration import SIZE, SideCalibrator
from .skills import ROBOT_HOME_Q

_NUT_DIMENSIONS = {"nut_m24": (0.036, 0.0215), "nut_m30": (0.046, 0.0256), "nut_m36": (0.055, 0.031)}
_HEX_ANGLES = np.arange(6) * np.pi / 3 + np.pi / 6


@dataclass(frozen=True)
class PartPose:
    part: PartObservation
    axis: np.ndarray
    yaw_rad: float | None
    probability: float


def _nut_yaw(sku, pos, axis, frames, cameras, views):
    dimensions = _NUT_DIMENSIONS.get(sku)
    if dimensions is None or abs(axis[2]) < 0.92:
        return None
    width, thickness = dimensions
    radius = width / np.sqrt(3)
    distances = []
    for i in views:
        camera = cameras[i]
        xy, visible = project(pos, camera)
        if not visible:
            continue
        x, y = (xy * SIZE).astype(int)
        x0, y0 = max(0, x - 25), max(0, y - 25)
        image = frames[i, y0:y+26, x0:x+26]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edge = cv2.Canny(gray, 22, 48)
        if np.count_nonzero(edge) >= 12:
            distances.append((camera, np.array([x0, y0]),
                              cv2.distanceTransform(255 - edge, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)))
    if not distances:
        return None
    angles = np.arange(30) * np.pi / 90
    corners = np.stack((np.cos(angles[:, None] + _HEX_ANGLES), np.sin(angles[:, None] + _HEX_ANGLES)), -1)
    samples = np.concatenate([corners * a + np.roll(corners, 1, axis=1) * (1 - a)
                              for a in (0.2, 0.4, 0.6, 0.8)], axis=1)
    height = np.full((*samples.shape[:2], 1), 0.32 * thickness)
    points = pos + np.concatenate((samples * radius, height), axis=-1)
    costs = []
    for camera, start, distance in distances:
        pixels = (project(points, camera)[0] * SIZE - 0.5 - start).astype(np.float32)
        cost = cv2.remap(distance, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=12)
        costs.append(np.minimum(cost, 8).mean(axis=1))
    mean = np.mean(costs, axis=0)
    best = mean.argmin()
    return float(angles[best]) if mean[best] < 2.5 and np.median(mean) - mean[best] > 0.12 else None


def _part_pose(sku, position, axis, probability, frames, cameras, views):
    kind, size, length = re.fullmatch(r"(bolt|nut|washer)_m(\d+)(?:x(\d+))?", sku).groups()
    angle = float(np.arctan2(axis[1], axis[0])) if kind == "bolt" and np.linalg.norm(axis[:2]) > 0.25 else None
    if kind == "nut":
        angle = _nut_yaw(sku, position, axis, frames, cameras, views)
    return PartPose(PartObservation(sku, kind, int(size), tuple(position), int(length) if length else None),
                    axis, angle, float(probability))


class ScenePerception:
    def __init__(self, weights: Path | None = None, *, device=None):
        weights = Path(weights or os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.calibrator = SideCalibrator(weights)
        self.detector = PoseEstimator(weights, device=device)
        self.correction = None
        self.fixture = None

    def calibrate(self, frames, joints):
        self.correction, counts = self.calibrator.estimate(frames)
        self.fixture = estimate_fixture(frames, self.rig(joints))
        return counts

    def rig(self, joints):
        if self.correction is None:
            raise RuntimeError("calibrate using the episode's first frame before estimating poses")
        return calibrated_rig(joints, self.correction)

    def coarse(self, frames, joints):
        cameras = self.rig(joints)
        xy, confidence, _ = self.detector.landmarks(frames)
        scores, xyz, axis = reconstruct(xy, confidence, cameras, goal=True)
        return {sku: _part_pose(sku, p, a, score, frames, cameras, (0, 2)) for sku, p, a, score
                in zip(self.detector.part_ids, xyz, axis, scores, strict=True) if score >= 0.5}

    def start(self, obs):
        """Calibrate at HOME; pass each PartPose.part and the returned seats to the parser."""
        frames = frame_triplet(obs["images"])
        joints = obs["proprio"]["joint_pos"]
        self.calibrate(frames, joints)
        current = self.coarse(frames, joints)
        seats = seat_observations(self.fixture) if self.fixture is not None else []
        goal = self.coarse(frame_triplet(obs["goal"]), ROBOT_HOME_Q)
        return list(current.values()), seats, list(goal.values())

    def refine_part(self, frames, joints, coarse: PartPose) -> PartPose:
        """Use measured hover joints and exact wrist rays; keep coarse on inconsistent views."""
        sku = coarse.part.part_id
        part = self.detector.part_ids.index(sku)
        cameras = self.rig(joints)
        xy, confidences, _ = self.detector.landmarks(frames)
        points = []
        for pixels, confidence in zip(xy[:, part].transpose(1, 0, 2), confidences[:, part].T, strict=True):
            use = confidence >= 0.45
            if not use[1] or use.sum() < 2:
                return coarse
            weights = confidence * [1., 5., 1.]
            point = triangulate(pixels[use], cameras[use], weights[use])
            if point is None:
                return coarse
            errors = [np.linalg.norm((project(point, c)[0] - pixel) * SIZE)
                      for c, pixel in zip(cameras[use], pixels[use], strict=True)]
            if max(errors) > 6:
                return coarse
            points.append(point)
        axis = points[2] - points[1]
        length = np.linalg.norm(axis)
        if length < 0.012 or np.linalg.norm(points[0] - coarse.part.position) > 0.065:
            return coarse
        return _part_pose(sku, points[0], axis / length, coarse.probability, frames, cameras, (1,))

    def refine_fixture(self, frames, joints):
        """Add a wrist silhouette to the fixed bench cameras while approaching a seat."""
        if self.fixture is None:
            return None
        fitted = estimate_fixture(frames, self.rig(joints), prior=self.fixture, views=(0, 1, 2))
        if fitted is None or np.linalg.norm(fitted[:2] - self.fixture[:2]) > 0.03:
            return self.fixture
        return fitted
