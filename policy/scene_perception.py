"""Stateful calibration and camera-only coarse/hover scene estimates."""
from dataclasses import dataclass, replace
from itertools import combinations
import os
from pathlib import Path
import re

import cv2
import numpy as np

from .camera_geometry import calibrated_rig, project, triangulate
from .fixture_pose import estimate_fixture, seat_observations
from .goal_difference import goal_differences
from .instruction_parser import PartObservation
from .pose_estimator import PoseEstimator, frame_triplet, standard_frames
from .side_calibration import SIZE, SideCalibrator
from .skills import ROBOT_HOME_Q, TABLE_Z

_NUT_DIMENSIONS = {"nut_m24": (0.036, 0.0215), "nut_m30": (0.046, 0.0256), "nut_m36": (0.055, 0.031)}
_HEX_ANGLES = np.arange(6) * np.pi / 3 + np.pi / 6
_ON_BENCH_Z = (TABLE_Z - 0.009, TABLE_Z + 0.22)
_REFINE_RADIUS = 0.012


@dataclass(frozen=True)
class PartPose:
    part: PartObservation
    axis: np.ndarray | None
    yaw_rad: float | None
    probability: float
    rotation: np.ndarray | None = None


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
    angle = None
    if axis is not None and kind == "bolt" and np.linalg.norm(axis[:2]) > 0.25:
        angle = float(np.arctan2(axis[1], axis[0]))
    if axis is not None and kind == "nut":
        angle = _nut_yaw(sku, position, axis, frames, cameras, views)
    return PartPose(PartObservation(sku, kind, int(size), tuple(position), int(length) if length else None),
                    axis, angle, float(probability))


def _error(point, pixels, cameras):
    return np.array([np.linalg.norm((project(point, cam)[0] - pixel) * SIZE)
                     for cam, pixel in zip(cameras, pixels, strict=True)])


def _center(pixels, confidence, cameras, *, wrist_required=False, prior=None, z_window=_ON_BENCH_Z,
            min_ray_score=0.08, min_peak_score=0.25, residual_limit=3.25, min_views=2, prior_radius=_REFINE_RADIUS):
    """Select a geometrically consistent pair, then use any agreeing third view."""
    best = None
    weight = confidence * ([1., 4., 1.] if wrist_required else [1., 1.5, 1.])
    for i, j in combinations(np.flatnonzero(confidence >= min_ray_score), 2):
        pair = [i, j]
        if max(confidence[pair]) < min_peak_score or (wrist_required and (1 not in pair or confidence[1] < 0.25)):
            continue
        point = triangulate(pixels[pair], cameras[pair], weight[pair])
        if point is None or not np.isfinite(point).all():
            continue
        if not (0.35 < point[0] < 1.02 and -0.53 < point[1] < 0.43 and
                z_window[0] < point[2] < z_window[1]):
            continue
        errors = _error(point, pixels, cameras)
        if max(errors[pair]) > residual_limit:
            continue
        agree = (errors <= residual_limit) & (confidence >= min_ray_score)
        if agree.sum() < min_views:
            continue
        score = float(weight[agree] @ (1 - errors[agree] / 7))
        if best is None or score > best[0]:
            best = score, point, agree
    if best is None:
        return None
    _, point, agree = best
    if agree.sum() == 3:
        updated = triangulate(pixels[agree], cameras[agree], weight[agree])
        if (updated is not None and z_window[0] < updated[2] < z_window[1]
                and np.linalg.norm(updated - point) <= 0.009
                and (residual_limit == 3.25 or max(_error(updated, pixels[agree], cameras[agree])) <= residual_limit)):
            point = updated
    if prior is not None and np.linalg.norm(point - prior) > prior_radius:
        return None
    return point, agree


def _recall_center(pixels, confidence, cameras):
    fit = _center(pixels, confidence, cameras, min_ray_score=.025, min_peak_score=.12,
                  residual_limit=2., min_views=3)
    if fit is None:
        fit = _center(pixels, confidence, cameras, min_ray_score=.025, min_peak_score=.50, residual_limit=1.75)
    return fit


def _axis(pixels, confidence, cameras, support, center, sku):
    endpoints = []
    for k in (1, 2):
        use = support & (confidence[:, k] >= 0.15)
        point = triangulate(pixels[use, k], cameras[use], confidence[use, k])
        if point is None or max(_error(point, pixels[use, k], cameras[use])) > 5:
            return None
        endpoints.append(point)
    length = float(sku.rsplit("x", 1)[1]) / 1000 if sku.startswith("bolt_") else 0.07
    direction = endpoints[1] - endpoints[0]
    span = np.linalg.norm(direction)
    if not 0.40 * length < span < 1.7 * length or np.linalg.norm(np.mean(endpoints, axis=0) - center) > 0.025:
        return None
    axis = direction / span
    return -axis if not sku.startswith("bolt_") and axis[2] < 0 else axis


def _survey_center(pixels, scores, cameras, wrist, prior):
    best = None
    for i, j in combinations(np.flatnonzero(scores >= .10), 2):
        use = [i, j]
        if not any(wrist[use]) or max(scores[use]) < .50:
            continue
        point = triangulate(pixels[use], cameras[use], scores[use])
        if point is None or not (.35 < point[0] < 1.02 and -.53 < point[1] < .43
                                 and _ON_BENCH_Z[0] < point[2] < _ON_BENCH_Z[1]):
            continue
        error = _error(point, pixels, cameras)
        support = (error < 2.5) & (scores >= .10)
        if not support[use].all():
            continue
        agreement = scores[support] @ (1 - error[support] / 5)
        if prior is not None and np.linalg.norm(point - prior) < .030:
            agreement += .25
        weight = scores[support] * np.where(wrist[support], 2., 1.)
        fit = triangulate(pixels[support], cameras[support], weight)
        if (fit is not None and _ON_BENCH_Z[0] < fit[2] < _ON_BENCH_Z[1]
                and np.linalg.norm(fit - point) <= .006):
            point = fit
        rank = (np.count_nonzero(wrist & support), agreement)
        if best is None or rank > best[0]:
            best = (rank, point, support)
    return best


class ScenePerception:
    def __init__(self, weights: Path | None = None, *, device=None):
        weights = Path(weights or os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.calibrator = SideCalibrator(weights)
        self.detector = PoseEstimator(weights, device=device)
        self.native_wrist = self.detector.native_wrist
        self.correction = None
        self.fixture = None

    def calibrate(self, frames, joints):
        frames = standard_frames(frames)
        self.correction, counts = self.calibrator.estimate(frames)
        modes = self.detector.learned_calibration
        selected = [i for i, (name, count) in enumerate(zip(("left", "right"), counts, strict=True))
                    if modes.get(name) == "always" or (modes.get(name) == "fallback" and not count)]
        if selected:
            learned = self.detector.side_correction(frames)
            for i in selected:
                if np.isfinite(learned[i]).all() and np.max(np.abs(learned[i])) <= 2:
                    self.correction[2 * i] = learned[i]
        self.fixture = estimate_fixture(frames, self.rig(joints))
        return counts

    def rig(self, joints):
        if self.correction is None:
            raise RuntimeError("calibrate using the episode's first frame before estimating poses")
        return calibrated_rig(joints, self.correction)

    def coarse(self, frames, joints):
        cameras = self.rig(joints)
        xy, confidence, _ = self.detector.landmarks(frames)
        primary, recovery = [], []
        recover = getattr(self.detector, "recall_decoder", False) is True
        for k, sku in enumerate(self.detector.part_ids):
            center, score = xy[:, k, 0], confidence[:, k, 0]
            fit = _center(center, score, cameras)
            candidates = primary
            if fit is None and recover:
                fit = _recall_center(center, score, cameras)
                candidates = recovery
            if fit is None:
                continue
            p, support = fit
            weight = score[support]
            rank = float(weight.sum() - 0.08 * _error(p, center[support], cameras[support]).sum())
            candidates.append((rank, sku, k, p, support))
        result = {}
        def recovery_rank(row):
            rank, _, k, _, support = row
            return -max(confidence[support, k, 0]), -rank

        selected = sorted(primary, key=lambda row: -row[0]) + sorted(recovery, key=recovery_rank)
        for _, sku, k, p, support in selected:
            if any(other.part.kind == sku.split("_", 1)[0] and np.linalg.norm(p - other.part.position) < 0.025
                   for other in result.values()):
                continue
            axis = _axis(xy[:, k], confidence[:, k], cameras, support, p, sku)
            result[sku] = _part_pose(sku, p, axis, max(confidence[support, k, 0]), standard_frames(frames), cameras,
                                     tuple(np.flatnonzero(support)))
        return result

    def start(self, obs):
        """Calibrate at HOME; pass each PartPose.part and the returned seats to the parser."""
        native_wrist = getattr(self, "native_wrist", False)
        frames = frame_triplet(obs["images"], native_wrist=native_wrist)
        joints = obs["proprio"]["joint_pos"]
        self.calibrate(frames, joints)
        current = self.coarse(frames, joints)
        seats = seat_observations(self.fixture) if self.fixture is not None else []
        goal_frames = frame_triplet(obs["goal"], native_wrist=native_wrist)
        goal = self.coarse(goal_frames, ROBOT_HOME_Q)
        self._home_views = standard_frames(frames), standard_frames(goal_frames), self.rig(joints)
        views = (0, 1, 2) if np.max(np.abs(np.asarray(joints) - ROBOT_HOME_Q)) < .01 else (0, 2)
        self.goal_motion = goal_differences(
            standard_frames(frames), standard_frames(goal_frames), self.rig(joints),
            {name: pose.part for name, pose in current.items()},
            {name: pose.part for name, pose in goal.items()}, views,
        )
        return list(current.values()), seats, list(goal.values())

    def survey(self, views, current, goal):
        """Fuse guarded wrist survey frames with the side views, keeping confirmed HOME detections."""
        if not views:
            return current
        samples = [(self.detector.landmarks(frames), self.rig(joints)) for frames, joints in views]
        _, cameras = samples[-1]
        wrist = np.array([False, False, *([True] * len(samples))])
        cameras = np.stack([cameras[0], cameras[2], *(rig[1] for _, rig in samples)])
        found = {pose.part.part_id: pose for pose in current}
        recovered = []
        frames = standard_frames(views[-1][0])
        for k, sku in enumerate(self.detector.part_ids):
            side = [max((data for data, _ in samples), key=lambda d: d[1][i, k, 0])
                    for i in (0, 2)]
            pixels = np.stack([side[0][0][0, k], side[1][0][2, k],
                               *(data[0][1, k] for data, _ in samples)])
            scores = np.stack([side[0][1][0, k], side[1][1][2, k],
                               *(data[1][1, k] for data, _ in samples)])
            existing = found.get(sku)
            prior = existing.part.position if existing is not None else None
            fit = _survey_center(pixels[:, 0], scores[:, 0], cameras, wrist, prior)
            if fit is None:
                continue
            rank, point, support = fit
            # The most recent frame triplet is left/wrist/right; only its wrist has index 1.
            axis = _axis(pixels, scores, cameras, support, point, sku)
            latest_rig = samples[-1][1]
            pose = _part_pose(sku, point, axis, max(scores[support, 0]), frames, latest_rig,
                              (1,) if support[-1] else ())
            if existing is not None and np.linalg.norm(point - prior) < .035:
                pose = replace(pose, axis=existing.axis if axis is None else axis,
                               yaw_rad=existing.yaw_rad if pose.yaw_rad is None else pose.yaw_rad)
            recovered.append((rank, pose))
        home, goal_frames, home_rig = self._home_views
        expected = {pose.part.part_id: pose.part for pose in goal}
        for _, pose in sorted(recovered, key=lambda item: item[0], reverse=True):
            sku = pose.part.part_id
            evidence = goal_differences(home, goal_frames, home_rig, {sku: pose.part}, expected, (0, 2))
            if evidence.get(sku) is False and self.goal_motion.get(sku) is True:
                continue
            if any(other != sku and item.part.kind == pose.part.kind and
                   np.linalg.norm(np.subtract(item.part.position, pose.part.position)) < .025
                   for other, item in found.items()):
                continue
            found[sku] = pose
        updated_motion = goal_differences(home, goal_frames, home_rig,
                                          {sku: pose.part for sku, pose in found.items()}, expected, (0, 2))
        self.goal_motion = self.goal_motion | updated_motion
        return list(found.values())

    def survey_regions(self):
        """Use changed RGB regions to aim a wrist observation at the bench."""
        current, goal, cameras = self._home_views
        height, width = current.shape[1:3]
        x, y = np.meshgrid(np.arange(.43, .88, .008), np.arange(-.49, .34, .008))
        points = np.stack((x, y, np.full_like(x, TABLE_Z + .02)), axis=-1)
        view_support = []
        for i in (0, 2):
            changed = np.max(cv2.absdiff(current[i], goal[i]), axis=-1) > 20
            fraction = cv2.blur(changed.astype(np.float32), (5, 5))
            uv, visible = project(points, cameras[i])
            pixels = (uv * [width, height] - .5).astype(np.float32)
            view_support.append(cv2.remap(fraction, pixels, None, cv2.INTER_LINEAR) * visible)
        support = np.minimum(*view_support)
        centers = []
        for _ in range(2):
            idx = np.unravel_index(support.argmax(), support.shape)
            if support[idx] < .2:
                break
            center = points[idx][:2]
            centers.append(center)
            support[np.linalg.norm(points[..., :2] - center, axis=-1) < .10] = 0.
        return centers

    def resurvey(self, views, current, goal):
        if not views:
            return current
        # A fresh two-view fit including the wrist can disambiguate co-located sizes.
        fresh = self.survey(views, [], goal)
        fresh_ids = {p.part.part_id for p in fresh}
        for old in current:
            if old.part.part_id in fresh_ids:
                continue
            conflict = any(p.part.kind == old.part.kind and
                           np.linalg.norm(np.subtract(p.part.position, old.part.position)) < .025
                           for p in fresh)
            if not conflict:
                fresh.append(old)
        return fresh

    def refine_part(self, frames, joints, coarse: PartPose, *, expected_z: float | None = None,
                    search_radius: float = _REFINE_RADIUS) -> PartPose:
        """Use measured hover joints and exact wrist rays; keep coarse on inconsistent views."""
        sku = coarse.part.part_id
        part = self.detector.part_ids.index(sku)
        cameras = self.rig(joints)
        xy, confidences, _ = self.detector.landmarks(frames)
        z_window = _ON_BENCH_Z if expected_z is None else (expected_z - _REFINE_RADIUS, expected_z + _REFINE_RADIUS)
        fit = _center(xy[:, part, 0], confidences[:, part, 0], cameras,
                      wrist_required=True, prior=coarse.part.position, z_window=z_window)
        if fit is None and expected_z is not None and search_radius > _REFINE_RADIUS:
            fit = _center(xy[:, part, 0], confidences[:, part, 0], cameras,
                          wrist_required=True, prior=coarse.part.position, prior_radius=search_radius,
                          z_window=(expected_z - search_radius, expected_z + search_radius),
                          residual_limit=2.0)
        if fit is None:
            return coarse
        point, support = fit
        axis = _axis(xy[:, part], confidences[:, part], cameras, support, point, sku)
        refined = _part_pose(sku, point, axis if axis is not None else coarse.axis,
                             coarse.probability, standard_frames(frames), cameras, (1,))
        return replace(refined, yaw_rad=coarse.yaw_rad) if refined.yaw_rad is None else refined

    def refine_fixture(self, frames, joints):
        """Add a wrist silhouette to the fixed bench cameras while approaching a seat."""
        if self.fixture is None:
            return None
        fitted = estimate_fixture(standard_frames(frames), self.rig(joints), prior=self.fixture, views=(0, 1, 2))
        if fitted is None or np.linalg.norm(fitted[:2] - self.fixture[:2]) > 0.03:
            return self.fixture
        return fitted
