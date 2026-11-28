"""NumPy-only camera and fixture geometry for keypoint perception."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

FIXTURE_GEOMETRY_PATH = Path(__file__).with_name("fixture_geometry.json")
PART_GEOMETRY_PATH = Path(__file__).with_name("part_geometry.json")


def load_fixture_geometry(path: str | Path = FIXTURE_GEOMETRY_PATH) -> dict[str, Any]:
    geometry = json.loads(Path(path).read_text())
    if geometry.get("units") != "m" or len(geometry.get("seats", ())) != 6:
        raise ValueError(f"invalid fixture geometry at {path}")
    return geometry


def load_part_geometry(path: str | Path = PART_GEOMETRY_PATH) -> dict[str, Any]:
    geometry = json.loads(Path(path).read_text())
    if geometry.get("units") != "m" or not geometry.get("parts"):
        raise ValueError(f"invalid part geometry at {path}")
    return geometry


def part_resting_height(sku: str, pose_class: int,
                        parts: dict[str, Any] | None = None) -> float | None:
    """Known center z for lying, upright, and on-edge kit parts; unsupported poses return None."""
    if parts is None:
        parts = load_part_geometry()["parts"]
    part = parts.get(sku)
    if part is None:
        raise KeyError(f"unknown perception SKU {sku!r}")
    if pose_class == 0:
        return float(part["lying_z"])
    if pose_class in (1, 2):
        return float(part["standing_z"])
    if pose_class == 4:
        return float(part["on_edge_z"])
    return None


def camera_intrinsics(fovy_deg: float, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0 or not 0.0 < fovy_deg < 180.0:
        raise ValueError("invalid camera resolution or fovy")
    focal = height / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))
    return np.array([focal, focal, width / 2.0, height / 2.0], dtype=np.float64)


def wrist_camera_pose(mount_position: np.ndarray, mount_rotation: np.ndarray,
                      camera_local_position: np.ndarray,
                      camera_local_rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose the tool-mount FK pose with the camera's fixed local transform."""
    mount_rotation = np.asarray(mount_rotation, dtype=np.float64).reshape(3, 3)
    return (
        np.asarray(mount_position, dtype=np.float64) + mount_rotation @ camera_local_position,
        mount_rotation @ np.asarray(camera_local_rotation, dtype=np.float64).reshape(3, 3),
    )


def project_world(point: np.ndarray, position: np.ndarray, rotation: np.ndarray,
                  intrinsics: np.ndarray) -> tuple[np.ndarray, float] | None:
    camera = np.asarray(rotation, dtype=np.float64).reshape(3, 3).T @ (
        np.asarray(point, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    )
    depth = -float(camera[2])
    if depth <= 1e-8:
        return None
    fx, fy, cx, cy = np.asarray(intrinsics, dtype=np.float64)
    return np.array([cx + fx * camera[0] / depth, cy - fy * camera[1] / depth]), depth


def backproject_to_plane(pixel: np.ndarray, position: np.ndarray, rotation: np.ndarray,
                         intrinsics: np.ndarray, plane_z: float) -> np.ndarray | None:
    fx, fy, cx, cy = np.asarray(intrinsics, dtype=np.float64)
    u, v = np.asarray(pixel, dtype=np.float64)
    camera_ray = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    world_ray = np.asarray(rotation, dtype=np.float64).reshape(3, 3) @ camera_ray
    if abs(float(world_ray[2])) < 1e-9:
        return None
    distance = (float(plane_z) - float(position[2])) / float(world_ray[2])
    if distance <= 0.0:
        return None
    return np.asarray(position, dtype=np.float64) + distance * world_ray


def triangulate_pixels(pixels: np.ndarray, positions: np.ndarray, rotations: np.ndarray,
                       intrinsics: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
    """Least-squares intersection of calibrated camera rays; rotations map camera to world."""
    pixels = np.asarray(pixels, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    if len(pixels) < 2 or len(pixels) != len(positions) or len(pixels) != len(rotations):
        return None
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if intrinsics.shape == (4,):
        intrinsics = np.broadcast_to(intrinsics, (len(pixels), 4))
    if intrinsics.shape != (len(pixels), 4):
        raise ValueError("intrinsics must have shape (4,) or (N, 4)")
    weights = np.ones(len(pixels)) if weights is None else np.asarray(weights, dtype=np.float64)
    matrix = np.zeros((3, 3), dtype=np.float64)
    vector = np.zeros(3, dtype=np.float64)
    for pixel, origin, rotation, camera_intrinsics, weight in zip(
            pixels, positions, rotations, intrinsics, weights):
        fx, fy, cx, cy = camera_intrinsics
        direction = rotation @ np.array([(pixel[0] - cx) / fx, -(pixel[1] - cy) / fy, -1.0])
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        projection = np.eye(3) - np.outer(direction, direction)
        matrix += max(float(weight), 1e-6) * projection
        vector += max(float(weight), 1e-6) * projection @ origin
    if np.linalg.cond(matrix) > 1e10:
        return None
    return np.linalg.solve(matrix, vector)


def _fit_planar_pose(local_xy: np.ndarray, observed_xy: np.ndarray,
                     weights: np.ndarray) -> tuple[np.ndarray, float]:
    weight_sum = max(float(weights.sum()), 1e-12)
    local_center = (local_xy * weights[:, None]).sum(axis=0) / weight_sum
    observed_center = (observed_xy * weights[:, None]).sum(axis=0) / weight_sum
    covariance = (local_xy - local_center).T @ ((observed_xy - observed_center) * weights[:, None])
    u, _singular, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    translation = observed_center - rotation @ local_center
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return translation, yaw


def fit_fixture_pose(local_xy: np.ndarray, observed_xy: np.ndarray, weights: np.ndarray | None = None,
                     *, inlier_threshold_m: float = 0.008) -> dict[str, Any] | None:
    """Robust weighted 2-D Procrustes; returns x/y/yaw, inlier mask, and residuals."""
    local_xy = np.asarray(local_xy, dtype=np.float64)
    observed_xy = np.asarray(observed_xy, dtype=np.float64)
    if local_xy.shape != observed_xy.shape or local_xy.ndim != 2 or local_xy.shape[1] != 2:
        raise ValueError("fixture correspondences must both have shape (N, 2)")
    count = len(local_xy)
    if count < 2:
        return None
    base_weights = np.ones(count) if weights is None else np.asarray(weights, dtype=np.float64)
    if base_weights.shape != (count,):
        raise ValueError("weights must have shape (N,)")
    candidates = [np.arange(count)] if count == 2 else itertools.combinations(range(count), 2)
    best_mask = None
    best_score = (-1, -math.inf)
    for subset in candidates:
        subset = np.asarray(tuple(subset), dtype=int)
        translation, yaw = _fit_planar_pose(local_xy[subset], observed_xy[subset], base_weights[subset])
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        residuals = np.linalg.norm(observed_xy - local_xy @ rotation.T - translation, axis=1)
        mask = residuals <= inlier_threshold_m
        score = (int(mask.sum()), float(base_weights[mask].sum()))
        if score > best_score:
            best_mask, best_score = mask, score
    if best_mask is None or int(best_mask.sum()) < 2:
        return None
    translation, yaw = _fit_planar_pose(local_xy[best_mask], observed_xy[best_mask],
                                        base_weights[best_mask])
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    residuals = np.linalg.norm(observed_xy - local_xy @ rotation.T - translation, axis=1)
    return {
        "x": float(translation[0]),
        "y": float(translation[1]),
        "yaw": float(yaw),
        "inliers": best_mask,
        "residuals_m": residuals,
    }
