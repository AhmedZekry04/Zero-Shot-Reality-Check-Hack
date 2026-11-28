"""Train stride-four keypoint heatmaps and evaluate camera-geometry recovery."""
from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .geometry import (
    backproject_to_plane,
    fit_fixture_pose,
    load_fixture_geometry,
    load_part_geometry,
    part_resting_height,
    triangulate_pixels,
)
from .keypoint_net import KeypointNet
from .train_pose import CAMERAS, _decode_cache

INPUT_WIDTH, INPUT_HEIGHT = 640, 360
OUTPUT_SCALE = 4
OUTPUT_WIDTH, OUTPUT_HEIGHT = INPUT_WIDTH // OUTPUT_SCALE, INPUT_HEIGHT // OUTPUT_SCALE
GAUSSIAN_SIGMA = 2.0
PEAK_VISIBILITY_THRESHOLD = 0.25
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
FIXTURE = load_fixture_geometry()
PARTS = load_part_geometry()["parts"]
SEAT_POINTS = FIXTURE["fixture_keypoints"][:6]


def _heatmaps(points: np.ndarray, visible: np.ndarray) -> np.ndarray:
    y_grid, x_grid = np.mgrid[0:OUTPUT_HEIGHT, 0:OUTPUT_WIDTH]
    targets = np.zeros((len(points), OUTPUT_HEIGHT, OUTPUT_WIDTH), dtype=np.float32)
    for index, (point, is_visible) in enumerate(zip(points, visible)):
        if not is_visible:
            continue
        x, y = point / OUTPUT_SCALE
        targets[index] = np.exp(-((x_grid - x) ** 2 + (y_grid - y) ** 2) /
                                (2.0 * GAUSSIAN_SIGMA ** 2))
    return targets


class KeypointDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], *, augment: bool):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        view_images, view_targets, view_visible, view_xy = [], [], [], []
        for camera in CAMERAS:
            with Image.open(record["image_paths"][camera]) as source:
                image = source.convert("RGB")
                view = record["labels"]["keypoints"]["views"][camera]
                points = np.asarray(view["xy"], dtype=np.float32).copy()
                visible = np.asarray(view["visible"], dtype=np.float32).copy()
                if image.size != (INPUT_WIDTH, INPUT_HEIGHT):
                    raise ValueError(f"expected native 640x360 input, got {image.size}")
                if self.augment and random.random() < 0.55:
                    dx = random.randint(0, 25)
                    dy = random.randint(0, 14)
                    image = image.crop((dx, dy, INPUT_WIDTH - dx, INPUT_HEIGHT - dy))
                    image = image.resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BILINEAR)
                    points[:, 0] = (points[:, 0] - dx) * INPUT_WIDTH / (INPUT_WIDTH - 2 * dx)
                    points[:, 1] = (points[:, 1] - dy) * INPUT_HEIGHT / (INPUT_HEIGHT - 2 * dy)
                    visible *= ((points[:, 0] >= 0) & (points[:, 0] < INPUT_WIDTH)
                                & (points[:, 1] >= 0) & (points[:, 1] < INPUT_HEIGHT))
                if self.augment:
                    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                        if random.random() < 0.75:
                            image = enhancer(image).enhance(random.uniform(0.82, 1.18))
                    if random.random() < 0.12:
                        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.1)))
                array = np.asarray(image, dtype=np.uint8).copy()
            view_images.append(torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0))
            view_targets.append(torch.from_numpy(_heatmaps(points, visible)))
            view_visible.append(torch.from_numpy(visible))
            view_xy.append(torch.from_numpy(points))
        images = (torch.stack(view_images) - MEAN) / STD
        return {
            "images": images,
            "heatmaps": torch.stack(view_targets),
            "visible": torch.stack(view_visible),
            "xy": torch.stack(view_xy),
        }


def _decode_heatmaps(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Argmax, then a local 5x5 soft-argmax; points are returned in input-image pixels."""
    count, keypoints, height, width = logits.shape
    flat = logits.flatten(-2)
    peak_logits, indices = flat.max(dim=-1)
    x0, y0 = indices.remainder(width), torch.div(indices, width, rounding_mode="floor")
    offsets = torch.arange(-2, 3, device=logits.device)
    dx = offsets.view(1, 1, 1, 5).expand(count, keypoints, 5, 5)
    dy = offsets.view(1, 1, 5, 1).expand(count, keypoints, 5, 5)
    xx = (x0[:, :, None, None] + dx).clamp(0, width - 1)
    yy = (y0[:, :, None, None] + dy).clamp(0, height - 1)
    n_idx = torch.arange(count, device=logits.device).view(count, 1, 1, 1).expand_as(xx)
    k_idx = torch.arange(keypoints, device=logits.device).view(1, keypoints, 1, 1).expand_as(xx)
    local = logits[n_idx, k_idx, yy, xx].flatten(-2)
    weights = torch.softmax(local, dim=-1)
    px = (weights * xx.flatten(-2)).sum(-1) * OUTPUT_SCALE
    py = (weights * yy.flatten(-2)).sum(-1) * OUTPUT_SCALE
    return torch.stack((px, py), dim=-1), torch.sigmoid(peak_logits)


def _percentiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {"count": len(values), "median": float(np.median(array)),
            "p90": float(np.percentile(array, 90))}


def _camera_arrays(camera: dict[str, Any], *, nominal: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prefix = "nominal_" if nominal else ""
    return (
        np.asarray(camera[f"{prefix}position"], dtype=np.float64),
        np.asarray(camera[f"{prefix}rotation"], dtype=np.float64).reshape(3, 3),
        np.asarray(camera["intrinsics"], dtype=np.float64),
    )


def _pixel_error_metrics(records: list[dict[str, Any]], predictions: np.ndarray,
                         peaks: np.ndarray) -> dict[str, Any]:
    errors: dict[str, list[float]] = defaultdict(list)
    room_errors: dict[str, list[float]] = defaultdict(list)
    height_errors: dict[str, list[float]] = defaultdict(list)
    visibility_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for index, record in enumerate(records):
        keypoints = record["labels"]["keypoints"]
        height = record.get("hover_clearance_m")
        height_bin = ("8-15cm" if height is not None and height < 0.15 else
                      "15-25cm" if height is not None and height < 0.25 else
                      "25-35cm" if height is not None else "not-hover")
        for view_index, camera in enumerate(CAMERAS):
            targets = np.asarray(keypoints["views"][camera]["xy"], dtype=np.float64)
            visible = np.asarray(keypoints["views"][camera]["visible"], dtype=bool)
            distances = np.linalg.norm(predictions[index, view_index] - targets, axis=-1)
            group = f"{record['view_group']}:{camera}"
            predicted_visible = peaks[index, view_index] >= PEAK_VISIBILITY_THRESHOLD
            counts = visibility_counts[group]
            counts[0] += int(np.sum(visible & predicted_visible))
            counts[1] += int(np.sum(~visible & predicted_visible))
            counts[2] += int(np.sum(visible & ~predicted_visible))
            counts[3] += int(np.sum(~visible & ~predicted_visible))
            for error in distances[visible]:
                errors[group].append(float(error))
                room_errors[f"{record['room']}:{group}"].append(float(error))
                height_errors[f"{height_bin}:{group}"].append(float(error))
    return {
        "by_view_group_camera": {key: _percentiles(value) for key, value in sorted(errors.items())},
        "by_room": {key: _percentiles(value) for key, value in sorted(room_errors.items())},
        "by_hover_height": {key: _percentiles(value) for key, value in sorted(height_errors.items())},
        "peak_visibility_threshold_0p25": {
            key: {
                "precision": float(counts[0] / max(counts[0] + counts[1], 1)),
                "recall": float(counts[0] / max(counts[0] + counts[2], 1)),
                "true_visible": int(counts[0] + counts[2]),
                "predicted_visible": int(counts[0] + counts[1]),
            }
            for key, counts in sorted(visibility_counts.items())
        },
    }


def _fixture_truth(record: dict[str, Any]) -> tuple[float, float, float]:
    fixture = record["labels"]["fixture"]
    return float(fixture[0]), float(fixture[1]), math.atan2(float(fixture[2]), float(fixture[3]))


def _geometry_metrics(records: list[dict[str, Any]], predictions: np.ndarray,
                      peaks: np.ndarray, keypoint_names: list[str]) -> dict[str, Any]:
    name_index = {name: index for index, name in enumerate(keypoint_names)}
    seat_local = np.asarray([point["xy"] for point in SEAT_POINTS], dtype=np.float64)
    seat_z = np.asarray([point["z"] for point in SEAT_POINTS], dtype=np.float64)
    seat_kp = np.asarray([name_index[point["name"]] for point in SEAT_POINTS], dtype=int)
    seat_kinds = [seat["kind"] for seat in FIXTURE["seats"]]
    wrist_seat_errors: list[float] = []
    wrist_fit_xy: list[float] = []
    wrist_fit_yaw: list[float] = []
    wrist_hits: dict[str, list[bool]] = {"nut_pocket_2p5mm": [], "bolt_hole_2mm": []}
    wrist_by_room: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"seat_xy": [], "fixture_xy": [], "fixture_yaw": []}
    )
    wrist_by_height: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"seat_xy": [], "fixture_xy": [], "fixture_yaw": []}
    )
    wrist_parts: dict[str, list[float]] = defaultdict(list)
    wrist_parts_by_sku: dict[str, list[float]] = defaultdict(list)
    side_fixture: dict[str, list[float]] = defaultdict(list)
    side_parts: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    side_parts_by_sku: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    triangulated_parts: dict[str, list[float]] = defaultdict(list)
    triangulated_parts_by_sku: dict[str, list[float]] = defaultdict(list)
    nut_yaw_errors: list[float] = []
    nut_yaw_by_view_group: dict[str, list[float]] = defaultdict(list)

    for record_index, record in enumerate(records):
        labels = record["labels"]
        fixture_x, fixture_y, fixture_yaw = _fixture_truth(record)
        fixture_rotation = np.array([[math.cos(fixture_yaw), -math.sin(fixture_yaw)],
                                     [math.sin(fixture_yaw), math.cos(fixture_yaw)]])
        seat_truth = seat_local @ fixture_rotation.T + np.array([fixture_x, fixture_y])
        keypoint_labels = labels["keypoints"]

        if record["view_group"] == "current_wrist":
            camera = record["camera_poses"]["wrist"]
            position, rotation, intrinsics = _camera_arrays(camera)
            observed, local, weights = [], [], []
            for seat_index, point_index in enumerate(seat_kp):
                if (not keypoint_labels["views"]["wrist"]["visible"][point_index]
                        or peaks[record_index, 0, point_index] < PEAK_VISIBILITY_THRESHOLD):
                    continue
                projected = backproject_to_plane(
                    predictions[record_index, 0, point_index], position, rotation, intrinsics,
                    float(seat_z[seat_index]),
                )
                if projected is None:
                    continue
                error = float(np.linalg.norm(projected[:2] - seat_truth[seat_index]))
                wrist_seat_errors.append(error)
                room = str(record["room"])
                height = float(record.get("hover_clearance_m") or 0.0)
                height_bin = ("8-15cm" if height < 0.15 else "15-25cm" if height < 0.25 else "25-35cm")
                wrist_by_room[room]["seat_xy"].append(error)
                wrist_by_height[height_bin]["seat_xy"].append(error)
                if seat_kinds[seat_index] == "hex_pocket":
                    wrist_hits["nut_pocket_2p5mm"].append(error <= 0.0025)
                else:
                    wrist_hits["bolt_hole_2mm"].append(error <= 0.002)
                local.append(seat_local[seat_index])
                observed.append(projected[:2])
                weights.append(float(peaks[record_index, 0, point_index]))
            if len(local) >= 2:
                fitted = fit_fixture_pose(np.asarray(local), np.asarray(observed), np.asarray(weights))
                if fitted is not None:
                    xy_error = math.hypot(fitted["x"] - fixture_x, fitted["y"] - fixture_y)
                    yaw_error = abs((fitted["yaw"] - fixture_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                    wrist_fit_xy.append(xy_error)
                    wrist_fit_yaw.append(math.degrees(yaw_error))
                    room = str(record["room"])
                    height = float(record.get("hover_clearance_m") or 0.0)
                    height_bin = ("8-15cm" if height < 0.15 else "15-25cm" if height < 0.25 else "25-35cm")
                    wrist_by_room[room]["fixture_xy"].append(xy_error)
                    wrist_by_room[room]["fixture_yaw"].append(math.degrees(yaw_error))
                    wrist_by_height[height_bin]["fixture_xy"].append(xy_error)
                    wrist_by_height[height_bin]["fixture_yaw"].append(math.degrees(yaw_error))

            for slot_index, sku in enumerate(record["slots"]):
                if not labels["present"][slot_index]:
                    continue
                center_name = f"part:{sku}:center"
                point_index = name_index[center_name]
                if (not keypoint_labels["views"]["wrist"]["visible"][point_index]
                        or peaks[record_index, 0, point_index] < PEAK_VISIBILITY_THRESHOLD):
                    continue
                truth = np.asarray(labels["positions"][slot_index], dtype=np.float64)
                resting_z = part_resting_height(sku, int(labels["pose_classes"][slot_index]), PARTS)
                if resting_z is None:
                    continue
                estimate = backproject_to_plane(predictions[record_index, 0, point_index], position,
                                                rotation, intrinsics, resting_z)
                if estimate is not None:
                    shape = sku.split("_", 1)[0]
                    error = float(np.linalg.norm(estimate[:2] - truth[:2]))
                    wrist_parts[shape].append(error)
                    wrist_parts_by_sku[sku].append(error)

        for camera_index, camera_name in enumerate(CAMERAS[1:], start=1):
            camera = record["camera_poses"][camera_name]
            position, rotation, intrinsics = _camera_arrays(camera, nominal=True)
            observed, local = [], []
            for seat_index, point_index in enumerate(seat_kp):
                if (not keypoint_labels["views"][camera_name]["visible"][point_index]
                        or peaks[record_index, camera_index, point_index]
                        < PEAK_VISIBILITY_THRESHOLD):
                    continue
                estimate = backproject_to_plane(
                    predictions[record_index, camera_index, point_index], position, rotation, intrinsics,
                    float(seat_z[seat_index]),
                )
                if estimate is not None:
                    observed.append(estimate[:2])
                    local.append(seat_local[seat_index])
            if len(local) >= 2:
                fitted = fit_fixture_pose(np.asarray(local), np.asarray(observed))
                if fitted is not None:
                    side_fixture[f"{record['view_group']}:{camera_name}"].append(
                        math.hypot(fitted["x"] - fixture_x, fitted["y"] - fixture_y)
                    )
            for slot_index, sku in enumerate(record["slots"]):
                if not labels["present"][slot_index]:
                    continue
                point_index = name_index[f"part:{sku}:center"]
                if (not keypoint_labels["views"][camera_name]["visible"][point_index]
                        or peaks[record_index, camera_index, point_index]
                        < PEAK_VISIBILITY_THRESHOLD):
                    continue
                truth = np.asarray(labels["positions"][slot_index], dtype=np.float64)
                resting_z = part_resting_height(sku, int(labels["pose_classes"][slot_index]), PARTS)
                if resting_z is None:
                    continue
                estimate = backproject_to_plane(predictions[record_index, camera_index, point_index],
                                                position, rotation, intrinsics, resting_z)
                if estimate is not None:
                    error = float(np.linalg.norm(estimate[:2] - truth[:2]))
                    view = f"{record['view_group']}:{camera_name}"
                    side_parts[view][sku.split("_", 1)[0]].append(error)
                    side_parts_by_sku[view][sku].append(error)

        for slot_index, sku in enumerate(record["slots"]):
            if not labels["present"][slot_index]:
                continue
            center_index = name_index[f"part:{sku}:center"]
            visible_views = [
                camera_index for camera_index, camera in enumerate(CAMERAS)
                if (keypoint_labels["views"][camera]["visible"][center_index]
                    and peaks[record_index, camera_index, center_index]
                    >= PEAK_VISIBILITY_THRESHOLD)
            ]
            if len(visible_views) >= 2:
                camera_positions, camera_rotations, camera_intrinsics = [], [], []
                for camera_index in visible_views:
                    camera = record["camera_poses"][CAMERAS[camera_index]]
                    pos, rot, intr = _camera_arrays(camera)
                    camera_positions.append(pos)
                    camera_rotations.append(rot)
                    camera_intrinsics.append(intr)
                estimate = triangulate_pixels(
                    predictions[record_index, visible_views, center_index],
                    np.asarray(camera_positions), np.asarray(camera_rotations), camera_intrinsics,
                    peaks[record_index, visible_views, center_index],
                )
                if estimate is not None:
                    truth = np.asarray(labels["positions"][slot_index], dtype=np.float64)
                    triangulated_parts[sku.split("_", 1)[0]].append(
                        float(np.linalg.norm(estimate[:2] - truth[:2]))
                    )
                    triangulated_parts_by_sku[sku].append(
                        float(np.linalg.norm(estimate[:2] - truth[:2]))
                    )
            if sku.startswith("nut_") and labels["pose_classes"][slot_index] != 4:
                corner_index = name_index[f"part:{sku}:hex_corner"]
                both_visible = [
                    camera_index for camera_index, camera in enumerate(CAMERAS)
                    if (keypoint_labels["views"][CAMERAS[camera_index]]["visible"][center_index]
                        and keypoint_labels["views"][CAMERAS[camera_index]]["visible"][corner_index]
                        and peaks[record_index, camera_index, center_index]
                        >= PEAK_VISIBILITY_THRESHOLD
                        and peaks[record_index, camera_index, corner_index]
                        >= PEAK_VISIBILITY_THRESHOLD)
                ]
                if len(both_visible) >= 2:
                    center_rays, corner_rays, positions, rotations, intrinsics = [], [], [], [], []
                    weights = []
                    for camera_index in both_visible:
                        camera = record["camera_poses"][CAMERAS[camera_index]]
                        pos, rot, intr = _camera_arrays(camera)
                        positions.append(pos)
                        rotations.append(rot)
                        intrinsics.append(intr)
                        center_rays.append(predictions[record_index, camera_index, center_index])
                        corner_rays.append(predictions[record_index, camera_index, corner_index])
                        weights.append(min(peaks[record_index, camera_index, center_index],
                                           peaks[record_index, camera_index, corner_index]))
                    center_est = triangulate_pixels(np.asarray(center_rays), np.asarray(positions),
                                                    np.asarray(rotations), intrinsics, np.asarray(weights))
                    corner_est = triangulate_pixels(np.asarray(corner_rays), np.asarray(positions),
                                                    np.asarray(rotations), intrinsics, np.asarray(weights))
                    if center_est is not None and corner_est is not None:
                        direction = corner_est[:2] - center_est[:2]
                        if np.linalg.norm(direction) > 0.005:
                            yaw_pred = math.atan2(float(direction[1]), float(direction[0]))
                            truth_yaw_rel = math.atan2(labels["yaws"][slot_index][0],
                                                       labels["yaws"][slot_index][1]) / 6.0
                            yaw_truth = truth_yaw_rel + fixture_yaw
                            period = math.pi / 3.0
                            delta = (yaw_pred - yaw_truth + period / 2.0) % period - period / 2.0
                            yaw_error = abs(math.degrees(delta))
                            nut_yaw_errors.append(yaw_error)
                            nut_yaw_by_view_group[str(record["view_group"])].append(yaw_error)

    return {
        "wrist_hover": {
            "seat_center_xy_mm": _percentiles([value * 1000.0 for value in wrist_seat_errors]),
            "fixture_fit_xy_mm": _percentiles([value * 1000.0 for value in wrist_fit_xy]),
            "fixture_fit_yaw_deg": _percentiles(wrist_fit_yaw),
            "triangulated_nut_yaw_symmetry_deg": _percentiles(
                nut_yaw_by_view_group["current_wrist"]),
            "nut_pocket_hit_rate_within_2p5mm": (
                float(np.mean(wrist_hits["nut_pocket_2p5mm"]))
                if wrist_hits["nut_pocket_2p5mm"] else None
            ),
            "bolt_hole_hit_rate_within_2mm": (
                float(np.mean(wrist_hits["bolt_hole_2mm"])) if wrist_hits["bolt_hole_2mm"] else None
            ),
            "hit_counts": {name: len(values) for name, values in wrist_hits.items()},
            "part_center_xy_mm_by_shape_resting_height": {
                shape: _percentiles([value * 1000.0 for value in values])
                for shape, values in sorted(wrist_parts.items())
            },
            "part_center_xy_mm_by_sku_resting_height": {
                sku: _percentiles([value * 1000.0 for value in values])
                for sku, values in sorted(wrist_parts_by_sku.items())
            },
            "by_room": {
                room: {
                    "seat_center_xy_mm": _percentiles([value * 1000.0 for value in values["seat_xy"]]),
                    "fixture_fit_xy_mm": _percentiles([value * 1000.0 for value in values["fixture_xy"]]),
                    "fixture_fit_yaw_deg": _percentiles(values["fixture_yaw"]),
                }
                for room, values in sorted(wrist_by_room.items())
            },
            "by_hover_height": {
                height: {
                    "seat_center_xy_mm": _percentiles([value * 1000.0 for value in values["seat_xy"]]),
                    "fixture_fit_xy_mm": _percentiles([value * 1000.0 for value in values["fixture_xy"]]),
                    "fixture_fit_yaw_deg": _percentiles(values["fixture_yaw"]),
                }
                for height, values in sorted(wrist_by_height.items())
            },
        },
        "side_view_coarse": {
            "fixture_fit_xy_mm": {
                key: _percentiles([value * 1000.0 for value in values])
                for key, values in sorted(side_fixture.items())
            },
            "part_center_xy_mm_by_shape": {
                key: {
                    shape: _percentiles([value * 1000.0 for value in values])
                    for shape, values in sorted(shapes.items())
                }
                for key, shapes in sorted(side_parts.items())
            },
            "part_center_xy_mm_by_sku": {
                key: {
                    sku: _percentiles([value * 1000.0 for value in values])
                    for sku, values in sorted(parts.items())
                }
                for key, parts in sorted(side_parts_by_sku.items())
            },
        },
        "multi_view_part_center_xy_mm": {
            shape: _percentiles([value * 1000.0 for value in values])
            for shape, values in sorted(triangulated_parts.items())
        },
        "multi_view_part_center_xy_mm_by_sku": {
            sku: _percentiles([value * 1000.0 for value in values])
            for sku, values in sorted(triangulated_parts_by_sku.items())
        },
        "triangulated_nut_yaw_symmetry_deg": _percentiles(nut_yaw_errors),
        "triangulated_nut_yaw_symmetry_deg_by_view_group": {
            group: _percentiles(values) for group, values in sorted(nut_yaw_by_view_group.items())
        },
        "plane_assumption": (
            "seat top z from fixture_v3.json; part center heights from part_geometry.json for lying, "
            "standing, and on-edge classes; leaning/seated use multi-view triangulation"
        ),
        "geometry_peak_visibility_threshold": PEAK_VISIBILITY_THRESHOLD,
    }


def _evaluate(model: KeypointNet, records: list[dict[str, Any]], keypoint_names: list[str],
              batch_size: int, device: torch.device) -> dict[str, Any]:
    loader = DataLoader(KeypointDataset(records, augment=False), batch_size=batch_size,
                        shuffle=False, num_workers=4, pin_memory=True)
    predicted_points, peak_values = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            record_count = images.shape[0]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images.reshape(record_count * len(CAMERAS), 3, INPUT_HEIGHT, INPUT_WIDTH))
            points, peaks = _decode_heatmaps(logits.float())
            predicted_points.extend(points.reshape(record_count, len(CAMERAS), -1, 2).cpu().numpy())
            peak_values.extend(peaks.reshape(record_count, len(CAMERAS), -1).cpu().numpy())
    predicted_points = np.asarray(predicted_points, dtype=np.float32)
    peak_values = np.asarray(peak_values, dtype=np.float32)
    result = {
        "keypoint_error_px": _pixel_error_metrics(records, predicted_points, peak_values),
        "geometry": _geometry_metrics(records, predicted_points, peak_values, keypoint_names),
    }
    heldout_indices = [i for i, record in enumerate(records) if record["family"] == "multi_nut"]
    if heldout_indices:
        heldout = [records[i] for i in heldout_indices]
        result["heldout_family_multi_nut"] = {
            "keypoint_error_px": _pixel_error_metrics(
                heldout, predicted_points[heldout_indices], peak_values[heldout_indices]),
            "geometry": _geometry_metrics(heldout, predicted_points[heldout_indices],
                                          peak_values[heldout_indices], keypoint_names),
        }
    return result


def evaluate_keypoint_checkpoint(root: Path, checkpoint: Path, *, batch_size: int = 16) -> dict[str, Any]:
    manifest = json.loads((root / "dataset.json").read_text())
    keypoint_names = manifest["keypoint_names"]
    eval_records = _decode_cache(root, Path("/scratch/perception-keypoint-cache/eval"), split="eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("keypoint evaluation requires the assigned Modal GPU")
    torch.set_num_threads(4)
    model = KeypointNet(len(keypoint_names), pretrained=False).to(device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return _evaluate(model, eval_records, keypoint_names, batch_size, device)


def _quick_validation(model: KeypointNet, records: list[dict[str, Any]], device: torch.device) -> float:
    selected = [records[index] for index in np.linspace(0, len(records) - 1, min(128, len(records)),
                                                        dtype=int)]
    loader = DataLoader(KeypointDataset(selected, augment=False), batch_size=4,
                        shuffle=False, num_workers=2)
    errors = []
    cursor = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            count = images.shape[0]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images.reshape(count * len(CAMERAS), 3, INPUT_HEIGHT, INPUT_WIDTH))
            points, _peaks = _decode_heatmaps(logits.float())
            points = points.reshape(count, len(CAMERAS), -1, 2).cpu().numpy()
            targets = batch["xy"].numpy()
            visible = batch["visible"].numpy().astype(bool)
            distances = np.linalg.norm(points - targets, axis=-1)
            errors.extend(distances[visible].tolist())
            cursor += count
    return float(np.mean(errors)) if errors else math.inf


def train_keypoint_model(root: Path, *, steps: int, batch_size: int, output: Path,
                         monitor_every: int = 500, patience: int = 4) -> dict[str, Any]:
    manifest = json.loads((root / "dataset.json").read_text())
    keypoint_names = manifest["keypoint_names"]
    cache = Path("/scratch/perception-keypoint-cache")
    train_records = _decode_cache(root, cache / "train", split="train")
    eval_records = _decode_cache(root, cache / "eval", split="eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("keypoint training requires the assigned Modal GPU")
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    random.seed(2027)
    np.random.seed(2027)
    model = KeypointNet(len(keypoint_names), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loader = DataLoader(
        KeypointDataset(train_records, augment=True), batch_size=batch_size, shuffle=True,
        drop_last=True, num_workers=8, pin_memory=True, persistent_workers=True,
    )
    iterator = iter(loader)
    losses, validation_curve = [], []
    best_validation = math.inf
    best_state = None
    stale_evaluations = 0
    started = time.monotonic()
    model.train()
    completed_steps = steps
    for step in range(1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["heatmaps"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images.reshape(-1, 3, INPUT_HEIGHT, INPUT_WIDTH))
            logits = logits.reshape(images.shape[0], len(CAMERAS), len(keypoint_names),
                                    OUTPUT_HEIGHT, OUTPUT_WIDTH)
            probabilities = torch.sigmoid(logits)
            weights = 1.0 + 9.0 * targets
            loss = (((probabilities - targets).square() * weights).sum(dim=(-2, -1)) /
                    weights.sum(dim=(-2, -1)).clamp_min(1.0)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 100 == 0:
            print(json.dumps({"step": step, "loss": losses[-1]}), flush=True)
        if step % monitor_every == 0 or step == steps:
            validation_error = _quick_validation(model, eval_records, device)
            validation_curve.append({"step": step, "mean_visible_error_px": validation_error})
            print(json.dumps({"validation_step": step, "mean_visible_error_px": validation_error}),
                  flush=True)
            if validation_error < best_validation - 0.01:
                best_validation = validation_error
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
                stale_evaluations = 0
            else:
                stale_evaluations += 1
            if stale_evaluations >= patience:
                completed_steps = step
                break
            model.train()
    train_wall_s = time.monotonic() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "keypoint_model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "keypoint_names": keypoint_names,
        "input_resolution": [INPUT_WIDTH, INPUT_HEIGHT],
        "output_stride": OUTPUT_SCALE,
        "gaussian_sigma_output_px": GAUSSIAN_SIGMA,
        "backbone": "torchvision.resnet18:IMAGENET1K_V1",
    }, model_path)
    evaluation = _evaluate(model, eval_records, keypoint_names, batch_size, device)
    result = {
        "dataset": manifest,
        "training": {
            "requested_steps": steps,
            "completed_steps": completed_steps,
            "batch_size": batch_size,
            "input_resolution": [INPUT_WIDTH, INPUT_HEIGHT],
            "output_stride": OUTPUT_SCALE,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "optimizer": "AdamW",
            "learning_rate": 2e-4,
            "loss": "weighted sigmoid heatmap MSE",
            "augmentation": ["brightness/contrast/color jitter", "small crop with point transform",
                             "Gaussian blur"],
            "early_stopping": {"monitor": "128-record held-out mean visible keypoint error",
                               "patience": patience, "curve": validation_curve,
                               "best_error_px": best_validation},
            "mean_train_loss": float(np.mean(losses)),
            "final_train_loss": losses[-1],
            "train_wall_s": train_wall_s,
        },
        "evaluation": evaluation,
        "checkpoint": str(model_path),
        "total_wall_s": time.monotonic() - started,
    }
    (output / "keypoint_metrics.json").write_text(json.dumps(result, indent=2))
    return result
