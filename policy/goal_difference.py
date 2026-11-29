"""Pixel evidence for camera-estimated source and destination footprints."""
import numpy as np

from .camera_geometry import project
from .instruction_parser import MIN_GOAL_MOTION_M


def _footprint(position, radius, camera, width, height):
    xy, visible = project(position, camera)
    if not visible:
        return None
    center = xy * [width, height]
    rotation = camera[3:12].reshape(3, 3)
    depth = -(position - camera[:3]) @ rotation[:, 2]
    pixels = min(18., max(2., radius * height / (2 * depth * np.tan(np.deg2rad(camera[12]) / 2))))
    x, y = center
    if min(x, y, width - x, height - y) < pixels:
        return None
    x0, y0 = np.floor(center - pixels).astype(int)
    x1, y1 = np.ceil(center + pixels).astype(int)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx + .5 - x) ** 2 + (yy + .5 - y) ** 2 <= pixels ** 2
    return center, pixels, (slice(y0, y1), slice(x0, x1)), mask


def goal_differences(current_frames, goal_frames, cameras, current, goal, views):
    """Return positive/negative evidence only for multi-view, non-overlapping footprints."""
    if current_frames.shape != goal_frames.shape or current_frames.ndim != 4:
        raise ValueError("current and goal frames must have the same view and image dimensions")
    _, height, width, _ = current_frames.shape
    change = np.max(np.abs(current_frames.astype(np.int16) - goal_frames.astype(np.int16)), axis=-1) > 20
    evidence = {}
    for name in current.keys() & goal.keys():
        source, target = current[name], goal[name]
        a, b = np.asarray(source.position), np.asarray(target.position)
        if not np.isfinite(np.r_[a, b]).all() or np.linalg.norm(a - b) < MIN_GOAL_MOTION_M:
            continue
        radius = max(source.size_mm * .00065, (source.length_mm or 0) * .00018)
        positive = negative = 0
        for view in views:
            start = _footprint(a, radius, cameras[view], width, height)
            end = _footprint(b, radius, cameras[view], width, height)
            if start is None or end is None:
                continue
            if np.linalg.norm(start[0] - end[0]) < start[1] + end[1]:
                continue
            old, new = (np.mean(change[view][region][mask]) for _, _, region, mask in (start, end))
            positive += min(old, new) >= .18
            negative += max(old, new) <= .05
        if positive >= 2 and not negative:
            evidence[name] = True
        elif negative >= 2 and not positive:
            evidence[name] = False
    return evidence
