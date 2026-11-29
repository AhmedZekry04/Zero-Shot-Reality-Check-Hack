"""Find the moved part in two side views and verify its displacement after lift."""

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from smolvla.tray_vision import LEFT, RIGHT, SIZE, TABLE_Z, project, rgb_view


VIEWS = ("left", "right")
CAMERAS = (LEFT, RIGHT)


@dataclass(frozen=True)
class PartPatch:
    center: np.ndarray
    image: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class PartEvidence:
    point: np.ndarray
    patches: tuple


def changed_patches(image, goal):
    difference = np.max(np.abs(image.astype(np.int16) - goal.astype(np.int16)), axis=-1)
    mask = cv2.morphologyEx((difference >= 25).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not (12 <= area <= 500 and 3 <= width <= 40 and 3 <= height <= 34):
            continue
        if x < 2 or y < 2 or x + width >= SIZE[0] - 2 or y + height >= SIZE[1] - 2:
            continue
        region = np.s_[y:y + height, x:x + width]
        yield PartPatch(centers[index], image[region].copy(), (labels[region] == index).astype(np.uint8))


def triangulate(centers):
    """Intersect calibrated rays by least squares, as in PR #9."""
    rays, origins = [], []
    for pixel, (origin, rotation, fovy) in zip(centers, CAMERAS, strict=True):
        focal = SIZE[1] / (2 * np.tan(np.deg2rad(fovy) / 2))
        x, y = (pixel - SIZE / 2 + .5) / focal
        ray = rotation @ [x, -y, -1.]
        rays.append(ray / np.linalg.norm(ray))
        origins.append(origin)
    rays, origins = np.asarray(rays), np.asarray(origins)
    planes = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    system = planes.sum(axis=0)
    if np.linalg.cond(system) > 1e3:
        return None
    point = np.linalg.solve(system, np.einsum("nij,nj->i", planes, origins))
    return point if np.all(np.sum((point - origins) * rays, axis=1) > 0) else None


def part_candidates(images, goal, tray):
    try:
        per_view = [list(changed_patches(rgb_view(images[v]), rgb_view(goal[v]))) for v in VIEWS]
    except (KeyError, ValueError, OSError):
        return ()
    candidates = []
    for patches in product(*per_view):
        centers = [patch.center for patch in patches]
        point = triangulate(centers)
        if (point is None or not .35 < point[0] < .94 or not -.49 < point[1] < .39
                or not TABLE_Z - .018 < point[2] < TABLE_Z + .095
                or np.linalg.norm(point[:2] - tray[:2]) < .085):
            continue
        error = max(np.linalg.norm(project(point, camera)[0] - pixel)
                    for camera, pixel in zip(CAMERAS, centers, strict=True))
        if error < 3.:
            candidates.append(PartEvidence(point, patches))
    return tuple(candidates)


def patch_error(image, patch, shift, radius):
    mask = patch.mask.astype(bool)
    yy, xx = np.where(mask)
    top_left = np.rint(patch.center - [xx.mean(), yy.mean()] + shift).astype(int)
    width, height = patch.image.shape[1], patch.image.shape[0]
    x, y = top_left
    if x < radius or y < radius or x + width + radius >= SIZE[0] or y + height + radius >= SIZE[1]:
        return np.inf
    region = image[y - radius:y + height + radius, x - radius:x + width + radius]
    scored = cv2.matchTemplate(region, patch.image, cv2.TM_SQDIFF_NORMED, mask=patch.mask)
    return float(np.min(np.where(np.isfinite(scored), scored, np.inf)))


def part_follows(images, evidence, displacement):
    """Require the original part pattern at the moved position, not on the bench."""
    try:
        for view, camera, patch in zip(VIEWS, CAMERAS, evidence.patches, strict=True):
            image = rgb_view(images[view])
            predicted, _ = project(evidence.point + displacement, camera)
            previous, _ = project(evidence.point, camera)
            shift = predicted - previous
            if np.linalg.norm(shift) < 4.:
                return False
            original = patch_error(image, patch, np.zeros(2), 1)
            moved = patch_error(image, patch, shift, 2)
            if not moved < .16 or not original > moved + .045:
                return False
    except (KeyError, ValueError, OSError):
        return False
    return True
