"""Estimate the seated fixture's x, y and yaw from its cyan outer silhouette."""
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .camera_geometry import project
from .instruction_parser import SeatObservation
from .side_calibration import SIZE
from .skills import TABLE_Z, yaw

NOMINAL = np.array([0.594, 0.009, -np.pi / 2])
FIX_WIDE = __import__("os").environ.get("ZS_FIX_WIDE", "1") == "1"  # fixture yaw search over ±27° starts, ±36° bounds
SEATS = (
    ("tray", "tray", None, (-0.0735, 0., 0.004)),
    ("bore_m16", "hole_vertical", 16, (0.0072, 0.0035, 0.115)),
    ("bore_m24", "hole_vertical", 24, (0.0072, 0.086, 0.115)),
    ("bore_m30", "hole_vertical", 30, (0.0072, -0.0825, 0.115)),
    ("hex_m24", "hex_pocket", 24, (0.07735, -0.0825, 0.115)),
    ("hex_m30", "hex_pocket", 30, (0.07735, 0.0775, 0.115)),
    ("hex_m36", "hex_pocket", 36, (0.07735, -0.005, 0.115)),
)
_BOXES = np.array([list(product(x, (-0.115, 0.115), (0., z)))
                   for x, z in (((-0.125, -0.026), 0.022), ((-0.026, 0.125), 0.115))])


def _base(points, fixture):
    return points @ yaw(fixture[2]).T + [fixture[0], fixture[1], TABLE_Z]


def seat_observations(fixture):
    return [SeatObservation(name, kind, size, tuple(_base(np.asarray(local), fixture)))
            for name, kind, size, local in SEATS]


def _boundary(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (76, 48, 28), (112, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 140:
        return None
    points = contour[:, 0]
    return cKDTree(points[(points > 2).all(axis=1) & (points < SIZE - 3).all(axis=1)])


def _silhouette(fixture, camera):
    world = _base(_BOXES, fixture)
    forward_depth = -(world - camera[:3]) @ camera[3:12].reshape(3, 3)[:, 2]
    projected = project(world, camera)[0] * SIZE - 0.5
    visible = forward_depth > 0.01
    hulls = []
    for image, front in zip(projected, visible, strict=True):
        indices = np.flatnonzero(front)
        hull = cv2.convexHull(image[indices].astype(np.float32), returnPoints=False) if len(indices) >= 3 else None
        hulls.append(indices[hull.ravel()] if hull is not None else indices)
    local, pixels = [], []
    for i in range(2):
        if len(hulls[i]) < 3:
            continue
        other = projected[1 - i, hulls[1 - i]].astype(np.float32)
        for a, b in zip(hulls[i], np.roll(hulls[i], 1), strict=True):
            pa, pb = projected[i, a], projected[i, b]
            count = min(int(SIZE.max()), max(2, int(np.linalg.norm(pa - pb) / 3)))
            line = np.linspace(_BOXES[i, a], _BOXES[i, b], count)
            xy, in_frame = project(_base(line, fixture), camera)
            xy = xy * SIZE - 0.5
            keep = [valid and np.all(p > 2) and np.all(p < SIZE - 3) and
                    (len(other) < 3 or cv2.pointPolygonTest(other, tuple(p), True) < -0.35)
                    for p, valid in zip(xy, in_frame, strict=True)]
            local.extend(line[keep])
            pixels.extend(xy[keep])
    return np.asarray(local).reshape(-1, 3), np.asarray(pixels).reshape(-1, 2)


def estimate_fixture(images, cameras, *, prior=None, views=(0, 2), with_cost=False):
    """Fit outer edges; return None if RGB provides too little support (with_cost: (pose, cost) or None)."""
    observed = [(i, tree) for i in views if (tree := _boundary(images[i])) is not None and tree.n]
    if not observed:
        return None

    def matches(pose):
        for i, tree in observed:
            points, xy = _silhouette(pose, cameras[i])
            if len(points):
                distances, ix = tree.query(xy)
                yield i, points, tree.data[ix], distances

    def cost(pose):
        errors = np.concatenate([d for _, _, _, d in matches(pose)] or [np.array([30.])])
        return np.minimum(errors, 9).mean()

    centre = NOMINAL if prior is None else prior
    yaws = (-0.48, -0.32, -0.16, 0, 0.16, 0.32, 0.48) if FIX_WIDE else (-0.16, 0, 0.16)
    starts = [centre + offset for offset in product((-0.03, 0, 0.03), (-0.03, 0, 0.03), yaws)]
    pose = min(starts, key=cost) if prior is None else np.asarray(prior)
    span = 0.63 if FIX_WIDE else 0.55  # engine cap: ±35° fixture yaw
    lo, hi = NOMINAL - [0.065, 0.065, span], NOMINAL + [0.065, 0.065, span]
    pose = np.clip(pose, lo, hi)
    for _ in range(7):
        pairs = [(i, points[d < 6], px[d < 6]) for i, points, px, d in matches(pose)]
        if sum(len(x) for _, x, _ in pairs) < 14:
            return None

        def residual(p):
            return np.concatenate([(project(_base(points, p), cameras[i])[0] * SIZE - 0.5 - target).ravel()
                                   for i, points, target in pairs])

        fit = least_squares(residual, pose, bounds=(lo, hi), loss="soft_l1", f_scale=1., max_nfev=10)
        if np.linalg.norm(fit.x - pose) < 1e-5:
            break
        pose = fit.x
    final = cost(pose)
    if with_cost:
        return (pose, final) if final < 3.5 else None
    return pose if final < 3.5 else None
