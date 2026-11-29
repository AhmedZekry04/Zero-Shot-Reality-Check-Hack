"""Estimate the seated fixture's x, y and yaw from its cyan outer silhouette."""
from contextlib import contextmanager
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
# Printed body (engine assets/fixture/fixture_body.stl): the block's four top edges carry a 2 mm 45 deg chamfer (its top
# face spans x -24..123, |y| <= 113 mm; its side faces stop at 113 mm). Sharp boxes put the silhouette's top edges up to
# 2 mm too far out, which shifts the fit toward the side of the fixture the camera looks at (~+0.4 mm fixture y).
V2 = __import__("os").environ.get("ZS_FIX_V2", "0") == "1"  # chamfered block + finger mask + 15 fit rounds
CHAMFER = __import__("os").environ.get("ZS_FIX_CHAMFER", "1" if V2 else "0") == "1"
# The open gripper's fingers cover fixed wrist-image pixels (the camera rides on the gripper); where they cross the
# fixture the cyan outline follows the finger, not the fixture (~+0.5 mm fixture y in the survey fit). Drop both the
# contour pixels and the model edge samples that fall on them (only for views taken with the gripper open).
FINGERS = __import__("os").environ.get("ZS_FIX_FINGERS", "1" if V2 else "0") == "1"
# The hover refine runs with the gripper closed on the carried part: mask the fingers at the current opening (engine
# table, policy/finger_masks.py) and the space between them, where the part hangs.
HOVER_FINGERS = __import__("os").environ.get("ZS_FIX_HOVER_FINGERS", "0") == "1"
ITERS = int(__import__("os").environ.get("ZS_FIX_ITERS", "15" if V2 else "7"))  # correspondence rounds of the fit
NFEV = int(__import__("os").environ.get("ZS_FIX_NFEV", "10"))  # least-squares evaluations per round
# Open 2F-140 fingers in the 256x144 wrist image (engine segmentation render, identical at every arm pose).
_OPEN_FINGERS = (
    ((173, 85), (172, 99), (174, 103), (176, 105), (182, 117), (186, 122), (188, 127), (195, 127), (196, 128),
     (190, 143), (208, 143), (209, 137), (211, 133), (215, 133), (216, 134), (218, 143), (245, 143), (241, 135),
     (239, 128), (233, 118), (229, 116), (222, 116), (222, 117), (220, 118), (214, 116), (213, 114), (209, 112),
     (206, 112), (198, 102), (193, 98), (190, 98), (179, 85)),
    ((97, 85), (92, 85), (86, 97), (84, 99), (80, 99), (74, 107), (66, 108), (66, 109), (64, 110), (64, 115),
     (65, 116), (64, 117), (60, 118), (58, 116), (52, 116), (46, 120), (46, 125), (44, 131), (44, 137), (42, 143),
     (63, 143), (63, 135), (67, 133), (70, 134), (72, 141), (74, 143), (97, 143), (87, 129), (89, 126), (89, 124),
     (91, 121), (91, 118), (95, 110), (95, 107), (99, 99), (99, 93), (98, 92), (98, 86)),
)
_FINGER_PAD = 2  # px around the fingers: anti-aliased edge and the gripper's small play


def finger_mask():
    """Wrist-image pixels (rows, cols) at or next to the open gripper's fingers."""
    global _FINGER_MASK
    if _FINGER_MASK is None:
        mask = np.zeros((int(SIZE[1]), int(SIZE[0])), np.uint8)
        cv2.fillPoly(mask, [np.array(p, np.int32) for p in _OPEN_FINGERS], 1)
        _FINGER_MASK = cv2.dilate(mask, np.ones((2 * _FINGER_PAD + 1,) * 2, np.uint8)).astype(bool)
    return _FINGER_MASK


_FINGER_MASK = None


def held_mask(gripper):
    """Wrist-image pixels covered by the fingers at opening `gripper` (0 closed .. 1 open) and by a part held between
    them: the convex hull of the two nearest tabulated openings' fingers, padded."""
    from .finger_masks import masks
    fractions, table = masks()
    i = int(np.clip(np.searchsorted(fractions, gripper), 1, len(fractions) - 1))
    union = (table[i - 1] | table[i]).astype(np.uint8)
    points = cv2.findNonZero(union)
    hull = np.zeros_like(union)
    cv2.fillPoly(hull, [cv2.convexHull(points)], 1)
    return cv2.dilate(hull, np.ones((2 * _FINGER_PAD + 1,) * 2, np.uint8)).astype(bool)


_BOX_BASE = np.array(list(product((-0.125, -0.026), (-0.115, 0.115), (0., 0.022))))
_BOX_CHAMFERED = np.array([*product((-0.026, 0.125), (-0.115, 0.115), (0., 0.113)),
                           *product((-0.024, 0.123), (-0.113, 0.113), (0.115,))])
_BOX_SHARP = np.array(list(product((-0.026, 0.125), (-0.115, 0.115), (0., 0.115))))
_BOXES = [_BOX_BASE, _BOX_CHAMFERED if CHAMFER else _BOX_SHARP]
_DEFAULTS = {"chamfer": CHAMFER, "fingers": FINGERS, "iters": ITERS}


def set_v2(on):
    """Per-episode switch (policy.assembly): False = the pre-V2 fit exactly (sharp block, no finger mask, 7 rounds);
    True = this module's configured defaults."""
    global _BOXES, FINGERS, ITERS
    chamfer = _DEFAULTS["chamfer"] if on else False
    _BOXES = [_BOX_BASE, _BOX_CHAMFERED if chamfer else _BOX_SHARP]
    FINGERS = _DEFAULTS["fingers"] if on else False
    ITERS = _DEFAULTS["iters"] if on else 7


@contextmanager
def v2_fit():
    """The V2 fit (chamfered block, open-finger mask, 15 rounds) for the calls inside, whatever this episode's setting;
    restores the episode's fit afterwards (ZS_FIX_V2_FAMILY: V2 for washer/through-washer steps only)."""
    global _BOXES, FINGERS, ITERS
    saved = _BOXES, FINGERS, ITERS
    _BOXES, FINGERS, ITERS = [_BOX_BASE, _BOX_CHAMFERED], True, 15
    try:
        yield
    finally:
        _BOXES, FINGERS, ITERS = saved


def _base(points, fixture):
    return points @ yaw(fixture[2]).T + [fixture[0], fixture[1], TABLE_Z]


def seat_observations(fixture):
    return [SeatObservation(name, kind, size, tuple(_base(np.asarray(local), fixture)))
            for name, kind, size, local in SEATS]


def _boundary(rgb, occluder=None):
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
    keep = (points > 2).all(axis=1) & (points < SIZE - 3).all(axis=1)
    if occluder is not None:
        keep &= ~occluder[np.clip(points[:, 1], 0, occluder.shape[0] - 1), np.clip(points[:, 0], 0, occluder.shape[1] - 1)]
    return cKDTree(points[keep])


def _silhouette(fixture, camera, occluder=None):
    world = [_base(box, fixture) for box in _BOXES]
    visible = [-(w - camera[:3]) @ camera[3:12].reshape(3, 3)[:, 2] > 0.01 for w in world]
    projected = [project(w, camera)[0] * SIZE - 0.5 for w in world]
    hulls = []
    for image, front in zip(projected, visible, strict=True):
        indices = np.flatnonzero(front)
        hull = cv2.convexHull(image[indices].astype(np.float32), returnPoints=False) if len(indices) >= 3 else None
        hulls.append(indices[hull.ravel()] if hull is not None else indices)
    local, pixels = [], []
    for i in range(2):
        if len(hulls[i]) < 3:
            continue
        other = projected[1 - i][hulls[1 - i]].astype(np.float32)
        for a, b in zip(hulls[i], np.roll(hulls[i], 1), strict=True):
            pa, pb = projected[i][a], projected[i][b]
            count = min(int(SIZE.max()), max(2, int(np.linalg.norm(pa - pb) / 3)))
            line = np.linspace(_BOXES[i][a], _BOXES[i][b], count)
            xy, in_frame = project(_base(line, fixture), camera)
            xy = xy * SIZE - 0.5
            keep = [valid and np.all(p > 2) and np.all(p < SIZE - 3) and
                    (len(other) < 3 or cv2.pointPolygonTest(other, tuple(p), True) < -0.35) and
                    (occluder is None or not occluder[int(round(p[1])), int(round(p[0]))])
                    for p, valid in zip(xy, in_frame, strict=True)]
            local.extend(line[keep])
            pixels.extend(xy[keep])
    return np.asarray(local).reshape(-1, 3), np.asarray(pixels).reshape(-1, 2)


def estimate_fixture(images, cameras, *, prior=None, views=(0, 2), with_cost=False, open_gripper=False, gripper=None):
    """Fit outer edges; return None if RGB provides too little support (with_cost: (pose, cost) or None).
    open_gripper: the wrist view (1) was taken with the gripper open (its fingers are masked when FINGERS);
    gripper: else the opening while holding a part (fingers + part masked when HOVER_FINGERS)."""
    occluders = {1: finger_mask()} if open_gripper and FINGERS else (
        {1: held_mask(float(gripper))} if gripper is not None and HOVER_FINGERS else {})
    observed = [(i, tree) for i in views if (tree := _boundary(images[i], occluders.get(i))) is not None and tree.n]
    if not observed:
        return None

    def matches(pose):
        for i, tree in observed:
            points, xy = _silhouette(pose, cameras[i], occluders.get(i))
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
    for _ in range(ITERS):
        pairs = [(i, points[d < 6], px[d < 6]) for i, points, px, d in matches(pose)]
        if sum(len(x) for _, x, _ in pairs) < 14:
            return None

        def residual(p):
            return np.concatenate([(project(_base(points, p), cameras[i])[0] * SIZE - 0.5 - target).ravel()
                                   for i, points, target in pairs])

        fit = least_squares(residual, pose, bounds=(lo, hi), loss="soft_l1", f_scale=1., max_nfev=NFEV)
        if np.linalg.norm(fit.x - pose) < 1e-5:
            break
        pose = fit.x
    final = cost(pose)
    if with_cost:
        return (pose, final) if final < 3.5 else None
    return pose if final < 3.5 else None
