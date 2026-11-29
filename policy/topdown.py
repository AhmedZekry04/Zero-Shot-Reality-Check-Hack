"""Top-down part inventory from the wrist camera (classical, no learned weights).

From a survey pose the wrist camera looks down at the bench (~1.5 mm per pixel at 0.4 m). The grey PLA parts are
bright and unsaturated against the dark tabletop; the fixture is saturated cyan and the gripper is dark, so a
brightness/saturation threshold isolates every part. Each blob is back-projected onto a horizontal plane with the
exact wrist camera model, measured in millimetres and classified against the kit's published dimensions:

* elongated, one end wider (the head)  -> bolt lying on its side, sized by its overall length;
* elongated, uniform width             -> nut standing on a flat ("on edge");
* round with a hole                    -> nut (six-fold outline) or washer (circular), sized by its area;
* round without a hole                 -> bolt standing on its head, sized by its head.

Conventions match policy/scene_perception.py: bolt axis is a unit vector pointing from the tip toward the head;
nut yaw is the angle of a flat's outward normal (mod 60 degrees); positions are body centres in the robot base frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import itertools
import math

import numpy as np

from .camera_geometry import HEIGHT, WIDTH, camera_rig
from .skills import TABLE_Z

# Kit dimensions in mm (participant pack fasteners manifest).
BOLTS = {"bolt_m16x50": (16, 50, 10.0, 24), "bolt_m24x70": (24, 70, 15.0, 36), "bolt_m30x100": (30, 100, 18.7, 46)}
NUTS = {"nut_m12": (18, 10.8), "nut_m16": (24, 14.8), "nut_m20": (30, 18.0),
        "nut_m24": (36, 21.5), "nut_m30": (46, 25.6), "nut_m36": (55, 31.0)}
WASHERS = {"washer_m12": (24, 2.5), "washer_m16": (30, 3.0), "washer_m20": (37, 3.0), "washer_m33": (60, 5.0)}

V_MIN = 110                     # minimum brightness of a (possibly shadowed) part pixel
WORKSPACE = ((0.48, 1.02), (-0.66, 0.42))   # bench area, base frame x and y (m); bolt-like room features at x 0.40-0.46; task parts start at x >= 0.516
MIN_SCORE = 0.15
MIN_AREA_PX = 30
HEX_HARMONIC = 0.085
LARGE_RING_HEX = float(__import__("os").environ.get("ZS_RING", "0.063"))  # M33 washer <= 0.061, M36 nut >= 0.065


@dataclass(frozen=True)
class Detection:
    sku: str
    kind: str                   # bolt | nut | washer
    pose: str                   # lying | standing | flat | edge
    position: np.ndarray        # body centre, base frame (m)
    axis: np.ndarray            # bolt: tip -> head; flat nut/washer: +z
    yaw: float | None           # bolt: atan2 of the horizontal axis; nut: flat-normal angle mod 60 deg
    size_mm: dict
    score: float                # 0..1 classification confidence


def _rays(camera, uv):
    rotation = camera[3:12].reshape(3, 3)
    focal = 0.5 / np.tan(np.deg2rad(camera[12]) / 2)
    coords = (uv - 0.5) / focal * [WIDTH / HEIGHT, -1]
    rays = np.c_[coords, -np.ones(len(coords))] @ rotation.T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _on_plane(camera, pixels, image_shape, z):
    """Pixel coordinates (x, y) of an image of shape (H, W) -> points on the horizontal plane at height z."""
    h, w = image_shape[:2]
    uv = (np.asarray(pixels, float) + 0.5) / [w, h]
    rays = _rays(camera, uv)
    t = (z - camera[2]) / np.where(np.abs(rays[:, 2]) < 1e-6, -1e-6, rays[:, 2])
    return camera[:3] + t[:, None] * rays


# Finger-pad tips are rigidly in view of the wrist camera (gripper open): pixel boxes (x0, y0, x1, y1) at 640x360.
_STATIC = ((193, 272, 224, 296), (477, 272, 508, 294))


def part_mask(rgb, *, s_max=22, v_min=V_MIN):
    """Neutral (unsaturated) pixels: the grey PLA parts. The wood tabletop is S~50 even in shadow, the fixture is
    saturated cyan and the gripper is dark, so low saturation isolates the parts including shadowed ones."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    mask = (((s <= s_max) & (v >= v_min)) | ((v >= 150) & (s <= 60))).astype(np.uint8)
    h, w = mask.shape
    for x0, y0, x1, y1 in _STATIC:
        sx, sy = w / 640, h / 360
        mask[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _harmonic6(points):
    centre = points.mean(axis=0)
    d = points - centre
    r, theta = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    c6 = np.mean(r * np.exp(-6j * theta))
    return 2 * abs(c6) / max(r.mean(), 1e-9), float(-np.angle(c6) / 6)  # amplitude ratio, corner angle


def _width_profile(points, axis2d):
    """Widths of the first and last thirds of a blob along axis2d (to find the bolt head)."""
    s = points @ axis2d
    n = np.array([-axis2d[1], axis2d[0]])
    t = points @ n
    lo, hi = s.min(), s.max()
    third = (hi - lo) / 3
    a = t[s < lo + third]
    b = t[s > hi - third]
    width = lambda v: (v.max() - v.min()) if len(v) > 2 else 0.0
    return width(a), width(b), lo, hi


# Lying-bolt blob size vs kit dimensions, fitted on 84 validation bolts: length ~1.07 x (L + head), width ~1.10 x head AF.
LEN_FACTOR, WIDTH_FACTOR = 1.07, 1.10
# Nuts on edge seen from the survey poses: equivalent blob diameter (mm), from 48 rendered edge nuts.
EDGE_EQD = {"nut_m24": 37.0, "nut_m30": 47.0, "nut_m36": 57.0}


def _bolt_cost(total, width, sku, scale=0.0):
    _, l, hh, af = BOLTS[sku]
    return ((math.log(max(total, 1.0) / (LEN_FACTOR * (l + hh))) - scale) / 0.06) ** 2 + (
        (math.log(max(width, 1.0) / (WIDTH_FACTOR * af)) - scale) / 0.09) ** 2


def classify_blob(camera, contour, filled_area_px, hole_area_px, image_shape, prefer=None, edge_nuts=False):
    """Return a Detection for one blob, or None if it does not look like a kit part."""
    px = contour.reshape(-1, 2).astype(float)
    if len(px) < 8:
        return None
    hole_frac = hole_area_px / max(filled_area_px, 1)
    pts = _on_plane(camera, px, image_shape, TABLE_Z + 0.012)[:, :2] * 1000.0    # mm, provisional plane
    (cx, cy), (w, h), _ = cv2.minAreaRect(pts.astype(np.float32))
    length, width = max(w, h), max(min(w, h), 1e-6)
    aspect = length / width
    if length < 12 or length > 170:
        return None

    if aspect >= 1.6:   # elongated: lying bolt or nut on edge
        centre = pts.mean(axis=0)
        cov = np.cov((pts - centre).T)
        evals, evecs = np.linalg.eigh(cov)
        axis2d = evecs[:, 1]
        wa, wb, lo, hi = _width_profile(pts, axis2d)
        if max(wa, wb) / max(min(wa, wb), 1e-6) >= 1.18:    # one end wider -> bolt head
            if wa > wb:
                axis2d = -axis2d
            total = hi - lo
            sku = min(BOLTS, key=lambda k: _bolt_cost(total, width, k))
            d, l, hh, af = BOLTS[sku]
            err = abs(LEN_FACTOR * (l + hh) - total) / (LEN_FACTOR * (l + hh))
            z_c = TABLE_Z + 0.5 * af / 1000
            pts_c = _on_plane(camera, px, image_shape, z_c)[:, :2] * 1000.0
            s = pts_c @ axis2d
            mid = 0.5 * (s.min() + s.max())
            n = np.array([-axis2d[1], axis2d[0]])
            perp = np.median(pts_c @ n)
            xy = (mid * axis2d + perp * n) / 1000.0
            axis = np.array([axis2d[0], axis2d[1], 0.0])
            return Detection(sku, "bolt", "lying", np.array([xy[0], xy[1], z_c]), axis,
                             float(np.arctan2(axis[1], axis[0])), {"length": total, "width": width},
                             float(np.clip(1.0 - 3 * err, 0.0, 1.0)))
        if aspect >= 2.6:      # long and uniform: a bolt shank with its head hidden (occluded) -- low confidence
            sku = min(BOLTS, key=lambda k: abs(0.95 * BOLTS[k][1] - length))
            d, l, hh, af = BOLTS[sku]
            z_c = TABLE_Z + 0.5 * af / 1000
            xy = _on_plane(camera, px, image_shape, z_c)[:, :2].mean(axis=0)
            axis = np.array([axis2d[0], axis2d[1], 0.0])
            return Detection(sku, "bolt", "lying", np.array([xy[0], xy[1], z_c]), axis,
                             float(np.arctan2(axis[1], axis[0])), {"length": length, "width": width}, 0.3)
        # uniform width: nut standing on a flat
        sku = min(NUTS, key=lambda k: abs(NUTS[k][0] * 1.08 - length) + abs(NUTS[k][1] - width))
        af, th = NUTS[sku]
        z_c = TABLE_Z + 0.5 * af / 1000
        xy = _on_plane(camera, px, image_shape, z_c)[:, :2].mean(axis=0)
        normal2d = np.array([-axis2d[1], axis2d[0]])
        return Detection(sku, "nut", "edge", np.array([xy[0], xy[1], z_c]),
                         np.array([normal2d[0], normal2d[1], 0.0]), None, {"length": length, "width": width}, 0.5)

    area_mm2 = cv2.contourArea(pts.astype(np.float32))
    eq_d = np.sqrt(4 * area_mm2 / np.pi)
    amp6, corner = _harmonic6(pts)
    if hole_frac >= 0.06:   # ring: nut (hexagon) or washer (circle)
        # large rings: the M33 washer reads amp6 <= 0.061 and the M36 nut (chamfered, looks round) >= 0.065
        threshold = HEX_HARMONIC
        if eq_d >= 52:  # the M36 nut or the M33 washer; the instruction's part kind decides the ambiguous band
            threshold = {"nut": 0.040, "washer": HEX_HARMONIC}.get(prefer, LARGE_RING_HEX)
        hexagonal = amp6 >= threshold
        if hexagonal:
            sku = min(NUTS, key=lambda k: abs(NUTS[k][0] * 1.02 - eq_d))
            af, th = NUTS[sku]
            z_top = TABLE_Z + th / 1000
            ptop = _on_plane(camera, px, image_shape, z_top)[:, :2]
            amp6, corner = _harmonic6(ptop * 1000.0)
            xy = ptop.mean(axis=0)
            yaw = (corner + np.pi / 6) % (np.pi / 3)
            err = abs(af * 1.02 - eq_d) / (af * 1.02)
            return Detection(sku, "nut", "flat", np.array([xy[0], xy[1], TABLE_Z + th / 2000]),
                             np.array([0.0, 0.0, 1.0]), float(yaw), {"eq_d": eq_d, "amp6": amp6},
                             float(np.clip(1.0 - 3 * err, 0.0, 1.0)))
        sku = min(WASHERS, key=lambda k: abs(WASHERS[k][0] * 0.95 - eq_d))
        od, th = WASHERS[sku]
        xy = _on_plane(camera, px, image_shape, TABLE_Z + th / 1000)[:, :2].mean(axis=0)
        err = abs(od * 0.95 - eq_d) / (od * 0.95)
        return Detection(sku, "washer", "flat", np.array([xy[0], xy[1], TABLE_Z + th / 2000]),
                         np.array([0.0, 0.0, 1.0]), None, {"eq_d": eq_d, "amp6": amp6},
                         float(np.clip(1.0 - 3 * err, 0.0, 1.0)))
    # big, round-ish and no hole: a flat kit nut or washer this size always shows its hole at survey range, so
    # it is a nut standing on a flat seen obliquely (validation: 48 of ~60 such blobs; flat clutter is <= 30 mm)
    if edge_nuts and eq_d >= 33:
        sku = min(EDGE_EQD, key=lambda k: abs(EDGE_EQD[k] - eq_d))
        af, th = NUTS[sku]
        z_c = TABLE_Z + 0.5 * af / 1000
        pc = _on_plane(camera, px, image_shape, z_c)[:, :2]
        evals, evecs = np.linalg.eigh(np.cov((pc - pc.mean(axis=0)).T))
        minor = evecs[:, 0]  # the thickness direction: the nut's axis
        xy = pc.mean(axis=0)
        return Detection(sku, "nut", "edge", np.array([xy[0], xy[1], z_c]), np.array([minor[0], minor[1], 0.0]), None,
                         {"eq_d": eq_d, "amp6": amp6, "unresolved_hole": 1.0, "aspect": aspect}, 0.45)
    # round without a hole and no vertical evidence: a small part whose hole is not resolved at this range
    if amp6 >= HEX_HARMONIC:
        sku = min(NUTS, key=lambda k: abs(NUTS[k][0] * 1.02 - eq_d))
        th = NUTS[sku][1]
        kind = "nut"
    else:
        sku = min(WASHERS, key=lambda k: abs(WASHERS[k][0] * 0.95 - eq_d))
        th = WASHERS[sku][1]
        kind = "washer"
    xy = _on_plane(camera, px, image_shape, TABLE_Z + th / 1000)[:, :2].mean(axis=0)
    return Detection(sku, kind, "flat", np.array([xy[0], xy[1], TABLE_Z + th / 2000]), np.array([0.0, 0.0, 1.0]),
                     None, {"eq_d": eq_d, "amp6": amp6, "unresolved_hole": 1.0, "aspect": aspect, "length": length, "width": width}, 0.25)


def inventory(rgb, joints, *, fixture=None, camera=None, prefer=None, edge_nuts=False):
    """All kit parts visible in a wrist image taken at `joints`. `fixture` (x, y, yaw) masks the fixture footprint."""
    camera = camera_rig(np.asarray(joints, float))[1] if camera is None else camera
    mask = part_mask(rgb)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    found = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] != -1:         # holes are handled with their parent
            continue
        filled = cv2.contourArea(contour)
        if filled < MIN_AREA_PX:
            continue
        hole = 0.0
        child = hierarchy[0][i][2]
        while child != -1:
            hole += cv2.contourArea(contours[child])
            child = hierarchy[0][child][0]
        det = classify_blob(camera, contour, filled, hole, rgb.shape, prefer, edge_nuts)
        if det is None:
            continue
        (x0, x1), (y0, y1) = WORKSPACE
        if not (x0 <= det.position[0] <= x1 and y0 <= det.position[1] <= y1) or det.score < MIN_SCORE:
            continue
        if fixture is not None:
            fx, fy, fyaw = fixture
            c, s = np.cos(fyaw), np.sin(fyaw)
            local = np.array([[c, s], [-s, c]]) @ (det.position[:2] - [fx, fy])
            if abs(local[0]) < 0.135 and abs(local[1]) < 0.125:   # on the fixture, not a free part
                continue
        found.append(det)
    return found


def merge(*inventories, radius=0.03):
    """Combine inventories from several views: one detection per physical part (by position), best fit wins."""
    pool = sorted((d for inv in inventories for d in inv), key=lambda d: -d.score)
    kept = []
    for det in pool:
        if all(np.linalg.norm(det.position[:2] - k.position[:2]) >= radius for k in kept):
            kept.append(det)
    return kept


def assign_bolts(dets):
    """The kit holds one bolt of each size: give the lying bolts their sizes jointly. A room can make every blob
    read 15-20% large; one shared scale (prior: none) plus length and head-width residuals keeps the ranking, and
    head widths (AF ratios 1.5 and 1.28) separate M16/M24 from M24/M30 where length ratios (both ~1.40) cannot."""
    bolts = [d for d in dets if d.kind == "bolt" and d.pose == "lying" and "width" in d.size_mm and d.score > 0.31]
    if len(bolts) < 2:
        return list(dets)
    bolts = sorted(bolts, key=lambda d: -d.score)[:len(BOLTS)]
    if len({d.sku for d in bolts}) == len(bolts):
        return list(dets)  # no two bolts claim one size: the per-bolt sizes stand
    best = None
    for skus in itertools.permutations(BOLTS, len(bolts)):
        resid = []
        for d, k in zip(bolts, skus):
            _, l, hh, af = BOLTS[k]
            resid.append((math.log(max(d.size_mm["length"], 1.0) / (LEN_FACTOR * (l + hh))), 0.06))
            resid.append((math.log(max(d.size_mm["width"], 1.0) / (WIDTH_FACTOR * af)), 0.09))
        w = [1 / sd ** 2 for _, sd in resid]
        scale = sum(v * wi for (v, _), wi in zip(resid, w)) / (sum(w) + 1 / 0.10 ** 2)
        cost = sum(((v - scale) / sd) ** 2 for v, sd in resid) + (scale / 0.10) ** 2
        if best is None or cost < best[0]:
            best = (cost, skus)
    relabel = {id(d): k for d, k in zip(bolts, best[1])}
    out = []
    for d in dets:
        sku = relabel.get(id(d))
        if sku is None or sku == d.sku:
            out.append(d)
            continue
        z_c = TABLE_Z + 0.5 * BOLTS[sku][3] / 1000
        out.append(replace(d, sku=sku, position=np.array([d.position[0], d.position[1], z_c])))
    return out


# A bolt leaning on its head against the fixture's -y face (engine start pose "leaning"): its head centre sits at a
# fixed fixture-local x for each size (tip on the face at ~0.135), measured on 24 rendered starts; size from the
# blob width (head AF x ~1.07), which the lean does not distort the way it does the length.
LEAN_HEAD = {"bolt_m16x50": (0.161, 0.0105), "bolt_m24x70": (0.178, 0.016), "bolt_m30x100": (0.193, 0.0195)}
LEAN_BAND = ((0.12, 0.215), 0.12)
LEAN_AXIS_MIN = float(__import__("os").environ.get("ZS_LEAN_AXIS", "0.7"))


def leaning(dets, fixture):
    """{sku: (head centre xyz, away-from-face unit xy)} for bolt blobs in the lean band beside the fixture face."""
    if fixture is None:
        return {}
    fx, fy, fyaw = fixture
    c, s = math.cos(fyaw), math.sin(fyaw)
    out = {}
    for d in dets:
        if d.kind != "bolt" or d.pose != "lying" or "width" not in d.size_mm:
            continue
        lx = (d.position[0] - fx) * c + (d.position[1] - fy) * s
        ly = -(d.position[0] - fx) * s + (d.position[1] - fy) * c
        if not (LEAN_BAND[0][0] <= lx <= LEAN_BAND[0][1] and abs(ly) <= LEAN_BAND[1]):
            continue
        if abs(d.axis[0] * c + d.axis[1] * s) < LEAN_AXIS_MIN:  # a lean projects perpendicular to the face
            continue
        sku = min(BOLTS, key=lambda k: abs(math.log(max(d.size_mm["width"], 1.0) / (WIDTH_FACTOR * BOLTS[k][3]))))
        hx, hz = LEAN_HEAD[sku]
        head = np.array([fx + hx * c - ly * s, fy + hx * s + ly * c, TABLE_Z + hz])
        out[sku] = (head, np.array([c, s]), d)
    return out


def standing_base(det, camera):
    """Base xy of a bolt standing on its head, from its top-down blob in one wrist view. The blob mean is measured
    on the plane at z_c (half the head width); a vertical bolt of total height H smears radially away from the
    camera, its top projecting at C + (B - C) k with k = (Zc - z_c) / (Zc - H), so B = (2M - C (1 - k)) / (1 + k)."""
    _, length, head, af = BOLTS[det.sku]
    height = (length + head) / 1000
    z_c = TABLE_Z + 0.5 * af / 1000
    cz = camera[2] - TABLE_Z
    k = (cz - (z_c - TABLE_Z)) / max(cz - height, 0.05)
    mean, cam = np.asarray(det.position[:2], float), np.asarray(camera[:2], float)
    return (2 * mean - cam * (1 - k)) / (1 + k)
