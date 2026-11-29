"""Cyan fixture silhouette fit using the published rig (team PR #9)."""

import base64
from io import BytesIO
from itertools import product

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from smolvla.safety import palm_kinematics


TABLE_Z = -.187
SIZE = np.array([256, 144])
NOMINAL = np.array([.594, .009, -np.pi / 2])
BOUNDS = np.array([.065, .065, .55])
BOXES = np.array([list(product(x, (-.115, .115), (0., z)))
                  for x, z in (((-.125, -.026), .022), ((-.026, .125), .115))])


def camera_axes(x, y):
    x = np.asarray(x) / np.linalg.norm(x)
    y = np.asarray(y) - x * (y @ x)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


LEFT = (np.array([1.0258, .3027, .0043]),
        camera_axes([-.57209, .82018, -.00376], [-.09034, -.05846, .99419]), 54.9)
RIGHT = (np.array([1.1212, -.1976, .3731]),
         camera_axes([.43279, .90074, -.03695], [-.59615, .31670, .73777]), 54.9)
WRIST_MOUNT = camera_axes([-1., 0., 0.], [0., .92388, .38268])


def world(points, fixture):
    return Rotation.from_euler("z", fixture[2]).apply(np.asarray(points).reshape(-1, 3)).reshape(
        np.shape(points)) + [fixture[0], fixture[1], TABLE_Z]


def project(points, camera):
    origin, rotation, fovy = camera
    local = (points - origin) @ rotation
    depth = -local[..., 2]
    focal = SIZE[1] / (2 * np.tan(np.deg2rad(fovy) / 2))
    return SIZE / 2 - .5 + local[..., :2] / np.maximum(depth[..., None], 1e-7) * [focal, -focal], depth


def rgb_view(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return np.asarray(image.convert("RGB").resize(tuple(SIZE), Image.Resampling.BILINEAR))


def boundary(encoded):
    hsv = cv2.cvtColor(rgb_view(encoded), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (76, 48, 28), (112, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0]
    points = points[((points > 2) & (points < SIZE - 3)).all(axis=1)]
    return cKDTree(points) if cv2.contourArea(contour) >= 140 and len(points) >= 14 else None


def silhouette(fixture, camera):
    projected, depth = project(world(BOXES, fixture), camera)
    hulls = []
    for pixels, front in zip(projected, depth > .01, strict=True):
        indices = np.flatnonzero(front)
        if len(indices) > 2:
            hull = cv2.convexHull(pixels[indices].astype(np.float32), returnPoints=False)
            indices = indices[hull.ravel()]
        hulls.append(indices)
    all_points, all_pixels = [], []
    for i, hull in enumerate(hulls):
        if len(hull) < 3:
            continue
        other = projected[1 - i, hulls[1 - i]].astype(np.float32)
        for a, b in zip(hull, np.roll(hull, 1), strict=True):
            length = np.linalg.norm(projected[i, a] - projected[i, b])
            line = np.linspace(BOXES[i, a], BOXES[i, b], int(np.clip(length / 3, 2, max(SIZE))))
            pixels, depth = project(world(line, fixture), camera)
            keep = [d > .01 and ((p > 2) & (p < SIZE - 3)).all()
                    and (len(other) < 3 or cv2.pointPolygonTest(other, tuple(p), True) < -.35)
                    for p, d in zip(pixels, depth, strict=True)]
            all_points.extend(line[keep])
            all_pixels.extend(pixels[keep])
    return np.asarray(all_points).reshape(-1, 3), np.asarray(all_pixels).reshape(-1, 2)


def locate_tray(images, joints):
    palm, rotation, _ = palm_kinematics(joints)
    tool = rotation @ Rotation.from_euler("z", np.pi / 2).as_matrix()
    wrist = (palm + tool @ [.014, .1103, .0649 - .1314], tool @ WRIST_MOUNT, 61.1)
    observed = []
    for view, camera in zip(("left", "wrist", "right"), (LEFT, wrist, RIGHT), strict=True):
        try:
            tree = boundary(images[view])
        except (KeyError, OSError, ValueError):
            continue
        if tree is not None:
            observed.append((tree, camera))
    if len(observed) < 2:
        return None

    def matches(pose):
        for tree, camera in observed:
            points, pixels = silhouette(pose, camera)
            errors, indices = tree.query(pixels)
            yield camera, points, tree.data[indices], errors

    def cost(pose):
        scores = [np.minimum(d, 9).mean() if len(d) else 9. for _, _, _, d in matches(pose)]
        return np.mean(scores)

    starts = [NOMINAL + offset for offset in product((-.03, 0, .03), (-.03, 0, .03), (-.16, 0, .16))]
    pose = min(starts, key=cost)
    for _ in range(7):
        pairs = [(cam, points[d < 6], pixels[d < 6]) for cam, points, pixels, d in matches(pose)]
        if sum(len(points) >= 14 for _, points, _ in pairs) < 2:
            return None

        def residual(pose):
            return np.concatenate([(project(world(points, pose), cam)[0] - pixels).ravel()
                                   for cam, points, pixels in pairs])

        fit = least_squares(residual, pose, bounds=(NOMINAL - BOUNDS, NOMINAL + BOUNDS),
                            loss="soft_l1", max_nfev=10)
        if np.linalg.norm(fit.x - pose) < 1e-5:
            break
        pose = fit.x
    return world([-.0735, 0., .004], pose) if cost(pose) < 3.5 else None
