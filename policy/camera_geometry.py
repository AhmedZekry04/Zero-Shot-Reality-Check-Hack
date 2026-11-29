"""Pinhole projections for the published UR12e camera rig."""
from __future__ import annotations

import numpy as np

from .skills import PALM_POSITION, palm_kinematics, yaw

CAMERAS = ("left", "wrist", "right")
WIDTH, HEIGHT = 256, 144


def camera_frame(axes):
    x, y = np.reshape(axes, (2, 3))
    x = x / np.linalg.norm(x)
    y = y - x * (y @ x)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def calibration(position, rotation, fovy):
    return np.r_[position, rotation.ravel(), fovy]


LEFT = calibration([1.0258, 0.3027, 0.0043],
                   camera_frame([-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419]), 54.9)
RIGHT = calibration([1.1212, -0.1976, 0.3731],
                    camera_frame([0.43279, 0.90074, -0.03695, -0.59615, 0.31670, 0.73777]), 54.9)
WRIST_MOUNT = camera_frame([-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268])
WRIST_OFFSET = np.array([0.0140, 0.1103, 0.0649]) - PALM_POSITION
SIDE = np.stack((LEFT, RIGHT))
POSITION_SCALE = 0.015
CAL_CLIP = 4.0 if __import__("os").environ.get("ZS_CAL_WIDE", "1") == "1" else 2.0  # side-camera correction, in scale units
ROTATION_SCALE = np.deg2rad(1.5)


def camera_rig(joints):
    palm, rotation, _ = palm_kinematics(joints)
    tool = rotation @ yaw(np.pi / 2)
    return np.stack((LEFT, calibration(palm + tool @ WRIST_OFFSET, tool @ WRIST_MOUNT, 61.1), RIGHT))


def side_corrections(cameras):
    side = cameras[..., [0, 2], :]
    delta = (side[..., :3] - SIDE[:, :3]) / POSITION_SCALE
    nominal = SIDE[:, 3:12].reshape(2, 3, 3)
    relative = nominal.transpose(0, 2, 1) @ side[..., 3:12].reshape(*side.shape[:-1], 3, 3)
    rotvec = np.stack((relative[..., 2, 1] - relative[..., 1, 2],
                       relative[..., 0, 2] - relative[..., 2, 0],
                       relative[..., 1, 0] - relative[..., 0, 1]), -1) / (2 * ROTATION_SCALE)
    return np.concatenate((delta, rotvec), axis=-1)


def calibrated_rig(joints, correction):
    rig = camera_rig(joints)
    for i in (0, 2):
        row = np.clip(correction[i], -CAL_CLIP, CAL_CLIP)
        rig[i, :3] += POSITION_SCALE * row[:3]
        vector = ROTATION_SCALE * row[3:]
        angle = np.linalg.norm(vector)
        if angle > 1e-8:
            x, y, z = vector / angle
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
            rig[i, 3:12] = (rig[i, 3:12].reshape(3, 3) @ rotation).ravel()
    return rig


def project(points, camera):
    rotation = camera[3:12].reshape(3, 3)
    local = (points - camera[:3]) @ rotation
    depth = -local[..., 2]
    focal = 0.5 / np.tan(np.deg2rad(camera[12]) / 2)
    xy = 0.5 + local[..., :2] / np.maximum(depth[..., None], 1e-7) * [focal * HEIGHT / WIDTH, -focal]
    return xy, (depth > 0.01) & ((0 <= xy) & (xy <= 1)).all(axis=-1)


def triangulate(pixels, cameras, weights):
    """Weighted intersection of calibrated rays; reject degenerate rays."""
    if len(weights) < 2 or not (np.asarray(weights) > 0).all():
        return None
    rotations = cameras[:, 3:12].reshape(-1, 3, 3)
    f = 0.5 / np.tan(np.deg2rad(cameras[:, 12]) / 2)
    coords = (pixels - 0.5) / f[:, None] * [WIDTH / HEIGHT, -1]
    rays = np.einsum("vij,vj->vi", rotations, np.c_[coords, -np.ones(len(coords))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    planes = weights[:, None, None] * (np.eye(3) - rays[:, :, None] * rays[:, None, :])
    matrix = planes.sum(axis=0)
    if np.linalg.cond(matrix) > 1e3:
        return None
    point = np.linalg.solve(matrix, np.einsum("vij,vj->i", planes, cameras[:, :3]))
    return point if np.all(np.einsum("vi,vi->v", point - cameras[:, :3], rays) > 0) else None
