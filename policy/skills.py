"""Robot-only geometry shared by privileged and observation-only skills."""
from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
DOWN = -UP
RX_90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
JOINT_OFFSETS = np.array([
    [0, 0, 0.1807], [0, 0, 0], [-0.6127, 0, 0],
    [-0.57155, 0, 0.17415], [0, -0.11985, 0], [0, 0.11655, 0],
])
JOINT_ROTATIONS = (np.eye(3), RX_90, np.eye(3), np.eye(3), RX_90, RX_90.T)
PALM_POSITION = np.array([0.0, 0.0, 0.0244 + 0.007 + 0.100])
JOINT_LIMITS = np.array([2 * math.pi, 2 * math.pi, math.radians(160), *([2 * math.pi] * 3)])
TABLE_Z = -0.187
OPEN_PAD_TIP = 0.114630188
CLOSING_LOCAL = np.array([0.0, 1.0, 0.0])


def yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def palm_kinematics(joints):
    """Position, orientation, and geometric Jacobian of gripperframe in base_link."""
    position = np.zeros(3)
    rotation = yaw(math.pi)
    origins, axes = [], []
    for offset, mount, joint in zip(JOINT_OFFSETS, JOINT_ROTATIONS, joints, strict=True):
        position = position + rotation @ offset
        rotation = rotation @ mount
        origins.append(position)
        axes.append(rotation[:, 2])
        rotation = rotation @ yaw(float(joint))
    position = position + rotation @ PALM_POSITION
    jacobian = np.vstack((np.cross(axes, position - origins).T, np.asarray(axes).T))
    return position, rotation @ yaw(-math.pi / 2), jacobian


def palm_down_rotation(closing_world, reference, closing_local):
    """Point the palm down across an object with the shorter of two opposing yaws."""
    closing = np.asarray(closing_world, dtype=float).copy()
    closing[2] = 0
    closing /= np.linalg.norm(closing)
    local = np.column_stack((closing_local, np.cross(UP, closing_local), UP))
    options = [np.column_stack((c, np.cross(DOWN, c), DOWN)) @ local.T for c in (closing, -closing)]
    return max(options, key=lambda rotation: np.trace(reference.T @ rotation))


def palm_delta(joints, target, rotation):
    position, current, jacobian = palm_kinematics(joints)
    linear = np.asarray(target) - position
    linear *= min(1.0, 0.012 / max(np.linalg.norm(linear), 1e-8))
    angular = 0.5 * np.cross(current.T, rotation.T).sum(axis=0)
    angular *= min(1.0, 0.10 / max(np.linalg.norm(angular), 1e-8))
    weighted = np.r_[linear, 0.6 * angular]
    step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), weighted)
    delta = np.clip(step, -0.045, 0.045)
    return np.clip(joints + delta, -JOINT_LIMITS, JOINT_LIMITS) - joints


def grasp_target(name, position, axis, reference, *, near_head=False):
    """Palm pose for a top-down grasp of a visually localized part."""
    kind, size = name.split("_", 1)
    target = position.copy()
    closing = reference @ CLOSING_LOCAL
    if kind == "bolt":
        diameter, length = (float(mm) / 1000 for mm in size[1:].split("x"))
        shank_fraction = 0.2 if near_head else 0.5
        target += axis * ((0.5 - shank_fraction) * length - 0.32 * diameter)
        if np.linalg.norm(axis[:2]) > 0.05:
            closing = np.cross(UP, axis)
        if axis[2] > 0.25:
            return None
        if axis[2] > -0.25:
            target[2] = TABLE_Z + OPEN_PAD_TIP + (0.012 if diameter <= 0.016 else 0.004)
        else:
            target[2] = max(TABLE_Z + OPEN_PAD_TIP + 0.003, target[2] + OPEN_PAD_TIP - 0.007)
    else:
        if abs(axis[2]) < 0.85:
            return None
        if kind == "washer":
            target[2] = TABLE_Z + OPEN_PAD_TIP + 0.001
        else:
            diameter = float(size[1:]) / 1000
            target[2] += OPEN_PAD_TIP + 0.4 * diameter - 0.010
    if np.linalg.norm(closing[:2]) < 0.05:
        closing = reference[:, 0]
    return target, palm_down_rotation(closing, reference, CLOSING_LOCAL)


def axis_turn(current, target, fallback):
    cross = np.cross(current, target)
    sine = np.linalg.norm(cross)
    cosine = np.clip(current @ target, -1.0, 1.0)
    if sine > 1e-6:
        normal = cross / sine
    elif cosine > 0:
        return np.eye(3)
    else:
        normal = fallback - current * (fallback @ current)
        if np.linalg.norm(normal) < 1e-6:
            normal = np.cross(current, np.eye(3)[np.argmin(np.abs(current))])
        normal /= np.linalg.norm(normal)
    x, y, z = normal
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def square_rgb(image, size):
    from PIL import Image, ImageOps

    return ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR)


def waypoint_setpoint(origin, waypoint, speed):
    delta = waypoint - origin
    distance = float(np.linalg.norm(delta))
    stride = speed * 0.05
    return (waypoint, True) if distance <= stride else (origin + delta * (stride / distance), False)


def waypoint_action(ik, joints, origin, waypoint, rotation, speed, limit):
    setpoint, arrived = waypoint_setpoint(origin, waypoint, speed)
    action = np.clip(ik(joints, setpoint, rotation) - joints, -limit, limit)
    return action, setpoint, arrived


def grasp_lost(anchor, grip_at_pickup, relative, grip, touching):
    return not touching and (np.linalg.norm(relative - anchor) > 0.025 or grip > grip_at_pickup + 0.2)
