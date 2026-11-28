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
