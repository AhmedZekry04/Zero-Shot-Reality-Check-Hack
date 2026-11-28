"""Command-side UR12e envelope for the a4979fc cell using robot kinematics only."""

import math

import numpy as np

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
JOINT_LOW = np.array([HOME_Q[0] - math.pi / 2, -2 * math.pi, math.radians(-160), *([-2 * math.pi] * 3)])
JOINT_HIGH = np.array([HOME_Q[0] + math.pi / 2, 2 * math.pi, math.radians(-30), *([2 * math.pi] * 3)])
MARGIN = 0.025
BOX_MARGIN = 0.012
FLANGE_STEP = 0.014                 # 0.28 m/s commanded, below the 0.6 m/s physical stop
FLANGE_TRACKING_ERROR = 0.055       # allow for servo lag with a 0.1 s lookahead
FEEDBACK_FLANGE_STEP = 0.009
FEEDBACK_FLANGE_GAP = 0.018
FEEDBACK_JOINT_GAP = np.array([0.045, 0.045, 0.045, 0.08, 0.08, 0.08])
DRIVE_FEEDFORWARD = np.array([237 / 2000, 232 / 2000, 105 / 2000, 13 / 500, 11 / 500, 10 / 500]) / 0.05
EXPORT_DELTA_LIMIT = np.nextafter(np.float32(0.05), np.float32(0))
OFFSET = ((0, 0, 0.1807), (0, 0, 0), (-0.6127, 0, 0),
          (-0.57155, 0, 0.17415), (0, -0.11985, 0), (0, 0.11655, 0))
ROT_X = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
ROTATIONS = (np.eye(3), ROT_X, np.eye(3), np.eye(3), ROT_X, ROT_X.T)


def _arm_chain(q):
    rotation = np.diag([-1., -1., 1.])
    position = np.zeros(3)
    points, axes = [], []
    for offset, mount, angle in zip(OFFSET, ROTATIONS, q, strict=True):
        position = position + rotation @ offset
        rotation = rotation @ mount
        points.append(position)
        axes.append(rotation[:, 2])
        c, s = math.cos(angle), math.sin(angle)
        rotation = rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return points, axes, rotation


def joint_origins(q):
    """Joint origins (including tool0, coincident with wrist 3) in base_link."""
    points, _, _ = _arm_chain(q)
    return np.stack([*points, points[-1]])


def palm_kinematics(q):
    points, axes, flange = _arm_chain(q)
    position = points[-1] + flange @ [0., 0., .1314]
    angle = 3 * math.pi / 8
    c, s = math.cos(angle), math.sin(angle)
    rotation = flange @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return position, rotation, np.vstack((np.cross(axes, position - points).T, np.asarray(axes).T))


def box_margin(points):
    low = points.min(axis=0) - (-0.50, -0.60, -0.20)
    high = (0.95, 0.45) - points.max(axis=0)[:2]
    return min(low.min(), high.min())


def safe_delta(target, delta, measured, *, feedback=False):
    """Limit a requested command using the predicted robot, not simulator state."""
    start = np.asarray(target)
    start_points = joint_origins(start)
    measured_flange = joint_origins(measured)[-1]
    flange_gap = np.linalg.norm(start_points[-1] - measured_flange)
    joint_gap = np.abs(start - measured)
    if feedback and (flange_gap > FEEDBACK_FLANGE_GAP or np.any(joint_gap > FEEDBACK_JOINT_GAP)):
        delta = measured - start
    end = np.clip(start + np.clip(delta, -0.05, 0.05), JOINT_LOW + MARGIN, JOINT_HIGH - MARGIN)
    vector = np.clip(end - start, -0.05, 0.05)
    allowed_margin = min(BOX_MARGIN, box_margin(start_points))
    allowed_lag = max(FEEDBACK_FLANGE_GAP if feedback else FLANGE_TRACKING_ERROR, flange_gap)
    allowed_step = FEEDBACK_FLANGE_STEP if feedback else FLANGE_STEP
    for factor in (1., .5, .25, .125):
        proposed = vector * factor
        middle = joint_origins(start + .5 * proposed)
        finish = joint_origins(start + proposed)
        if (min(box_margin(middle), box_margin(finish)) + 1e-8 < allowed_margin
                or np.linalg.norm(finish[-1] - start_points[-1]) > allowed_step
                or np.linalg.norm(finish[-1] - measured_flange) > allowed_lag + 1e-8):
            continue
        if feedback:
            drive = start + (1 + DRIVE_FEEDFORWARD) * proposed
            allowed_joint_gap = np.maximum(FEEDBACK_JOINT_GAP, joint_gap)
            if (np.any(np.abs(drive - measured) > allowed_joint_gap + 1e-8)
                    or np.linalg.norm(joint_origins(drive)[-1] - measured_flange) > allowed_lag + 1e-8):
                continue
        return proposed
    return np.zeros(6)


def feedback_demo_delta(target, intent, measured):
    delta = safe_delta(target, intent, measured, feedback=True)
    return np.clip(delta.astype(np.float32), -EXPORT_DELTA_LIMIT, EXPORT_DELTA_LIMIT).astype(np.float64)
