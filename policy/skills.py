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
ROBOT_HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
PALM_POSITION = np.array([0.0, 0.0, 0.0244 + 0.007 + 0.100])
TOOL_MOUNT_YAW = 7 * math.pi / 8
JOINT_LIMITS = np.array([2 * math.pi, 2 * math.pi, math.radians(160), *([2 * math.pi] * 3)])
JOINT_RANGE_MARGIN = math.radians(0.25)
J1_RANGE = (ROBOT_HOME_Q[0] - math.pi / 2 + JOINT_RANGE_MARGIN,
            ROBOT_HOME_Q[0] + math.pi / 2 - JOINT_RANGE_MARGIN)
J3_RANGE = (math.radians(-160) + JOINT_RANGE_MARGIN, math.radians(-30) - JOINT_RANGE_MARGIN)
SAFETY_PLANES = {
    "bottom": (2, -0.20, 1),
    "left": (1, 0.45, -1),
    "right": (1, -0.60, 1),
    "back": (0, -0.50, 1),
    "front": (0, 0.95, -1),
}
SAFETY_MARGIN = 0.03
SAFETY_JOINTS = np.array([0, 2])
SAFETY_JOINT_LO = np.deg2rad([-258.0, -160.0])
SAFETY_JOINT_HI = np.deg2rad([-78.0, -30.0])
SAFETY_BOX_LO = np.array([-0.50, -0.60, -0.20])
SAFETY_BOX_HI = np.array([0.95, 0.45, np.inf])
SERVO_DT = 0.05
TRACKING_TIME = 0.10
TRACKING_ANGLE = np.array([0.075, 0.085, 0.085, 0.050, 0.050, 0.055])
JOINT_TRACKING_MARGIN = math.radians(4.0)
TABLE_Z = -0.187
OPEN_PAD_TIP = 0.114630188
CLOSING_LOCAL = np.array([0.0, 1.0, 0.0])


def yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def arm_chain(joints):
    position = np.zeros(3)
    rotation = yaw(math.pi)
    origins, axes = [], []
    for offset, mount, joint in zip(JOINT_OFFSETS, JOINT_ROTATIONS, joints, strict=True):
        position = position + rotation @ offset
        rotation = rotation @ mount
        origins.append(position)
        axes.append(rotation[:, 2])
        rotation = rotation @ yaw(float(joint))
    return np.asarray(origins), np.asarray(axes), rotation


def palm_kinematics(joints):
    """Position, orientation, and geometric Jacobian of gripperframe in base_link."""
    origins, axes, rotation = arm_chain(joints)
    position = origins[-1] + rotation @ PALM_POSITION
    jacobian = np.vstack((np.cross(axes, position - origins).T, np.asarray(axes).T))
    return position, rotation @ yaw(-math.pi / 2 + TOOL_MOUNT_YAW), jacobian


def arm_box_points(joints):
    position = np.zeros(3)
    rotation = yaw(math.pi)
    points = []
    for offset, mount, joint in zip(JOINT_OFFSETS, JOINT_ROTATIONS, joints, strict=True):
        position = position + rotation @ offset
        rotation = rotation @ mount
        points.append(position.copy())
        rotation = rotation @ yaw(float(joint))
    points.append(position.copy())
    return np.asarray(points)


def arm_box_margin(joints):
    points = arm_box_points(joints)
    return min(float((sign * (points[:, axis] - bound)).min())
               for axis, bound, sign in SAFETY_PLANES.values())


def arm_box_path_margin(start, end):
    start, end = np.asarray(start), np.asarray(end)
    count = max(1, math.ceil(np.max(np.abs(end - start)) / 0.02))
    margin = math.inf
    for fraction in np.linspace(0.0, 1.0, count + 1):
        joints = start + fraction * (end - start)
        if not (J1_RANGE[0] <= joints[0] <= J1_RANGE[1] and J3_RANGE[0] <= joints[2] <= J3_RANGE[1]):
            return -math.inf
        margin = min(margin, arm_box_margin(joints))
    return margin


def flange_jacobian(joints):
    origins, axes, _ = arm_chain(joints)
    return np.cross(axes, origins[-1] - origins).T


def box_safe(joints, position_margin=0.0, joint_margin=0.0):
    j = joints[SAFETY_JOINTS]
    if np.any(j < SAFETY_JOINT_LO + joint_margin) or np.any(j > SAFETY_JOINT_HI - joint_margin):
        return False
    origins, _, _ = arm_chain(joints)
    return bool(np.all(origins >= SAFETY_BOX_LO + position_margin)
                and np.all(origins <= SAFETY_BOX_HI - position_margin))


class MotionLimiter:
    def __init__(self):
        self.previous = np.zeros(6)
        self.targets = []
        self.target_step = 0

    def step(self, joints, delta, *, commit=True):
        dt = 0.05
        jacobian = flange_jacobian(joints)

        def limit(values):
            values = np.clip(values, -0.05, 0.05)
            values = np.clip(joints + values, -JOINT_LIMITS, JOINT_LIMITS) - joints
            return values * min(1.0, 0.22 * dt / max(np.linalg.norm(jacobian @ values), 1e-12))

        previous = self.previous
        change = limit(delta) - previous
        scale = min(1.0, 0.020 / max(np.max(np.abs(change)), 1e-12),
                    2.0 * dt**2 / max(np.linalg.norm(jacobian @ change), 1e-12))
        limited = limit(previous + scale * change)
        if commit:
            self.previous = limited
        return limited.copy()

    @staticmethod
    def _guard_action(joints, velocity, target, delta, speed_cap):
        jacobian = flange_jacobian(joints)

        def cap(vector, horizon):
            speed = np.linalg.norm(jacobian @ vector) / horizon
            return vector * min(1., speed_cap / max(speed, 1e-12))

        delta = cap(np.clip(delta, -0.05, 0.05), SERVO_DT)
        error = np.clip(target + delta - joints, -TRACKING_ANGLE, TRACKING_ANGLE)
        error = cap(error, TRACKING_TIME)
        if np.linalg.norm(jacobian @ velocity) > speed_cap:
            error *= 0.5
        desired = joints + error

        def inside(candidate):
            return all(box_safe(joints + fraction * (candidate - joints),
                                position_margin=0.008, joint_margin=JOINT_TRACKING_MARGIN)
                       for fraction in (0.5, 1.0))

        if not inside(desired):
            lo, hi = 0., 1.
            for _ in range(9):
                mid = (lo + hi) * 0.5
                if inside(joints + mid * error):
                    lo = mid
                else:
                    hi = mid
            desired = joints + lo * error
        delta = cap(np.clip(desired - target, -0.05, 0.05), SERVO_DT)
        target = target + delta
        velocity = 0.45 * velocity + 0.55 * (target - joints) / TRACKING_TIME
        joints = joints + SERVO_DT * velocity
        return delta, joints, velocity, target

    def guard_chunk(self, joints, velocity, step, actions, speed_cap):
        if not self.targets or step < self.target_step:
            target = joints
        else:
            target = self.targets[min(step - self.target_step, len(self.targets) - 1)]
        self.target_step = step
        self.targets = [target]
        guarded = []
        for action in actions:
            delta, joints, velocity, target = self._guard_action(joints, velocity, target, action, speed_cap)
            guarded.append(delta)
            self.targets.append(target)
        return guarded

    def guard_step(self, joints, velocity, target, delta, speed_cap=0.50):
        return self._guard_action(joints, velocity, target, delta, speed_cap)[0]


def branch_ik(joints, target, rotation, kinematics, jacobian, *, iters=8):
    q = joints.copy()
    for _ in range(iters):
        p, r = kinematics(q)
        error = np.r_[target - p, 0.3 * np.cross(r.T, rotation.T).sum(axis=0)]
        jac = jacobian()
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        q += step * min(1.0, 0.14 / max(np.max(np.abs(step)), 1e-12))
        q = np.clip(q, -JOINT_LIMITS, JOINT_LIMITS)
        q[2] = min(q[2], -0.02)
    return q


def safe_branch_ik(joints, target, rotation, kinematics, jacobian, *, path_start=None, iters=8,
                   margin=SAFETY_MARGIN, step_limit=0.045):
    if path_start is None:
        return branch_ik(joints, target, rotation, kinematics, jacobian, iters=iters)
    path_start = np.asarray(path_start)
    required_margin = min(margin, arm_box_margin(path_start))

    def step_margin(candidate):
        delta = candidate - joints
        return arm_box_path_margin(path_start, joints + limit_joint_step(delta, step_limit))

    primary = branch_ik(joints, target, rotation, kinematics, jacobian, iters=iters)
    primary_margin = arm_box_path_margin(path_start, primary)
    if primary_margin >= required_margin - 1e-9 and step_margin(primary) >= required_margin - 1e-9:
        return primary
    candidates = [(primary, primary_margin)]
    for k in (1, -1, 2, -2, 3):
        candidate = branch_ik(joints, target, yaw(k * math.pi / 3) @ rotation, kinematics, jacobian, iters=iters)
        candidates.append((candidate, arm_box_path_margin(path_start, candidate)))
    safe = [(candidate, path_margin) for candidate, path_margin in candidates
            if path_margin >= required_margin - 1e-9 and step_margin(candidate) >= required_margin - 1e-9]
    if safe:
        return min(safe, key=lambda item: np.linalg.norm(item[0] - joints))[0]
    if arm_box_margin(path_start) < margin:
        safe_steps = []
        for candidate, _ in candidates:
            path_margin = step_margin(candidate)
            if path_margin >= required_margin - 1e-9:
                safe_steps.append((candidate, path_margin))
        if safe_steps:
            return min(safe_steps, key=lambda item: np.linalg.norm(item[0] - joints))[0]
    return np.asarray(joints).copy()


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


def limit_joint_step(delta, limit):
    return delta / max(1.0, float(np.max(np.abs(delta) / limit)))


def waypoint_action(ik, joints, origin, waypoint, rotation, speed, limit):
    setpoint, arrived = waypoint_setpoint(origin, waypoint, speed)
    action = limit_joint_step(ik(joints, setpoint, rotation) - joints, limit)
    return action, setpoint, arrived


def grasp_lost(anchor, grip_at_pickup, relative, grip, touching):
    return not touching and (np.linalg.norm(relative - anchor) > 0.025 or grip > grip_at_pickup + 0.2)
