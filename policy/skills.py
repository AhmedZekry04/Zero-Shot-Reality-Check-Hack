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


def branch_ik(joints, target, rotation, kinematics, jacobian, *, iters=8, orient_error=None, constrain=None):
    q = joints.copy()
    for _ in range(iters):
        p, r = kinematics(q)
        angular = 0.3 * np.cross(r.T, rotation.T).sum(axis=0) if orient_error is None else orient_error(rotation, r)
        error = np.r_[target - p, angular]
        jac = jacobian()
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        if constrain is None:
            q += step * min(1.0, 0.14 / max(np.max(np.abs(step)), 1e-12))
            q = np.clip(q, -JOINT_LIMITS, JOINT_LIMITS)
            q[2] = min(q[2], -0.02)
        else:
            candidate = constrain(q, np.clip(step, -0.2, 0.2))
            if candidate is None:
                break
            q = candidate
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


MAXD = np.full(6, 0.05)
EXPERT_TABLE_Z = 0.0
EXPERT_IMAGE_SIZE = (96, 54)
EXPERT_CAMERAS = ("wrist", "left", "right")


class EpisodeDone(Exception):
    pass


def wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def rotation_error(desired, actual):
    import mujoco

    quat = np.zeros(4)
    err = np.zeros(3)
    mujoco.mju_mat2Quat(quat, (desired @ actual.T).ravel())
    mujoco.mju_quat2Vel(err, quat if quat[0] >= 0 else -quat, 1.0)
    return err


def rotate(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


class Expert:
    """Privileged fastener expert shared by all in-process collectors."""

    motion = None
    box_preview = False
    noise_all_moves = False
    record_command = None
    recorder = None
    holding = False
    fast_transit = False

    def __init__(self, task: str, noise: float, record=False, debug=False, *,
                 catalog=None, max_steps: int = 900, headless: bool = False,
                 render_width: int | None = None, square_frames: int = 0, safe_motion: bool = False,
                 env=None, profile="public", noise_all_moves=False, goal_attempts=2, safe_path_ik=True,
                 a4979fc_guard: bool = False, recorder=None):
        if env is None:
            from rc_engine.tasks import builtin_catalog

            env = (builtin_catalog() if catalog is None else catalog).make(task)
            env.render = not headless and render_width is None
        self.env = env
        self.env.configure_episode("three_view", 1200, None)
        self.render_width, self.square_frames = render_width, square_frames
        self.max_steps, self.safe_motion = max_steps, safe_motion
        self.noise, self.record, self.debug = noise, record, debug
        self.profile, self.noise_all_moves, self.goal_attempts = profile, noise_all_moves, goal_attempts
        self.safe_path_ik = safe_path_ik or a4979fc_guard
        self.recorder = recorder

    def bind_model(self):
        import mujoco

        self.m, self.tip = self.env.model, self.env.tip
        self.ikd = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.grasp_pads = tuple(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"gripper/{side}_pad1")
                                for side in ("left", "right"))
        self.box_preview = getattr(self.env, "_box", None) is not None
        if self.box_preview:
            from rc_engine.arm_limits import JOINT_RANGES

            self.servo_data = mujoco.MjData(self.m)
            self.safe_lo, self.safe_hi = self.env.ctrl_range[:6].T.copy()
            for joint, (lo, hi) in JOINT_RANGES.values():
                self.safe_lo[joint] = max(self.safe_lo[joint], lo + 0.01)
                self.safe_hi[joint] = min(self.safe_hi[joint], hi - 0.01)

    def ik(self, q, p_des, r_des, iters=8):
        import mujoco

        def jacobian():
            mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
            return np.vstack([self.jacp[:, :6], self.jacr[:, :6]])

        if not self.box_preview:
            return branch_ik(q, p_des, r_des, self.fk, jacobian, iters=iters)
        if self.safe_path_ik:
            return safe_branch_ik(q, p_des, r_des, self.fk, jacobian, path_start=self.raw.joint_pos,
                                  iters=iters, step_limit=0.9 * MAXD)

        from rc_engine.arm_limits import box_margin

        def margin():
            return box_margin(self.env._box.points(self.ikd))

        def constrain(current, delta):
            minimum = min(0.015, margin())
            for scale in (1.0, 0.5, 0.25, 0.125):
                candidate = np.clip(current + scale * delta, self.safe_lo, self.safe_hi)
                self.fk(candidate)
                if margin() >= minimum:
                    return candidate
            return None

        return branch_ik(q, p_des, r_des, self.fk, jacobian, iters=iters,
                         orient_error=lambda desired, actual: 0.6 * rotation_error(desired, actual),
                         constrain=constrain)

    def fk(self, q):
        import mujoco

        self.ikd.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.ikd)
        mujoco.mj_comPos(self.m, self.ikd)
        return self.ikd.site_xpos[self.tip].copy(), self.ikd.site_xmat[self.tip].reshape(3, 3).copy()

    def palm(self):
        d = self.env.data
        return d.site_xpos[self.tip].copy(), d.site_xmat[self.tip].reshape(3, 3).copy()

    def pad_tip_offset(self) -> float:
        import mujoco

        m, d = self.m, self.env.data
        r_site, p_site = self.palm()[1], self.palm()[0]
        best = 0.0
        for g in range(m.ngeom):
            if "follower" in m.body(m.geom_bodyid[g]).name and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                r_g = r_site.T @ d.geom_xmat[g].reshape(3, 3)
                rel_z = (r_site.T @ (d.geom_xpos[g] - p_site))[2]
                best = max(best, rel_z + float(np.abs(r_g[2, :]) @ m.geom_size[g]))
        return best

    def closing_axis_local(self) -> np.ndarray:
        m, d = self.m, self.env.data
        pads = [i for i in range(m.nbody) if "pad" in m.body(i).name.lower()][:2]
        v = self.palm()[1].T @ (d.xpos[pads[0]] - d.xpos[pads[1]])
        v[2] = 0.0
        return v / np.linalg.norm(v)

    def r_closing(self, closing_world, r_ref):
        """Palm orientation pointing down with the fingers closing along `closing_world` (sign closest to r_ref)."""
        return palm_down_rotation(closing_world, r_ref, self.c_loc)

    def closing_world(self, r=None):
        return (self.palm()[1] if r is None else r) @ self.c_loc

    def pinch_contacts(self, name):
        env = self.env
        pads = set()
        for contact in env.data.contact[:env.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first in self.grasp_pads and env._geom_part.get(second) == name:
                pads.add(first)
            elif second in self.grasp_pads and env._geom_part.get(first) == name:
                pads.add(second)
        return len(pads) == 2

    def close_monitor(self, name):
        previous, settled = None, 0

        def complete():
            nonlocal previous, settled
            joint = self.env.data.qpos[self.env.grip_qadr]
            stable = previous is not None and abs(joint - previous) <= 0.001 and self.pinch_contacts(name)
            settled = settled + 1 if stable else 0
            previous = joint
            return settled >= 3

        return complete

    def nut_top_z(self, name, pos, rot, part):
        """Highest collision-mesh vertex of a nut in the current pose."""
        import mujoco

        m = self.m
        body = self.env.part_body[name]
        top = pos[2] + 0.5 * part.thickness
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            verts = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            r_gb = np.zeros(9)
            mujoco.mju_quat2Mat(r_gb, m.geom_quat[g])
            verts = verts @ r_gb.reshape(3, 3).T + m.geom_pos[g]
            top = max(top, pos[2] + float(np.max(verts @ rot[2])))
        return top

    def servo_inputs(self, dq, grip):
        from rc_engine.tasks.tabletop import CONTROL_DT

        env = self.env
        dq = np.clip(dq, -MAXD, MAXD)
        lo, hi = env.ctrl_range[:6].T
        target = np.clip(env.target + dq, lo, hi)
        scale, _, _ = env._speed.scale_step(env.target, target - env.target)
        target = env.target + scale * (target - env.target)
        return target, dq * (scale / CONTROL_DT), env.grip_closed_ctrl + grip * (
            env.grip_open_ctrl - env.grip_closed_ctrl)

    def clean_next_joints(self, dq, grip):
        import mujoco

        env, scratch = self.env, self.servo_data
        mujoco.mj_copyData(scratch, self.m, env.data)
        target, velocity, control = self.servo_inputs(dq, grip)
        env._drive(scratch, target, env.q_cmd, velocity, control)
        return scratch.qpos[:6].copy()

    def preview_step(self, dq, grip, speed_limit, margin):
        import mujoco
        from rc_engine.arm_limits import box_margin, joint_violation
        from rc_engine.tasks.tabletop import SUBSTEPS, _ARM_KP, _ARM_KV, _LOOKAHEAD_ALPHA

        env, scratch = self.env, self.servo_data
        box = env._box
        mujoco.mj_copyData(scratch, self.m, env.data)
        target, velocity, control = self.servo_inputs(dq, grip)
        q_cmd = env.q_cmd.copy()
        lo, hi = env.ctrl_range[:6].T
        scratch.ctrl[env.grip_act] = control

        def safe():
            return (not joint_violation(scratch.qpos[box.qadr])
                    and box_margin(box.points(scratch)) >= margin and box.speed(scratch) <= speed_limit)

        for _ in range(SUBSTEPS):
            q_cmd += _LOOKAHEAD_ALPHA * (target - q_cmd)
            scratch.ctrl[:6] = np.clip(q_cmd + (_ARM_KV / _ARM_KP) * velocity, lo, hi)
            mujoco.mj_step(self.m, scratch)
            if not safe():
                return None
        mujoco.mj_kinematics(self.m, scratch)
        mujoco.mj_comPos(self.m, scratch)
        mujoco.mj_comVel(self.m, scratch)
        if safe():
            return scratch.qpos[:6].copy()

    def safe_step(self, dq, grip):
        from rc_engine.arm_limits import STOP_SPEED

        env = self.env
        dq = np.clip(env.target + dq, self.safe_lo, self.safe_hi) - env.target
        dq = np.clip(dq, -MAXD, MAXD)
        brake = np.clip(env.data.qpos[:6] - env.target, -MAXD, MAXD)
        reverse = np.clip(brake - 0.02 * env.data.qvel[:6], -MAXD, MAXD)
        candidates = (dq, 0.7 * dq, 0.4 * dq, np.zeros(6), brake, reverse, -0.4 * dq)
        transit_limit = 0.55 if self.fast_transit else 0.85 * STOP_SPEED
        for speed_limit, margin in ((transit_limit, 0.006), (STOP_SPEED, 0.0)):
            for candidate in candidates:
                if (joints := self.preview_step(candidate, grip, speed_limit, margin)) is not None:
                    return candidate, joints
        self.safety_blocked = True
        raise EpisodeDone

    def frames(self, images):
        import io
        from PIL import Image

        out = []
        for cam in EXPERT_CAMERAS:
            buf = io.BytesIO()
            Image.fromarray(images[cam]).save(buf, format="JPEG", quality=90)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            img = (square_rgb(img, self.square_frames) if self.square_frames
                   else img.resize(EXPERT_IMAGE_SIZE, Image.BILINEAR))
            out.append(np.asarray(img))
        return np.concatenate(out, axis=2)

    def step(self, dq, grip, noisy):
        raw = self.raw
        clean_next = None
        if self.box_preview:
            nominal, clean_next = self.safe_step(dq, grip)
        else:
            nominal = dq if self.motion is None else self.motion.step(self.q_tgt, dq, commit=False)

        if self.record and not callable(self.record):
            images = raw.images
            if self.render_width:
                width = self.render_width
                self.env.model.vis.quality.shadowsize = 512
                images = {cam.name: self.env._grab(self.env.data, cam.name,
                          (width, round(width * cam.height / cam.width))) for cam in self.env.spec.cameras}
            self.buf_img.append(self.frames(images))
            self.buf_prop.append(np.r_[raw.joint_pos, raw.gripper].astype(np.float32))
            self.buf_act.append(np.r_[nominal, grip].astype(np.float32))

        exe = nominal if self.box_preview else dq
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
            if self.box_preview:
                exe, _ = self.safe_step(exe, grip)
        if self.motion is not None and not self.box_preview:
            exe = self.motion.step(self.q_tgt, exe)

        if self.recorder is not None:
            self.recorder.capture(self, nominal, grip)
        if callable(self.record):
            if clean_next is None:
                raise RuntimeError("next-measured recording requires the safety-enabled practice engine")
            self.advance(exe, grip, (raw, np.r_[clean_next, grip].astype(np.float32), nominal))
        else:
            self.advance(exe, grip)

    def advance(self, dq, grip, sample=None):
        from rc_engine.schema import JointDelta

        command = JointDelta(tuple(float(v) for v in dq), float(grip))
        engine_target = None
        if self.record_command is not None:
            _, measured, nominal = sample
            self.command_target += np.asarray(command.values)
            engine_target, _, _ = self.servo_inputs(np.asarray(command.values), command.gripper)
            self.record_command(self, nominal, command.gripper, command.values, self.command_target, measured)
        res = self.env.step(command)
        if engine_target is not None and not np.allclose(engine_target, self.env.target, rtol=0, atol=1e-12):
            raise RuntimeError("engine target disagrees with the predicted command after limits")
        if sample is not None:
            obs, action, nominal = sample
            self.record(obs, action, res.done, nominal, dq)
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        self.success = bool(res.success)
        self.protective_stop = res.limits.get("protective_stop")
        if res.done or self.success or self.steps >= self.max_steps:
            raise EpisodeDone

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010, max_steps=180, label="", rot_tol=None, *,
           transit=False, settle_steps=3, fast_transit=False, hold_complete=None):
        """Move the palm site to (xy, z) with orientation r_des; or hold still for `hold` steps."""
        self.phase = label or "carry"
        self.holding = bool(hold)
        self.fast_transit = fast_transit
        joint_limit = MAXD if fast_transit else 0.9 * MAXD
        wp = np.array([xy[0], xy[1], z])
        still, done, n = 0, 0, 0
        last = self.palm()[0]
        while True:
            dq, self.setp, at_setp = waypoint_action(
                self.ik, self.q_tgt, self.setp, wp, r_des, vmax, joint_limit)
            self.step(dq, grip, noisy=hold == 0 and (transit or self.noise_all_moves))
            n += 1
            pos, rot = self.palm()
            still = still + 1 if np.linalg.norm(pos - last) < 0.0004 else 0
            last = pos
            if hold:
                done += 1
                if done >= hold or (hold_complete is not None and hold_complete()):
                    break
            elif (at_setp and (np.linalg.norm(pos - wp) < tol or (rot_tol is None and still >= 8))
                  and (rot_tol is None or np.linalg.norm(rotation_error(r_des, rot)) < rot_tol)):
                done += 1
                if done >= settle_steps:
                    break
            if n >= max_steps:
                break
        if self.debug:
            print(f"    {label:14s} step {self.steps:4d} palm_err {np.linalg.norm(self.palm()[0] - wp):.3f} "
                  f"grip {self.raw.gripper:.2f}", flush=True)

    def pick(self, name, *, for_bore=False, for_pocket=False, near_head=False):
        part = self.env._parts[name].part
        if for_pocket:
            if self.palm()[1][2, 2] > -0.85:
                self.orient_for_pick()
            env = self.env
            pocket_count = sum(env.seats[g.seat].kind == "hex_pocket"
                               for g in env.task.goals if g.seat in env.seats)
            shallow = (pocket_count == 1 and env.task.goals[-1].part == name
                       and abs(env.part_pose(name)[1][2, 2]) >= 0.9)
            for adjustment in (0.005 if shallow else 0.0, 0.009):
                height = self.env.part_pose(name)[0][2]
                self._grasp_part(name, adjustment)
                if self.env.part_pose(name)[0][2] > height + 0.06:
                    if abs(self.env.part_pose(name)[1][2, 2]) < 0.85:
                        self.stage_edge_nut(name)
                        height = self.env.part_pose(name)[0][2]
                        self._grasp_part(name)
                    return self.env.part_pose(name)[0][2] > height + 0.06
                p, r = self.palm()
                self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
            return False
        if part.shape != "bolt":
            adjustment = 0.0 if part.shape == "washer" else 0.009
            for attempt, offset in enumerate((0.0, adjustment)):
                height = self.env.part_pose(name)[0][2]
                if not self._grasp_part(name, offset):
                    return False
                if self.env.part_pose(name)[0][2] > height + 0.06:
                    return True
                if attempt == 0:
                    p, r = self.palm()
                    self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
            return False
        for adjustment in (0.0, 0.009, -0.004):
            z = self.env.part_pose(name)[0][2]
            if not self._grasp_part(name, adjustment, near_head=near_head):
                return False
            if self.env.part_pose(name)[0][2] > z + 0.06:
                points = self.env.bolt_points(name)
                if for_bore and points["axis"][2] < -0.25:
                    if not self.stage_upright_bolt(name):
                        return False
                    for retry_adjustment in (0.009, 0.0, -0.004):
                        z = self.env.part_pose(name)[0][2]
                        if self._grasp_part(name, retry_adjustment) and self.env.part_pose(name)[0][2] > z + 0.06:
                            return True
                        p, r = self.palm()
                        self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
                    return False
                return True
            p, r = self.palm()
            self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
        return False

    def _grasp_part(self, name, adjustment=0.0, *, near_head=False):
        """Top-down grasp of `name` from its current pose, then lift. Returns False if the pose is unsupported."""
        env = self.env
        part = env._parts[name].part
        pos, rot = env.part_pose(name)
        r_now = self.palm()[1]
        pad = self.pad_tip
        if part.shape == "bolt":
            bp = env.bolt_points(name)
            u = bp["tip"] - bp["head"]
            u /= np.linalg.norm(u)
            if abs(u[2]) < 0.25:                      # lying: grasp the middle of the shank, across it
                fraction = 0.2 if near_head else 0.5
                g = (1 - fraction) * bp["under_head"] + fraction * bp["tip"]
                r_g = self.r_closing(np.cross(UP, u), r_now)
                z = EXPERT_TABLE_Z + pad + 0.004 + adjustment
                kind = "lying"
            elif u[2] > 0:                            # standing on its head / leaning: grasp near the tip
                g = bp["tip"] - u * 0.03
                horiz = u.copy()
                horiz[2] = 0.0
                closing = np.cross(UP, horiz) if np.linalg.norm(horiz) > 0.05 else self.closing_world()
                r_g = self.r_closing(closing, r_now)
                z = g[2] + pad - 0.003
                kind = "upright"
            elif u[2] < 0:
                g = 0.5 * (bp["under_head"] + bp["tip"])
                horiz = u.copy()
                horiz[2] = 0.0
                if np.linalg.norm(horiz) < 0.05:
                    return False
                r_g = self.r_closing(np.cross(UP, horiz), r_now)
                z = g[2] + pad
                kind = "leaning-down"
            else:
                return False
        elif part.shape == "washer":
            if abs(rot[2, 2]) < 0.9:
                return False
            g, kind = pos, "flat"
            r_g = r_now
            support_z = pos[2] - 0.5 * part.thickness
            z = (support_z if support_z > EXPERT_TABLE_Z + 0.02 else EXPERT_TABLE_Z) + pad + 0.001
        else:  # nut
            g, kind = pos, "nut"
            closing = rot @ self.nut_flat_normal_body(name)
            # choose among the three flat pairs the one closest to the current gripper yaw
            cands = [yaw(k * math.pi / 3) @ closing for k in range(3)]
            cw = self.closing_world()
            closing = max(cands, key=lambda c: abs(float(c @ cw)))
            r_g = self.r_closing(closing, r_now)
            top = self.nut_top_z(name, pos, rot, part)
            z = top - 0.010 + pad + adjustment
            if env.task.ordered and abs(rot[2, 2]) < 0.2:
                r_g = self.r_closing(rot[:, 2], r_now)
                z = pos[2] + 0.5 * part.across_flats + pad - 0.012 + adjustment
        flat_fixture_nut = (kind == "nut" and env.task.task_id == "bolt_and_nut_to_fixture"
                            and abs(rot[2, 2]) >= 0.9)
        self.go(g[:2], z + (0.09 if flat_fixture_nut else 0.10), r_g, 1.0, label=f"hover {kind}", transit=True)
        self.go(g[:2], z, r_g, 1.0, vmax=0.15, label="descend")
        close_complete = self.close_monitor(name) if self.env.task.task_id == "bolt_to_tray" else None
        self.go(g[:2], z, r_g, 0.0, hold=15, label="close", hold_complete=close_complete)
        self.go(g[:2], max(z, EXPERT_TABLE_Z) + 0.18, r_g, 0.0, label="lift", transit=True)
        return True

    def orient_for_pick(self):
        palm, orient = self.palm()
        high = max(palm[2], 0.34)
        xy = np.clip(palm[:2], [0.49, -0.37], [0.66, -0.15])
        self.go(palm[:2], high, orient, 1.0, max_steps=42, label="clear for pick")
        self.go(xy, high, orient, 1.0, max_steps=42, label="center for pick")
        delta = rotation_error(self.home_r, orient)
        angle = np.linalg.norm(delta)
        if angle > 0.01:
            for fraction in np.linspace(0, 1, math.ceil(angle / 0.30) + 1)[1:]:
                desired = rotate(delta / angle, fraction * angle) @ orient
                self.go(xy, high, desired, 1.0, rot_tol=0.08, max_steps=18, label="orient for pick",
                        settle_steps=3 if fraction == 1.0 else 2)

    def stage_edge_nut(self, name):
        env = self.env
        pos, rot = env.part_pose(name)
        palm, orient = self.palm()
        normal = rot[:, 2]
        vertical = UP if normal[2] >= 0 else DOWN
        axis = np.cross(normal, vertical)
        sine = np.linalg.norm(axis)
        angle = math.atan2(sine, normal @ vertical)
        for fraction in np.linspace(0, 1, math.ceil(angle / 0.30) + 1)[1:]:
            desired = rotate(axis / sine, fraction * angle) @ orient
            self.go(palm[:2], palm[2], desired, 0.0, rot_tol=0.08, max_steps=18, label="flatten nut")
        palm, orient = self.palm()
        pos = env.part_pose(name)[0]
        target = palm - (pos[2] - 0.05) * UP
        self.go(target[:2], target[2], orient, 0.0, vmax=0.20, max_steps=45, label="lower for regrasp")
        palm, orient = self.palm()
        self.go(palm[:2], palm[2], orient, 1.0, hold=15, label="release for regrasp")
        self.orient_for_pick()

    def stage_upright_bolt(self, name):
        from rc_engine.tasks.variation import gap, shape_of

        env = self.env
        part = env._parts[name].part
        pivot, orient = self.palm()
        closing = orient @ self.c_loc
        axis = np.cross(UP, closing)
        axis /= np.linalg.norm(axis)
        origin = np.array(env.task.part(name).spawn.xy)
        offsets = [(0, 0), (0, 0.10), (-0.10, 0), (0.10, 0), (0, -0.10), (-0.10, -0.10)]
        occupied = []
        for other in [*(tp.name for tp in env.task.parts), *env.active_clutter]:
            if other != name:
                pos, rot = env.part_pose(other)
                occupied.append(shape_of(env._parts[other].part, pos[:2], math.atan2(rot[1, 0], rot[0, 0])))
        for dx, dy in offsets:
            xy = origin + (dx, dy)
            shape = shape_of(part, xy, math.atan2(axis[1], axis[0]))
            if env._free(shape, env.episode.fixture) and all(gap(shape, other) > 0.025 for other in occupied):
                break
        else:
            return False
        self.go(xy, 0.33, orient, 0.0, label="carry to regrasp", transit=True)
        direction = axis if float(axis @ self.palm()[0]) > 0 else -axis
        orient = self.turn_bolt(name, direction, max_steps=22)
        palm, _ = self.palm()
        pos, _ = env.part_pose(name)
        target = np.r_[xy, part.lying_radius + 0.018] + palm - pos
        self.go(target[:2], target[2], orient, 0.0, vmax=0.20, max_steps=55, label="lower for regrasp")
        palm, orient = self.palm()
        self.go(palm[:2], palm[2], orient, 1.0, hold=15, label="release for regrasp")
        self.go(palm[:2], 0.34, orient, 1.0, label="retreat for regrasp")
        return env._lying(name)

    def nut_flat_normal_body(self, name) -> np.ndarray:
        """A flat's outward normal in the nut's body frame, from its collision hull's corner vertices."""
        import mujoco

        m = self.m
        b = self.env.part_body[name]
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                verts = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                r_gb = np.zeros(9)
                mujoco.mju_quat2Mat(r_gb, m.geom_quat[g])
                v = verts @ r_gb.reshape(3, 3).T + m.geom_pos[g]
                rad = np.hypot(v[:, 0], v[:, 1])
                corner = v[int(np.argmax(rad))]
                ang = math.atan2(corner[1], corner[0]) + math.pi / 6
                return np.array([math.cos(ang), math.sin(ang), 0.0])
        return np.array([1.0, 0.0, 0.0])

    def place_tray(self, name, goal):
        import mujoco

        env = self.env
        seat_pos, seat_quat = env.seated_pose(goal, *env._tray_slots()[name])
        r_seat = np.zeros(9)
        mujoco.mju_quat2Mat(r_seat, seat_quat)
        r_seat = r_seat.reshape(3, 3)
        part = env._parts[name].part
        palm_now, r_now = self.palm()
        pos_now = env.part_pose(name)[0]
        if part.shape == "bolt" and abs((env.bolt_points(name)["axis"])[2]) < 0.5:
            r_c = self.r_closing(np.cross(UP, r_seat[:, 0]), r_now)   # lying bolt: align with the tray's long side
        else:
            r_c = r_now
        high = EXPERT_TABLE_Z + 0.28
        offset = palm_now[2] - pos_now[2]
        self.go(seat_pos[:2], high, r_c, 0.0, vmax=0.55, label="carry", transit=True,
                settle_steps=1, fast_transit=True)
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.03, r_c, 0.0, vmax=0.20, label="lower")
        final = self.active_goal == len(env.task.goals) - 1
        self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=18 if final else 12, label="release")
        if not final:
            self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def place_hex(self, name, goal):
        import mujoco

        env = self.env
        seat_pos, seat_quat = env.seated_pose(goal)
        r_seat = np.zeros(9)
        mujoco.mju_quat2Mat(r_seat, seat_quat)
        r_seat = r_seat.reshape(3, 3)
        n_body = self.nut_flat_normal_body(name)

        def target():
            pos, rot = env.part_pose(name)
            palm, orient = self.palm()
            if abs(rot[2, 2]) >= 0.9:
                n_now, n_seat = rot @ n_body, r_seat @ n_body
                angle = wrap(math.atan2(n_seat[1], n_seat[0]) - math.atan2(n_now[1], n_now[0]), math.pi / 3)
                desired = yaw(angle) @ orient
            else:
                relative = rot.T @ orient
                desired = min((r_seat @ yaw(k * math.pi / 3) @ flip @ relative
                               for k in range(6) for flip in (np.eye(3), np.diag([1, -1, -1]))),
                              key=lambda candidate: np.linalg.norm(rotation_error(candidate, orient)))
            return seat_pos - desired @ (orient.T @ (pos - palm)), desired

        high = EXPERT_TABLE_Z + 0.32
        if abs(env.part_pose(name)[1][2, 2]) < 0.9:
            palm_now, r_now = self.palm()
            self.go(palm_now[:2], high, r_now, 0.0, label="lift")
        target_palm, r_c = target()
        fast = not env.task.ordered
        fast_carry = fast or (env.task.task_id == "mock_m36_then_m24" and self.active_goal == 0)
        self.go(target_palm[:2], high, r_c, 0.0, vmax=0.55 if fast_carry else 0.30, label="carry",
                transit=True, settle_steps=1 if fast else 3, fast_transit=fast_carry)
        target_palm, r_c = target()
        self.go(target_palm[:2], target_palm[2] + 0.04, r_c, 0.0, vmax=0.2, max_steps=55, label="above pocket")
        for clearance in (0.020, 0.006, 0.0):
            target_palm, r_c = target()
            z = target_palm[2] + clearance
            self.go(target_palm[:2], z, r_c, 0.0, vmax=0.12, tol=0.003, max_steps=28, label="lower")
            if clearance:
                self.go(target_palm[:2], z, r_c, 0.0, hold=7, label="settle alignment")
        palm, orient = self.palm()
        if env._parts[name].part.thickness >= 0.024:
            self.go(palm[:2], palm[2], orient, min(1.0, self.raw.gripper + 0.04), hold=4, label="release")
        self.go(palm[:2], palm[2], orient, 1.0, hold=12, label="release")
        self.go(palm[:2], high, orient, 1.0, label="retreat")

    def turn_bolt(self, name, direction, max_steps=40):
        """Rotate a held bolt about the finger closing axis toward a vertical direction."""
        palm0, r0 = self.palm()
        bp = self.env.bolt_points(name)
        u = bp["tip"] - bp["head"]
        u /= np.linalg.norm(u)
        c = r0 @ self.c_loc                                   # finger closing axis (world)
        gp0 = 0.5 * (bp["under_head"] + bp["tip"])
        g_local = r0.T @ (gp0 - palm0)                        # grasp point in the palm frame
        theta = math.atan2(float(c @ np.cross(u, direction)), float(u @ direction))

        def rot(axis, ang):
            axis = axis / np.linalg.norm(axis)
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)

        # 1. rotate about the grasp point (held fixed in space) in small increments
        turn_steps = max(1, math.ceil(abs(theta) / (math.pi / 16)))
        for i in range(1, turn_steps + 1):
            r_i = rot(c, theta * i / turn_steps) @ r0
            p_i = gp0 - r_i @ g_local
            self.go(p_i[:2], p_i[2], r_i, 0.0, vmax=0.25, tol=0.012, max_steps=max_steps,
                    label=f"tilt {i}/{turn_steps}")
        return rot(c, theta) @ r0

    def insert_hole(self, name, goal):
        """Turn a held bolt tip-down, then insert it into its hole."""
        import mujoco

        env = self.env
        seat = env.seats[goal.seat]
        hole = np.array([seat.xy[0], seat.xy[1]])
        palm, r = self.palm()
        pivot = palm.copy()
        pivot[2] = max(pivot[2], 0.37)
        self.go(pivot[:2], pivot[2], r, 0.0, label="bolt clearance")
        center = np.clip(pivot[:2], [0.49, -0.37], [0.66, -0.15])
        if np.linalg.norm(center - pivot[:2]) > 0.025:
            self.go(center, pivot[2], r, 0.0, label="center for bolt tilt")
        pivot, r = self.palm()
        tip, head = (env.bolt_points(name)[key] for key in ("tip", "head"))
        u = (tip - head) / np.linalg.norm(tip - head)
        axis = np.cross(u, DOWN)
        sine = np.linalg.norm(axis)
        theta = math.atan2(sine, u @ DOWN)
        axis = axis / sine if sine > 1e-5 else r @ self.c_loc
        tip_local = r.T @ (tip - pivot)
        approach = np.r_[hole, seat.top_z + 0.045]
        protected = {g.part for g in env.task.goals if g.part != name and env._goal_ok(g)}
        protected_geoms = [g for g, part in env._geom_part.items() if part in protected]
        robot_geoms = [g for g in np.flatnonzero(env._robot_geom) if self.m.geom_contype[g] or self.m.geom_conaffinity[g]]
        forearm, wrist = self.forearm_wrist_geoms()
        wrist_clearance = 0.006
        check_data = mujoco.MjData(self.m) if protected_geoms else None
        if check_data is not None:
            mujoco.mj_copyData(check_data, self.m, env.data)
        candidates = []
        for roll in np.arange(12) * math.pi / 6:
            desired = yaw(roll) @ rotate(axis, theta) @ r
            delta = rotation_error(desired, r)
            angle = np.linalg.norm(delta)
            waypoints = [rotate(delta / angle, v * angle) @ r
                         for v in np.linspace(0, 1, max(2, math.ceil(angle / 0.25) + 1))[1:]] if angle else [r]
            target = approach - desired @ tip_local
            q = self.q_tgt.copy()
            travel = 0.0
            for point, orient in [*((pivot, orient) for orient in waypoints),
                                  (target, desired), (target - 0.030 * UP, desired), (target - 0.063 * UP, desired)]:
                next_q = self.ik(q, point, orient, iters=35)
                actual, actual_r = self.fk(next_q)
                if np.linalg.norm(actual - point) > 0.005 or np.linalg.norm(rotation_error(orient, actual_r)) > 0.04:
                    break
                if min(forearm, wrist) >= 0 and mujoco.mj_geomDistance(
                        self.m, self.ikd, forearm, wrist, wrist_clearance, None) < wrist_clearance:
                    break
                if check_data is not None and orient is desired:
                    check_data.qpos[:6] = next_q
                    mujoco.mj_kinematics(self.m, check_data)
                    if any(mujoco.mj_geomDistance(self.m, check_data, arm, seated, 0.012, None) < 0.012
                           for arm in robot_geoms for seated in protected_geoms):
                        break
                travel += np.linalg.norm(next_q - q)
                q = next_q
            else:
                candidates.append((travel, waypoints))
        if not candidates:
            return False
        _, route = min(candidates, key=lambda candidate: candidate[0])
        intermediate_settle = 2 if len(env.task.goals) == 1 else 3
        for index, r_v in enumerate(route):
            self.go(pivot[:2], pivot[2], r_v, 0.0, tol=0.007, rot_tol=0.05, max_steps=30, label="tilt",
                    settle_steps=3 if index == len(route) - 1 else intermediate_settle)
        for height, label in ((0.045, "over hole"), (0.008, "align bolt"), (-0.022, "insert")):
            p_now, r_now = self.palm()
            points = env.bolt_points(name)
            tip, head = points["tip"], points["head"]
            u = (tip - head) / np.linalg.norm(tip - head)
            axis = np.cross(u, DOWN)
            sine = np.linalg.norm(axis)
            r_v = rotate(axis / sine, math.atan2(sine, u @ DOWN)) @ r_now if sine > 1e-5 else r_now
            p = np.r_[hole, seat.top_z + height] - r_v @ (r_now.T @ (tip - p_now))
            self.go(p[:2], p[2], r_v, 0.0, vmax=0.1 if height < 0.01 else 0.25,
                    tol=0.002, rot_tol=0.035, max_steps=65, label=label)
        p_now = self.palm()[0]
        tip = env.bolt_points(name)["tip"]
        if tip[2] > seat.top_z or np.linalg.norm(tip[:2] - hole) > 0.01:
            return False
        self.go(p_now[:2], p_now[2], r_v, 1.0, hold=15, label="release")
        back = p_now - 0.06 * (r_v[:, 2])                    # back off along the approach axis, then up
        retreat_steps = 45 if any(g.part != name and not env._goal_ok(g) for g in env.task.goals) else 180
        self.go(back[:2], back[2], r_v, 1.0, vmax=0.15, max_steps=retreat_steps, label="back off")
        self.go(back[:2], back[2] + 0.10, r_v, 1.0, max_steps=retreat_steps, label="retreat")
        return True

    def place_washer(self, name, goal):
        """Lower a flat washer onto a bore or over a standing bolt using live alignment."""
        env = self.env
        seat_pos, _ = env.seated_pose(goal)
        palm, r = self.palm()
        pos, _ = env.part_pose(name)
        target = seat_pos + palm - pos
        clearance = 0.025 if goal.on else 0.04
        if goal.on:
            clearance += max(0.0, env.bolt_points(goal.on)["tip"][2] - seat_pos[2])
        high = target[2] + clearance
        self.go(target[:2], high, r, 0.0, label="above washer seat", transit=True)
        release_clearance = 0.0 if goal.on else 0.001
        self.go(target[:2], target[2] + release_clearance, r, 0.0, vmax=0.04, tol=0.002, label="lower washer")
        self.go(target[:2], self.palm()[0][2], r, 1.0, hold=15, label="release")
        self.go(target[:2], high, r, 1.0, label="retreat")

    def align_bolt(self, name, direction):
        bolt = self.env.bolt_points(name)
        if direction[2] > 0 and abs(bolt["axis"][2]) < 0.35:
            palm, r = self.palm()
            high = max(0.40, palm[2])
            self.go(palm[:2], high, r, 0.0, label="clear for tilt")
            self.go(np.array([0.55, -0.16]), high, r, 0.0, label="center for tilt", transit=True)
            bolt = self.env.bolt_points(name)
        anchor = 0.5 * (bolt["under_head"] + bolt["tip"])
        self.rotate_grasp(anchor, -bolt["axis"], direction, "tilt bolt")

    def rotate_grasp(self, anchor, u, direction, label):
        palm, r = self.palm()
        axis = np.cross(u, direction)
        length = np.linalg.norm(axis)
        if length < 1e-5 and u @ direction > 0:
            return
        axis = axis / length if length >= 1e-5 else r @ self.c_loc
        angle = math.atan2(length, u @ direction)
        count = max(1, math.ceil(angle / 0.20))
        for i in range(1, count + 1):
            delta = rotate(axis, angle * i / count)
            p = anchor + delta @ (palm - anchor)
            self.go(p[:2], p[2], delta @ r, 0.0, tol=0.005, max_steps=32, label=label)

    def forearm_wrist_geoms(self):
        import mujoco

        return tuple(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, geom)
                     for geom in ("forearm_collision", "wrist_3_collision"))

    def move_part(self, name, pos, *, speed=0.1, hold=0, transit=False, label="position part"):
        palm, r = self.palm()
        p = palm + pos - self.env.part_pose(name)[0]
        self.go(p[:2], p[2], r, 0.0, vmax=speed, tol=0.0015, hold=hold, label=label, transit=transit)

    def center_threaded_bolt(self, name, target):
        if name not in self.env._contact_parts():
            return
        points = self.env.bolt_points(name)
        tip, bearing = points["tip"], points["under_head"]
        offsets = np.array([tip[:2], bearing[:2]]) - target[:2]
        error = np.max(np.linalg.norm(offsets, axis=1))
        if not 0.00075 < error <= 0.005:
            return
        axis = np.cross(points["axis"], UP)
        sine = np.linalg.norm(axis)
        angle = math.atan2(sine, points["axis"] @ UP)
        if angle > math.radians(4):
            return
        palm, orient = self.palm()
        turn = rotate(axis / sine, angle) if sine > 1e-5 else np.eye(3)
        pivot = 0.5 * (tip + bearing)
        correction = -np.mean(offsets, axis=0)
        correction *= min(1.0, 0.0025 / max(np.linalg.norm(correction), 1e-9))
        desired = pivot + turn @ (palm - pivot) + np.r_[correction, 0.0]
        self.go(desired[:2], desired[2], turn @ orient, 0.0, vmax=0.025,
                tol=0.0006, rot_tol=0.015, max_steps=10, label="center threaded bolt")

    def release(self, *, final=False):
        from rc_engine.tasks.tabletop import HOLD_STEPS

        palm, r = self.palm()
        self.go(palm[:2], palm[2], r, 1.0, hold=15, label="release")
        if final and self.env.hold:
            self.go(palm[:2], palm[2], r, 1.0, hold=HOLD_STEPS - self.env.hold, label="release")
        back = palm - 0.045 * r[:, 2]
        self.go(back[:2], back[2], r, 1.0, vmax=0.12, label="back off")
        self.go(back[:2], back[2] + 0.12, r, 1.0, label="retreat")

    def orient_for_descent(self, name, target, above):
        anchor = self.env.part_pose(name)[0]
        palm, r = self.palm()
        lo = self.m.jnt_range[:6, 0]
        hi = self.m.jnt_range[:6, 1]
        ranked = []
        for angle in np.linspace(-math.pi, math.pi, 16, endpoint=False):
            turn = yaw(angle)
            orient = turn @ r
            offset = turn @ (palm - anchor)
            q = self.ik(self.q_tgt, above + offset, orient, iters=35)
            score = 0.10 * abs(angle)
            for p in (above, target):
                q = self.ik(q, p + offset, orient, iters=30)
                actual, frame = self.fk(q)
                score += (20 * np.linalg.norm(actual - p - offset) + np.linalg.norm(frame - orient)
                          + 3 * np.linalg.norm(q - np.clip(q, lo, hi)))
            ranked.append((score, float(angle)))
        _, angle = min(ranked)
        count = max(1, math.ceil(abs(angle) / 0.20))
        for i in range(1, count + 1):
            turn = yaw(angle * i / count)
            p = anchor + turn @ (palm - anchor)
            self.go(p[:2], p[2], turn @ r, 0.0, vmax=0.20, tol=0.006, max_steps=25, label="turn grasp")

    def approach_washer_bore(self, name, target, above):
        import mujoco

        anchor = self.env.part_pose(name)[0]
        palm, r = self.palm()
        held_local = r.T @ (anchor - palm)
        grip_at_pickup = self.raw.gripper
        lo, hi = self.m.jnt_range[:6].T
        start = anchor.copy()
        start[2] = max(anchor[2], above[2])
        forearm, wrist = self.forearm_wrist_geoms()
        wrist_clearance = 0.006
        ranked = []
        for angle in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            q = self.q_tgt
            score = 0.03 * abs(angle)
            offset = palm - anchor
            count = max(1, math.ceil(abs(angle) / 0.15), math.ceil(np.linalg.norm(above - start) / 0.03))
            waypoints = [(start + f * (above - start) + yaw(angle * f) @ offset, yaw(angle * f) @ r)
                         for f in np.linspace(0, 1, count + 1)]
            blendable = []
            for index, (p, orient) in enumerate((*waypoints, (target + yaw(angle) @ offset, yaw(angle) @ r))):
                next_q = self.ik(q, p, orient, iters=20)
                actual, frame = self.fk(next_q)
                clear = True
                if min(forearm, wrist) >= 0 and mujoco.mj_geomDistance(
                        self.m, self.ikd, forearm, wrist, wrist_clearance, None) < wrist_clearance:
                    clear = False
                    actual, frame = self.fk(q)
                    if index < len(waypoints):
                        waypoints[index] = (actual, frame)
                else:
                    q = next_q
                blendable.append(clear and np.linalg.norm(actual - p) <= 0.003
                                 and np.linalg.norm(rotation_error(orient, frame)) <= 0.08)
                score += (20 * np.linalg.norm(actual - p) + np.linalg.norm(frame - orient)
                          + 4 * np.linalg.norm(q - np.clip(q, lo, hi)))
            ranked.append((score, waypoints, blendable))
        _, waypoints, blendable = min(ranked, key=lambda candidate: candidate[0])
        tracking = True
        next_blend = 2
        for index, (p, orient) in enumerate(waypoints):
            if (tracking and next_blend <= index < len(waypoints) - 2
                    and all(blendable[index - 1:index + 2])):
                next_blend = index + 2
                continue
            steps_before = self.steps
            self.go(p[:2], p[2], orient, 0.0, vmax=0.20, tol=0.003, max_steps=24, label="approach bore",
                    transit=True, settle_steps=3 if index == len(waypoints) - 1 else 2)
            tracking_budget = 16 if index > 2 and index == next_blend - 1 else 10
            tracking = tracking and self.steps - steps_before <= tracking_budget
            palm, r = self.palm()
            relative = r.T @ (self.env.part_pose(name)[0] - palm)
            if grasp_lost(held_local, grip_at_pickup, relative, self.raw.gripper, name in self.env._contact_parts()):
                return False
        return True

    def place_vertical_bolt(self, name, goal):
        env = self.env
        standing = goal.pose == "standing"
        standing_tray = standing and goal.seat == "tray"
        self.align_bolt(name, UP if standing else DOWN)
        self.align_bolt(name, UP if standing else DOWN)
        slot, slots = env._tray_slots().get(name, (0, 1))
        target, _ = env.seated_pose(goal, slot, slots)
        above = target + (0.08 if standing else env.task.part(name).part.length + 0.025) * UP
        if goal.on:
            if not self.approach_washer_bore(name, target, above):
                return False
        elif standing:
            self.orient_for_descent(name, target, above)
        if standing:
            current = env.part_pose(name)[0]
            transit = max(current[2], above[2], 0.24)
            self.move_part(name, np.array([current[0], current[1], transit]), speed=0.22, transit=True)
            self.move_part(name, np.array([above[0], above[1], transit]), speed=0.20, transit=True)
        self.move_part(name, above, speed=0.15 if standing else 0.22, transit=not (standing or goal.on))
        self.move_part(name, above, speed=0.11, hold=8)
        if standing_tray and name in env._contact_parts():
            points = env.bolt_points(name)
            axis = np.cross(-points["axis"], UP)
            sine = np.linalg.norm(axis)
            angle = math.atan2(sine, -points["axis"] @ UP)
            if math.radians(2.5) < angle < math.radians(30):
                palm, orient = self.palm()
                turn = rotate(axis / sine, min(angle, math.radians(12)))
                head = points["head"]
                desired = head + turn @ (palm - head)
                self.go(desired[:2], desired[2], turn @ orient, 0.0, vmax=0.08,
                        tol=0.0015, rot_tol=0.015, max_steps=18, label="level standing bolt")
        if not standing:
            if goal.on:
                points = env.bolt_points(name)
                offset = max(np.linalg.norm(points[key][:2] - above[:2]) for key in ("tip", "under_head"))
                if 0.004 < offset < 0.06:
                    palm, orient = self.palm()
                    axis = np.cross(points["axis"], UP)
                    sine = np.linalg.norm(axis)
                    angle = math.atan2(sine, points["axis"] @ UP)
                    desired = rotate(axis / sine, angle) @ orient if sine > 1e-5 else orient
                    target_palm = above - desired @ (orient.T @ (env.part_pose(name)[0] - palm))
                    self.go(target_palm[:2], target_palm[2], desired, 0.0, vmax=0.10, tol=0.0015,
                            rot_tol=0.035, max_steps=28, label="align bore")
            self.move_part(name, target + (env.task.part(name).part.length - 0.014) * UP, speed=0.045,
                           label="insert bolt")
        self.move_part(name, target + 0.001 * UP, speed=0.04, hold=55 if standing_tray else 65,
                       label="lower bolt" if standing else "insert bolt")
        if goal.on and goal.seat:
            self.center_threaded_bolt(name, target)
        if standing_tray and self.active_goal == len(env.task.goals) - 1:
            self.release(final=True)
        else:
            self.release()

    def place(self, name, goal, kind):
        part = self.env.task.part(name).part
        if part.shape == "bolt" and (goal.pose == "standing" or goal.on):
            return self.place_vertical_bolt(name, goal)
        elif goal.seat == "tray":
            self.place_tray(name, goal)
        elif part.shape == "washer" and (kind == "hole_vertical" or goal.on):
            self.place_washer(name, goal)
        elif kind == "hex_pocket":
            self.place_hex(name, goal)
        elif kind == "hole_vertical":
            return self.insert_hole(name, goal)
        else:
            raise ValueError(f"unsupported goal: {goal}")

    def run(self, seed):
        env = self.env
        self.raw = env.reset(seed, {"profile": self.profile})
        self.bind_model()
        self.motion = MotionLimiter() if self.safe_motion and not self.box_preview else None
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 7919]) if self.noise_all_moves else seed)
        self.q_tgt = env.target.copy()
        if self.record_command is not None:
            self.command_target = env.target.copy()
        self.setp = self.fk(self.q_tgt)[0]
        self.steps, self.success, self.score = 0, False, 0.0
        self.protective_stop, self.safety_blocked = None, False
        self.buf_img, self.buf_prop, self.buf_act = [], [], []
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.home_r = self.palm()[1]
        self.instruction = env.spec.instruction or ""
        self.active_goal = -1
        if self.recorder is not None:
            self.recorder.reset()
        try:
            for self.active_goal, goal in enumerate(env.task.goals):
                name = goal.part
                kind = env.seats[goal.seat].kind if goal.seat in env.seats else ""
                bolt = env.task.part(name).part.shape == "bolt"
                placed = False
                for _ in range(self.goal_attempts):
                    if env._goal_ok(goal):
                        placed = True
                        break
                    if self.pick(name, for_bore=kind == "hole_vertical" and not goal.on,
                                 for_pocket=kind == "hex_pocket", near_head=bolt and bool(goal.on)):
                        placed = self.place(name, goal, kind) is not False
                if self.goal_attempts == 1 and not placed:
                    break
                if self.goal_attempts > 1 and env.task.ordered and not env._goal_ok(goal):
                    break
            p, r = self.palm()
            self.active_goal = -1
            self.go(p[:2], p[2], r, 1.0, hold=30 if self.goal_attempts == 1 else 40, label="settle")
        except EpisodeDone:
            pass
        if self.protective_stop is not None or getattr(env, "protective_stop", None) is not None:
            return "protective_stop"
        if self.safety_blocked:
            return "safety_blocked"
        return "success" if self.success else "fail"
