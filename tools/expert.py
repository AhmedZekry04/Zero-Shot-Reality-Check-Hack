"""Privileged fastener expert running in-process in the practice engine."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from rc_engine.arm_limits import JOINT_RANGES, STOP_SPEED, box_margin, joint_violation
from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog
from rc_engine.tasks.tabletop import CONTROL_DT, SUBSTEPS, _ARM_KP, _ARM_KV, _LOOKAHEAD_ALPHA
from rc_engine.tasks.variation import gap, shape_of

MAXD = np.full(6, 0.05)  # v13 / real arm: every joint clamped to 0.05 rad per 50 ms step
DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
TABLE_Z = 0.0
MAX_STEPS = 1200
BOX_MARGIN = 0.015


class EpisodeDone(Exception):
    pass


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def rotation_error(desired, actual):
    quat = np.zeros(4)
    err = np.zeros(3)
    mujoco.mju_mat2Quat(quat, (desired @ actual.T).ravel())
    mujoco.mju_quat2Vel(err, quat if quat[0] >= 0 else -quat, 1.0)
    return err


def rotation(axis, angle):
    quat, matrix = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, axis, angle)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


class Expert:
    def __init__(self, task: str, noise: float, record=None, debug: bool = False, *,
                 profile: str = "public", env=None):
        self.env = builtin_catalog().make(task) if env is None else env
        self.env.configure_episode("three_view", MAX_STEPS, None)
        self.noise, self.record, self.debug = noise, record, debug
        self.profile = profile

    def _bind_model(self):
        self.m, self.tip = self.env.model, self.env.tip
        self.ikd = mujoco.MjData(self.m)
        self.servo_data = mujoco.MjData(self.m)
        self.safe_lo, self.safe_hi = self.env.ctrl_range[:6].T.copy()
        for joint, (lo, hi) in JOINT_RANGES.values():
            self.safe_lo[joint] = max(self.safe_lo[joint], lo + 0.01)
            self.safe_hi[joint] = min(self.safe_hi[joint], hi - 0.01)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        self.ikd.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.ikd)
        mujoco.mj_comPos(self.m, self.ikd)
        return self.ikd.site_xpos[self.tip].copy(), self.ikd.site_xmat[self.tip].reshape(3, 3).copy()

    def ik(self, q, p_des, r_des, iters=8):
        q = q.copy()
        lo, hi = self.safe_lo, self.safe_hi
        for _ in range(iters):
            p, r = self.fk(q)
            e_r = rotation_error(r_des, r)
            mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
            jac = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            e = np.concatenate([p_des - p, 0.6 * e_r])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
            dq = np.clip(dq, -0.2, 0.2)
            minimum = min(BOX_MARGIN, box_margin(self.env._box.points(self.ikd)))
            for scale in (1.0, 0.5, 0.25, 0.125):
                candidate = np.clip(q + scale * dq, lo, hi)
                self.fk(candidate)
                if box_margin(self.env._box.points(self.ikd)) >= minimum:
                    q = candidate
                    break
            else:
                break
        return q

    def palm(self):
        d = self.env.data
        return d.site_xpos[self.tip].copy(), d.site_xmat[self.tip].reshape(3, 3).copy()

    def pad_tip_offset(self) -> float:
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
        cw = np.array(closing_world, float)
        cw[2] = 0.0
        cw /= np.linalg.norm(cw)
        c_loc = self.c_loc
        best = None
        for s in (1.0, -1.0):
            c = s * cw
            w = np.column_stack([c, np.cross(DOWN, c), DOWN])
            loc = np.column_stack([c_loc, np.cross(UP, c_loc), UP])
            r = w @ loc.T
            ang = math.acos(max(-1.0, min(1.0, (np.trace(r_ref.T @ r) - 1) / 2)))
            if best is None or ang < best[0]:
                best = (ang, r)
        return best[1]

    def closing_world(self, r=None):
        return (self.palm()[1] if r is None else r) @ self.c_loc

    def nut_top_z(self, name, pos, rot, part):
        """Highest collision-mesh vertex of a nut in the current pose."""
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

    # ------------------------------------------------------------------ execution + recording
    def servo_inputs(self, dq, grip):
        env = self.env
        dq = np.clip(dq, -MAXD, MAXD)
        lo, hi = env.ctrl_range[:6].T
        target = np.clip(env.target + dq, lo, hi)
        scale, _, _ = env._speed.scale_step(env.target, target - env.target)
        target = env.target + scale * (target - env.target)
        return target, dq * (scale / CONTROL_DT), env.grip_closed_ctrl + grip * (
            env.grip_open_ctrl - env.grip_closed_ctrl)

    def clean_next_joints(self, dq, grip):
        env, scratch = self.env, self.servo_data
        mujoco.mj_copyData(scratch, self.m, env.data)
        target, velocity, control = self.servo_inputs(dq, grip)
        env._drive(scratch, target, env.q_cmd, velocity, control)
        return scratch.qpos[:6].copy()

    def preview_step(self, dq, grip, speed_limit, margin):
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
        env = self.env
        dq = np.clip(env.target + dq, self.safe_lo, self.safe_hi) - env.target
        dq = np.clip(dq, -MAXD, MAXD)
        brake = np.clip(env.data.qpos[:6] - env.target, -MAXD, MAXD)
        reverse = np.clip(brake - 0.02 * env.data.qvel[:6], -MAXD, MAXD)
        candidates = (dq, 0.7 * dq, 0.4 * dq, np.zeros(6), brake, reverse, -0.4 * dq)
        for speed_limit, margin in ((0.85 * STOP_SPEED, 0.006), (STOP_SPEED, 0.0)):
            for candidate in candidates:
                if (joints := self.preview_step(candidate, grip, speed_limit, margin)) is not None:
                    return candidate, joints
        self.safety_blocked = True
        raise EpisodeDone

    def step(self, dq, grip, noisy):
        raw = self.raw
        clean, clean_next = self.safe_step(dq, grip)
        exe = clean
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
            exe, _ = self.safe_step(exe, grip)
        res = self.env.step(JointDelta(tuple(float(v) for v in exe), float(grip)))
        if self.record:
            self.record(raw, np.r_[clean_next, grip].astype(np.float32), res.done, clean, exe)
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        if res.success:
            self.success = True
            raise EpisodeDone
        if res.done:
            raise EpisodeDone

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010, max_steps=180, label="", rot_tol=None):
        """Move the palm site to (xy, z) with orientation r_des; or hold still for `hold` steps."""
        wp = np.array([xy[0], xy[1], z])
        still, done, n = 0, 0, 0
        last = self.palm()[0]
        while True:
            delta = wp - self.setp
            dist = float(np.linalg.norm(delta))
            vstep = vmax * 0.05
            self.setp = wp if dist <= vstep else self.setp + delta * (vstep / dist)
            dq = np.clip(self.ik(self.q_tgt, self.setp, r_des) - self.q_tgt, -0.9 * MAXD, 0.9 * MAXD)
            self.step(dq, grip, noisy=(hold == 0))
            n += 1
            pos, rot = self.palm()
            still = still + 1 if np.linalg.norm(pos - last) < 0.0004 else 0
            last = pos
            at_setp = dist <= vstep
            if hold:
                done += 1
                if done >= hold:
                    break
            elif (at_setp and (np.linalg.norm(pos - wp) < tol or (rot_tol is None and still >= 8))
                  and (rot_tol is None or np.linalg.norm(rotation_error(r_des, rot)) < rot_tol)):
                done += 1
                if done >= 3:
                    break
            if n >= max_steps:
                break
        if self.debug:
            print(f"    {label:14s} step {self.steps:4d} palm_err {np.linalg.norm(self.palm()[0] - wp):.3f} "
                  f"grip {self.raw.gripper:.2f}", flush=True)

    # ------------------------------------------------------------------ skills
    def pick(self, name, *, for_bore=False, for_pocket=False):
        part = self.env._parts[name].part
        if for_pocket:
            if self.palm()[1][2, 2] > -0.85:
                self.orient_for_pick()
            for adjustment in (0.0, 0.009):
                height = self.env.part_pose(name)[0][2]
                self.grasp(name, adjustment)
                if self.env.part_pose(name)[0][2] > height + 0.06:
                    if abs(self.env.part_pose(name)[1][2, 2]) < 0.85:
                        self.stage_edge_nut(name)
                        height = self.env.part_pose(name)[0][2]
                        self.grasp(name)
                    return self.env.part_pose(name)[0][2] > height + 0.06
                p, r = self.palm()
                self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
            return False
        if part.shape != "bolt":
            return self.grasp(name)
        for adjustment in (0.0, 0.009, -0.004):
            z = self.env.part_pose(name)[0][2]
            if not self.grasp(name, adjustment):
                return False
            if self.env.part_pose(name)[0][2] > z + 0.06:
                points = self.env.bolt_points(name)
                if for_bore and points["axis"][2] < -0.25:
                    if not self.stage_upright_bolt(name):
                        return False
                    for retry_adjustment in (0.009, 0.0, -0.004):
                        z = self.env.part_pose(name)[0][2]
                        if self.grasp(name, retry_adjustment) and self.env.part_pose(name)[0][2] > z + 0.06:
                            return True
                        p, r = self.palm()
                        self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
                    return False
                return True
            p, r = self.palm()
            self.go(p[:2], p[2], r, 1.0, hold=8, label="reopen")
        return False

    def grasp(self, name, adjustment=0.0):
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
                g = 0.5 * (bp["under_head"] + bp["tip"])
                r_g = self.r_closing(np.cross(UP, u), r_now)
                z = TABLE_Z + pad + 0.004 + adjustment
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
            z = TABLE_Z + pad + 0.001
        else:  # nut
            g, kind = pos, "nut"
            closing = rot @ self.nut_flat_normal_body(name)
            # choose among the three flat pairs the one closest to the current gripper yaw
            cands = [rz(k * math.pi / 3) @ closing for k in range(3)]
            cw = self.closing_world()
            closing = max(cands, key=lambda c: abs(float(c @ cw)))
            r_g = self.r_closing(closing, r_now)
            top = self.nut_top_z(name, pos, rot, part)
            z = top - 0.010 + pad + adjustment
        self.go(g[:2], z + 0.10, r_g, 1.0, label=f"hover {kind}")
        self.go(g[:2], z, r_g, 1.0, vmax=0.15, label="descend")
        self.go(g[:2], z, r_g, 0.0, hold=15, label="close")
        self.go(g[:2], max(z, TABLE_Z) + 0.18, r_g, 0.0, label="lift")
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
                desired = rotation(delta / angle, fraction * angle) @ orient
                self.go(xy, high, desired, 1.0, rot_tol=0.08, max_steps=18, label="orient for pick")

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
            desired = rotation(axis / sine, fraction * angle) @ orient
            self.go(palm[:2], palm[2], desired, 0.0, rot_tol=0.08, max_steps=18, label="flatten nut")
        palm, orient = self.palm()
        pos = env.part_pose(name)[0]
        target = palm - (pos[2] - 0.05) * UP
        self.go(target[:2], target[2], orient, 0.0, vmax=0.20, max_steps=45, label="lower for regrasp")
        palm, orient = self.palm()
        self.go(palm[:2], palm[2], orient, 1.0, hold=15, label="release for regrasp")
        self.orient_for_pick()

    def stage_upright_bolt(self, name):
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
        self.go(xy, 0.33, orient, 0.0, label="carry to regrasp")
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
        env = self.env
        seat_pos, seat_quat = env.seated_pose(goal, *env._tray_slots()[name])
        r_seat = np.zeros(9)
        mujoco.mju_quat2Mat(r_seat, seat_quat)
        r_seat = r_seat.reshape(3, 3)
        part = env._parts[name].part
        palm_now, r_now = self.palm()
        pos_now = env.part_pose(name)[0]
        if part.shape == "bolt" and goal.pose == "standing":
            r_c = self.turn_bolt(name, UP)
            palm_now, pos_now = self.palm()[0], env.part_pose(name)[0]
        elif part.shape == "bolt" and abs((env.bolt_points(name)["axis"])[2]) < 0.5:
            r_c = self.r_closing(np.cross(UP, r_seat[:, 0]), r_now)   # lying bolt: align with the tray's long side
        else:
            r_c = r_now
        high = TABLE_Z + 0.32
        offset = palm_now[2] - pos_now[2]
        self.go(seat_pos[:2], high, r_c, 0.0, label="carry")
        release_gap = 0.003 if goal.pose == "standing" else 0.03
        self.go(seat_pos[:2], seat_pos[2] + offset + release_gap, r_c, 0.0, vmax=0.12, label="lower")
        self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def place_hex(self, name, goal):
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
                yaw = wrap(math.atan2(n_seat[1], n_seat[0]) - math.atan2(n_now[1], n_now[0]), math.pi / 3)
                desired = rz(yaw) @ orient
            else:
                relative = rot.T @ orient
                desired = min((r_seat @ rz(k * math.pi / 3) @ flip @ relative
                               for k in range(6) for flip in (np.eye(3), np.diag([1, -1, -1]))),
                              key=lambda candidate: np.linalg.norm(rotation_error(candidate, orient)))
            return seat_pos - desired @ (orient.T @ (pos - palm)), desired

        high = TABLE_Z + 0.32
        if abs(env.part_pose(name)[1][2, 2]) < 0.9:
            palm_now, r_now = self.palm()
            self.go(palm_now[:2], high, r_now, 0.0, label="lift")
        target_palm, r_c = target()
        self.go(target_palm[:2], high, r_c, 0.0, label="carry")
        target_palm, r_c = target()
        self.go(target_palm[:2], target_palm[2] + 0.04, r_c, 0.0, vmax=0.2, max_steps=55, label="above pocket")
        for clearance in (0.020, 0.006, 0.0):
            target_palm, r_c = target()
            z = target_palm[2] + clearance
            self.go(target_palm[:2], z, r_c, 0.0, vmax=0.12, tol=0.003, max_steps=28, label="lower")
            if clearance:
                self.go(target_palm[:2], z, r_c, 0.0, hold=7, label="settle alignment")
        palm, orient = self.palm()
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
        check_data = mujoco.MjData(self.m) if protected_geoms else None
        if check_data is not None:
            mujoco.mj_copyData(check_data, self.m, env.data)
        candidates = []
        for roll in np.arange(12) * math.pi / 6:
            desired = rz(roll) @ rotation(axis, theta) @ r
            delta = rotation_error(desired, r)
            angle = np.linalg.norm(delta)
            waypoints = [rotation(delta / angle, v * angle) @ r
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
        for r_v in route:
            self.go(pivot[:2], pivot[2], r_v, 0.0, tol=0.007, rot_tol=0.05, max_steps=30, label="tilt")
        for height, label in ((0.045, "over hole"), (0.008, "align bolt"), (-0.022, "insert")):
            p_now, r_now = self.palm()
            points = env.bolt_points(name)
            tip, head = points["tip"], points["head"]
            u = (tip - head) / np.linalg.norm(tip - head)
            axis = np.cross(u, DOWN)
            sine = np.linalg.norm(axis)
            r_v = rotation(axis / sine, math.atan2(sine, u @ DOWN)) @ r_now if sine > 1e-5 else r_now
            p = np.r_[hole, seat.top_z + height] - r_v @ (r_now.T @ (tip - p_now))
            self.go(p[:2], p[2], r_v, 0.0, vmax=0.1 if height < 0.01 else 0.25,
                    tol=0.002, rot_tol=0.035, max_steps=65, label=label)
        p_now = self.palm()[0]
        tip = env.bolt_points(name)["tip"]
        if tip[2] > seat.top_z or np.linalg.norm(tip[:2] - hole) > 0.01:
            return False
        self.go(p_now[:2], p_now[2], r_v, 1.0, hold=15, label="release")
        back = p_now - 0.06 * (r_v[:, 2])                    # back off along the approach axis, then up
        self.go(back[:2], back[2], r_v, 1.0, vmax=0.15, label="back off")
        self.go(back[:2], back[2] + 0.10, r_v, 1.0, label="retreat")
        return True

    def place_washer(self, name, goal):
        """Lower a flat washer onto a bore or over a standing bolt using live alignment."""
        env = self.env
        seat_pos, _ = env.seated_pose(goal)
        palm, r = self.palm()
        pos, _ = env.part_pose(name)
        target = seat_pos + palm - pos
        clearance = 0.04
        if goal.on:
            clearance += max(0.0, env.bolt_points(goal.on)["tip"][2] - seat_pos[2])
        high = target[2] + clearance
        self.go(target[:2], high, r, 0.0, label="above washer seat")
        self.go(target[:2], target[2] + 0.001, r, 0.0, vmax=0.04, tol=0.002, label="seat washer")
        self.go(target[:2], self.palm()[0][2], r, 1.0, hold=15, label="release")
        self.go(target[:2], high, r, 1.0, label="retreat")

    # ------------------------------------------------------------------ episode
    def run(self, seed):
        env = self.env
        self.raw = env.reset(seed, {"profile": self.profile})
        self._bind_model()
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 7919]))
        self.q_tgt = env.target.copy()
        self.setp = self.fk(self.q_tgt)[0]
        self.steps, self.success, self.score = 0, False, 0.0
        self.safety_blocked = False
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.home_r = self.palm()[1]
        self.instruction = env.spec.instruction or ""
        try:
            for goal in env.task.goals:
                kind = env.seats[goal.seat].kind if goal.seat in env.seats else ""
                part = env.task.part(goal.part).part
                if env._goal_ok(goal):
                    continue
                if not self.pick(goal.part, for_bore=kind == "hole_vertical", for_pocket=kind == "hex_pocket"):
                    break
                if goal.seat == "tray":
                    self.place_tray(goal.part, goal)
                elif part.shape == "washer" and (kind == "hole_vertical" or goal.on):
                    self.place_washer(goal.part, goal)
                elif kind == "hex_pocket":
                    self.place_hex(goal.part, goal)
                elif kind == "hole_vertical":
                    if not self.insert_hole(goal.part, goal):
                        break
                else:
                    raise ValueError(f"unsupported goal: {goal}")
            p, r = self.palm()
            self.go(p[:2], p[2], r, 1.0, hold=30)
        except EpisodeDone:
            pass
        if env.protective_stop is not None:
            return "protective_stop"
        if self.safety_blocked:
            return "safety_blocked"
        return "success" if self.success else "fail"
