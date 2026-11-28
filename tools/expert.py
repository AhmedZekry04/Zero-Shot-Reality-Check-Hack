"""Privileged fastener expert running in-process in the practice engine."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog
from rc_engine.tasks.tabletop import CONTROL_DT

MAXD = np.full(6, 0.05)  # v13 / real arm: every joint clamped to 0.05 rad per 50 ms step
DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
TABLE_Z = 0.0
MAX_STEPS = 1200


class EpisodeDone(Exception):
    pass


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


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
        self.label_data = mujoco.MjData(self.m) if self.record else None
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        self.ikd.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.ikd)
        mujoco.mj_comPos(self.m, self.ikd)
        return self.ikd.site_xpos[self.tip].copy(), self.ikd.site_xmat[self.tip].reshape(3, 3).copy()

    def ik(self, q, p_des, r_des, iters=8):
        q = q.copy()
        for _ in range(iters):
            p, r = self.fk(q)
            e_r = 0.5 * sum(np.cross(r[:, i], r_des[:, i]) for i in range(3))
            mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
            jac = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            e = np.concatenate([p_des - p, 0.6 * e_r])
            q += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), e)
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
    def clean_next_joints(self, dq, grip):
        env, scratch = self.env, self.label_data
        mujoco.mj_copyData(scratch, self.m, env.data)
        lo, hi = env.ctrl_range[:6].T
        target = np.clip(env.target + dq, lo, hi)
        scale, _, _ = env._speed.scale_step(env.target, target - env.target)
        target = env.target + scale * (target - env.target)
        control = env.grip_closed_ctrl + grip * (env.grip_open_ctrl - env.grip_closed_ctrl)
        env._drive(scratch, target, env.q_cmd, dq * (scale / CONTROL_DT), control)
        return scratch.qpos[:6].copy()

    def step(self, dq, grip, noisy):
        raw = self.raw
        exe = dq
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
        clean_next = self.clean_next_joints(dq, grip) if self.record and not np.array_equal(dq, exe) else None
        res = self.env.step(JointDelta(tuple(float(v) for v in exe), float(grip)))
        if self.record:
            joints = res.obs.joint_pos if clean_next is None else clean_next
            self.record(raw, np.r_[joints, grip].astype(np.float32), res.done, dq, exe)
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        if res.success:
            self.success = True
            raise EpisodeDone
        if res.done:
            raise EpisodeDone

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010, max_steps=180, label=""):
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
            pos = self.palm()[0]
            still = still + 1 if np.linalg.norm(pos - last) < 0.0004 else 0
            last = pos
            at_setp = dist <= vstep
            if hold:
                done += 1
                if done >= hold:
                    break
            elif at_setp and (np.linalg.norm(pos - wp) < tol or still >= 8):
                done += 1
                if done >= 3:
                    break
            if n >= max_steps:
                break
        if self.debug:
            print(f"    {label:14s} step {self.steps:4d} palm_err {np.linalg.norm(self.palm()[0] - wp):.3f} "
                  f"grip {self.raw.gripper:.2f}", flush=True)

    # ------------------------------------------------------------------ skills
    def pick(self, name):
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
                z = TABLE_Z + pad + 0.004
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
            z = top - 0.010 + pad
        self.go(g[:2], z + 0.10, r_g, 1.0, label=f"hover {kind}")
        self.go(g[:2], z, r_g, 1.0, vmax=0.15, label="descend")
        self.go(g[:2], z, r_g, 0.0, hold=15, label="close")
        self.go(g[:2], max(z, TABLE_Z) + 0.18, r_g, 0.0, label="lift")
        return True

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
        pos_now, rot_now = env.part_pose(name)
        n_now, n_seat = rot_now @ n_body, r_seat @ n_body
        palm_now, r_now = self.palm()
        tilted = abs(rot_now[2, 2]) < 0.9
        if tilted:
            r_c = r_seat @ rot_now.T @ r_now
        else:
            dyaw = wrap(math.atan2(n_seat[1], n_seat[0]) - math.atan2(n_now[1], n_now[0]), math.pi / 3)
            r_c = rz(dyaw) @ r_now
        part_in_palm = r_now.T @ (pos_now - palm_now)
        target_palm = seat_pos - r_c @ part_in_palm
        high = TABLE_Z + 0.32
        if tilted:
            self.go(palm_now[:2], high, r_now, 0.0, label="lift")
        self.go(target_palm[:2], high, r_c, 0.0, label="carry")
        self.go(target_palm[:2], target_palm[2] + 0.04, r_c, 0.0, vmax=0.2, label="above pocket")
        self.go(target_palm[:2], target_palm[2], r_c, 0.0, vmax=0.05, tol=0.004, label="lower")
        self.go(target_palm[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        self.go(target_palm[:2], high, r_c, 1.0, label="retreat")

    def turn_bolt(self, name, direction):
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
            self.go(p_i[:2], p_i[2], r_i, 0.0, vmax=0.25, tol=0.012, max_steps=40,
                    label=f"tilt {i}/{turn_steps}")
        return rot(c, theta) @ r0

    def insert_hole(self, name, goal):
        """Turn a held bolt tip-down, then insert it into its hole."""
        env = self.env
        seat = env.seats[goal.seat]
        self.turn_bolt(name, DOWN)
        palm, r_v = self.palm()
        tip = env.bolt_points(name)["tip"]
        tip_offset = tip - palm
        hole = np.array([seat.xy[0], seat.xy[1]])
        # 2. over the hole, tip 3 cm above the mouth
        p = np.array([hole[0], hole[1], seat.top_z + 0.03]) - tip_offset
        self.go(p[:2], p[2], r_v, 0.0, vmax=0.2, tol=0.004, label="over hole")
        # 3. lower until the tip is 2 cm inside the mouth (stall detection accepts contact with the chamfer)
        p = np.array([hole[0], hole[1], seat.top_z - 0.02]) - tip_offset
        self.go(p[:2], p[2], r_v, 0.0, vmax=0.05, tol=0.003, label="insert")
        p_now = self.palm()[0]
        self.go(p_now[:2], p_now[2], r_v, 1.0, hold=15, label="release")
        back = p_now - 0.06 * (r_v[:, 2])                    # back off along the approach axis, then up
        self.go(back[:2], back[2], r_v, 1.0, vmax=0.15, label="back off")
        self.go(back[:2], back[2] + 0.10, r_v, 1.0, label="retreat")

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
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.instruction = env.spec.instruction or ""
        try:
            for goal in env.task.goals:
                kind = env.seats[goal.seat].kind if goal.seat in env.seats else ""
                part = env.task.part(goal.part).part
                if env._goal_ok(goal):
                    continue
                if not self.pick(goal.part):
                    break
                if goal.seat == "tray":
                    self.place_tray(goal.part, goal)
                elif part.shape == "washer" and (kind == "hole_vertical" or goal.on):
                    self.place_washer(goal.part, goal)
                elif kind == "hex_pocket":
                    self.place_hex(goal.part, goal)
                elif kind == "hole_vertical":
                    self.insert_hole(goal.part, goal)
                else:
                    raise ValueError(f"unsupported goal: {goal}")
            p, r = self.palm()
            self.go(p[:2], p[2], r, 1.0, hold=30)
        except EpisodeDone:
            pass
        return "success" if self.success else "fail"
