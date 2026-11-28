"""Privileged scripted expert + demonstration recorder (runs in-process in the public engine).

Reads ground-truth part poses from the simulator and plans top-down grasps with damped-least-squares IK.
The recorder keeps downscaled policy views, measured proprio, the instruction, clean intended labels,
and the distinct submitted actions and resulting motion. With --noise, labels stay clean (DART-style).

Run inside the engine image (rc-engine:dev), which has rc_engine at /app:

    docker run --rm --gpus all -e MUJOCO_GL=egl -e PYTHONPATH=/app -v $REPO/tools:/tools -v $WORK:/work \
      --entrypoint python rc-engine:dev /tools/expert.py --task bolt_to_tray --seeds 100-399 --out /work/x.npz

Not part of the policy: judging never imports this file.
"""
from __future__ import annotations

import argparse
import io
import math
import time

import mujoco
import numpy as np
from PIL import Image

from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog

IMG_W, IMG_H = 96, 54
CAMS = ("wrist", "left", "right")
MAXD = np.full(6, 0.05)  # v13 / real arm: every joint clamped to 0.05 rad per 50 ms step
DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
TABLE_Z = 0.0
MAX_STEPS = 900


class EpisodeDone(Exception):
    pass


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def axis_rotation(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


class Expert:
    def __init__(self, task: str, noise: float, record: bool, debug: bool):
        self.env = builtin_catalog().make(task)
        self.env.configure_episode("three_view", 1200, None)
        self.noise, self.record, self.debug = noise, record, debug
        self.rng = np.random.default_rng(0)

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

    # ------------------------------------------------------------------ execution + recording
    def frames(self, images):
        out = []
        for cam in CAMS:
            buf = io.BytesIO()
            Image.fromarray(images[cam]).save(buf, format="JPEG", quality=90)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            out.append(np.asarray(img))
        return np.concatenate(out, axis=2)

    @staticmethod
    def measured(raw):
        return np.concatenate([raw.joint_pos, [raw.gripper], raw.joint_vel, raw.ee_pos, raw.ee_quat])

    def step(self, dq, grip, noisy):
        raw = self.raw
        start = self.q_tgt
        exe = dq
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
        action = JointDelta(tuple(float(v) for v in exe), float(grip))
        res = self.env.step(action)
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        self.success = res.success
        if self.record:
            self.trace.append({
                "acts": np.append(dq, grip).astype(np.float32),
                "submitted_actions": np.array((*action.values, action.gripper)),
                "pre_state": self.measured(raw),
                "post_state": self.measured(res.obs),
                "target_before": start,
                "applied_target_delta": self.q_tgt - start,
                "measured_joint_delta": res.obs.joint_pos - raw.joint_pos,
                **({"imgs": self.frames(raw.images)} if raw.images else {}),
            })
        if res.success:
            self.end_reason = "success_hold"
            raise EpisodeDone
        if res.done:
            self.end_reason = "protective_stop" if "protective_stop" in res.limits else "engine_limit"
            raise EpisodeDone
        if self.steps >= MAX_STEPS:
            self.end_reason = "expert_step_limit"
            raise EpisodeDone

    def episode_data(self):
        n = len(self.trace)
        if not n:
            return {}
        rows = {key: np.stack([row[key] for row in self.trace]) for key in self.trace[0]}
        rows.update(
            props=rows["pre_state"][:, :7].astype(np.float32),
            eps=np.full(n, self.seed),
            instr=np.full(n, self.instruction),
            task=np.full(n, self.env.spec.task_id),
            seed=np.full(n, self.seed),
            noise=np.full(n, self.noise),
            step=np.arange(n),
            terminal=np.arange(n) == n - 1,
            outcome=np.full(n, self.outcome),
            end_reason=np.full(n, self.end_reason),
        )
        if self.raw.images:
            rows["episode_goal_imgs"] = self.frames(self.env.spec.episode_goal.frames())[None]
            rows["goal_eps"] = np.array([self.seed])
        return rows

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
    def flatten_nut(self, name):
        env = self.env
        part = env._parts[name].part
        pos, rot = env.part_pose(name)
        r = self.r_closing(np.cross(UP, rot[:, 2]), self.palm()[1])
        z = pos[2] + self.pad_tip - 0.004
        self.go(pos[:2], z + 0.10, r, 1.0, label="hover edge nut")
        self.go(pos[:2], z, r, 1.0, vmax=0.12, label="approach edge nut")
        self.go(pos[:2], z, r, 0.0, hold=15, label="grasp edge nut")
        self.go(pos[:2], z + 0.18, r, 0.0, label="lift edge nut")
        if env.part_pose(name)[0][2] < 0.10:
            return False
        self.lay_down(name, 2, part.lying_radius)
        return env._lying(name)

    def lay_bolt_down(self, name):
        """Lift a non-horizontal bolt off the fixture and lay it down for a shank regrasp."""
        env = self.env
        part = env._parts[name].part
        points = env.bolt_points(name)
        u = points["tip"] - points["head"]
        u /= np.linalg.norm(u)
        if u[2] <= 0:
            return False
        if part.length < 0.075:
            horiz = u.copy()
            horiz[2] = 0
            if np.linalg.norm(horiz) < 0.05:
                return False
            closing = np.cross(UP, horiz)
            r = self.r_closing(closing, self.palm()[1])
            r = axis_rotation(closing, -0.55) @ r
            g = points["under_head"] + 0.65 * (points["tip"] - points["under_head"])
            p = g - r[:, 2] * (self.pad_tip - 0.022)
            h = p - 0.10 * r[:, 2]
            self.go(h[:2], h[2], r, 1.0, label="hover leaning bolt")
            self.go(p[:2], p[2], r, 1.0, vmax=0.08, tol=0.004, label="approach leaning bolt")
            self.go(p[:2], p[2], r, 0.0, hold=15, label="grasp leaning bolt")
            self.go(p[:2], p[2] + 0.18, r, 0.0, label="lift leaning bolt")
        elif not self.pick(name):
            return False
        pos, _ = env.part_pose(name)
        if pos[2] < 0.12:
            return False
        self.lay_down(name, 0, part.lying_radius, clearance=0.11, align=part.length < 0.075)
        return env._lying(name)

    def lay_down(self, name, axis, resting_height, clearance=0.0, align=False):
        env = self.env
        pos, rotation = env.part_pose(name)
        palm, r = self.palm()
        u = rotation[:, axis]
        c = self.closing_world(r)
        angle = math.atan2(np.cross(c, u)[2], u[2])
        away = pos[:2] - env.episode.fixture.to_world((0.0, 0.0))
        away /= np.linalg.norm(away)
        stage = np.append(pos[:2] + clearance * away, max(pos[2], 0.20))
        local = r.T @ (pos - palm)
        if axis == 0:
            angle = wrap(angle - math.pi / 2, math.pi)
        else:
            stage[0] -= 0.035
            options = (wrap(angle, 2 * math.pi), wrap(angle + math.pi, 2 * math.pi))
            angle = min(options, key=lambda a: np.linalg.norm((stage - axis_rotation(c, a) @ r @ local)[:2]))
        p = stage - r @ local
        self.go(p[:2], p[2], r, 0.0, label="clear fixture")
        for fraction in np.linspace(0.125, 1.0, 8):
            r_flat = axis_rotation(c, angle * fraction) @ r
            p = stage - r_flat @ local
            self.go(p[:2], p[2], r_flat, 0.0, tol=0.006, max_steps=40, label="rotate part")
        if align:
            u_flat = axis_rotation(c, angle) @ u
            yaw = wrap(env.episode.fixture.yaw - math.atan2(u_flat[1], u_flat[0]), math.pi)
            for fraction in (1 / 3, 2 / 3, 1.0):
                r_place = rz(yaw * fraction) @ r_flat
                p = stage - r_place @ local
                self.go(p[:2], p[2], r_place, 0.0, tol=0.006, label="align part over table")
            r_flat = r_place
        stage[2] = TABLE_Z + resting_height + 0.012
        p = stage - r_flat @ local
        self.go(p[:2], p[2], r_flat, 0.0, vmax=0.16, tol=0.004, max_steps=90, label="lower part to table")
        self.go(p[:2], p[2], r_flat, 1.0, hold=15, label="release part on table")
        self.go(p[:2], p[2] + 0.08, r_flat, 1.0, label="clear laid part")

    def pick(self, name, precise=False, alternate=False):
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
                if alternate:
                    g += 0.1 * (bp["tip"] - bp["under_head"])
                    r_g = r_g @ rz(math.pi)
                z = TABLE_Z + pad + 0.004
                kind = "lying"
            elif u[2] > 0:                            # standing on its head / leaning: grasp near the tip
                g = bp["tip"] - u * min(0.03, 0.4 * part.length)
                horiz = u.copy()
                horiz[2] = 0.0
                closing = np.cross(UP, horiz) if np.linalg.norm(horiz) > 0.05 else self.closing_world()
                r_g = self.r_closing(closing, r_now)
                z = g[2] + 0.08
                kind = "upright"
            else:
                return False
        elif part.shape == "washer":
            if abs(rot[2, 2]) < 0.9:
                return False
            g, kind = pos, "flat"
            r_g = r_now
            z = TABLE_Z + pad + 0.001
        else:  # nut
            if abs(rot[2, 2]) < 0.9:
                return False
            g, kind = pos, "flat"
            closing = rot @ self.nut_flat_normal_body(name)
            # choose among the three flat pairs the one closest to the current gripper yaw
            cands = [rz(k * math.pi / 3) @ closing for k in range(3)]
            cw = self.closing_world()
            closing = max(cands, key=lambda c: abs(float(c @ cw)))
            r_g = self.r_closing(closing, r_now)
            top = pos[2] + 0.5 * part.thickness
            z = top - 0.010 + pad
        self.go(g[:2], z + 0.10, r_g, 1.0, label=f"hover {kind}")
        self.go(g[:2], z, r_g, 1.0, vmax=0.15, tol=0.003 if precise else 0.010, label="descend")
        if precise:
            self.go(g[:2], z, r_g, 1.0, hold=8, label="settle over shank")
        self.go(g[:2], z, r_g, 0.0, hold=30 if alternate else 15, label="close")
        self.go(g[:2], max(z, TABLE_Z) + 0.18, r_g, 0.0, label="lift")
        return not precise or env.part_pose(name)[0][2] > 0.10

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
        seat_pos, seat_quat = env.seated_pose(goal)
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
        high = TABLE_Z + 0.32
        offset = palm_now[2] - pos_now[2]
        self.go(seat_pos[:2], high, r_c, 0.0, label="carry")
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.03, r_c, 0.0, vmax=0.2, label="lower")
        self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def place_hex(self, name, goal):
        env = self.env
        seat_pos, seat_quat = env.seated_pose(goal)
        r_seat = np.zeros(9)
        mujoco.mju_quat2Mat(r_seat, seat_quat)
        n_body = self.nut_flat_normal_body(name)
        pos_now, rot_now = env.part_pose(name)
        n_now, n_seat = rot_now @ n_body, r_seat.reshape(3, 3) @ n_body
        dyaw = wrap(math.atan2(n_seat[1], n_seat[0]) - math.atan2(n_now[1], n_now[0]), math.pi / 3)
        palm_now, r_now = self.palm()
        r_c = rz(dyaw) @ r_now
        offset = palm_now[2] - pos_now[2]
        high = TABLE_Z + 0.32
        self.go(seat_pos[:2], high, r_c, 0.0, label="carry")
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.04, r_c, 0.0, vmax=0.2, label="above pocket")
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.004, r_c, 0.0, vmax=0.05, tol=0.004, label="lower")
        self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def lying(self, name) -> bool:
        return bool(self.env._lying(name))

    def lifted(self, name):
        part_pos = self.env.part_pose(name)[0]
        return part_pos[2] > 0.10 and np.linalg.norm(part_pos - self.palm()[0]) < 0.21

    def seat_flat_bolt(self, name, goal):
        inserted = self.pick(name) and self.lifted(name) and self.insert_hole(name, goal, verify=True)
        if inserted and self.env._goal_ok(goal):
            return True
        if self.steps >= MAX_STEPS - 240:
            return inserted
        palm, rot = self.palm()
        self.go(palm[:2], max(palm[2], 0.22), rot, 1.0, max_steps=40, label="clear for bolt recovery")
        if not self.lying(name):
            return inserted
        retried = (self.pick(name, precise=True, alternate=True)
                   and self.lifted(name) and self.insert_hole(name, goal, verify=True))
        return inserted or retried

    def insert_hole(self, name, goal, verify=False):
        """A bolt grasped across its shank (lying) is turned tip-down by rotating the gripper 90 degrees about
        the finger axis, moved over its hole, lowered into the chamfer and released so the head seats on top."""
        env = self.env
        seat = env.seats[goal.seat]
        palm0, r0 = self.palm()
        bp = env.bolt_points(name)
        u = bp["tip"] - bp["head"]
        u /= np.linalg.norm(u)
        c = r0 @ self.c_loc                                   # finger closing axis (world)
        gp0 = 0.5 * (bp["under_head"] + bp["tip"])            # grasp point ~ shank middle
        g_local = r0.T @ (gp0 - palm0)                        # grasp point in the palm frame
        part_local = r0.T @ (bp["centre"] - palm0)
        theta = math.pi / 2 if float(np.cross(c, u) @ UP) < 0 else -math.pi / 2

        def retained():
            palm, rot = self.palm()
            error = env.part_pose(name)[0] - (palm + rot @ part_local)
            return np.linalg.norm(error) < 0.025

        # 1. rotate about the grasp point (held fixed in space) in small increments
        for i in range(1, 9):
            r_i = axis_rotation(c, theta * i / 8) @ r0
            p_i = gp0 - r_i @ g_local
            self.go(p_i[:2], p_i[2], r_i, 0.0, vmax=0.25, tol=0.012, max_steps=40, label=f"tilt {i}/8")
            if verify and not retained():
                return False
        r_v = axis_rotation(c, theta) @ r0
        # where the tip hangs below the grasp point now
        tip_below = float(np.linalg.norm(bp["tip"] - gp0))   # tip hangs this far below the grasp point
        hole = np.array([seat.xy[0], seat.xy[1]])
        # 2. over the hole, tip 3 cm above the mouth
        gp_hi = np.array([hole[0], hole[1], seat.top_z + tip_below + 0.03])
        p = gp_hi - r_v @ g_local
        self.go(p[:2], p[2], r_v, 0.0, vmax=0.2, tol=0.004, label="over hole")
        if verify and not retained():
            return False
        correction = np.zeros(2)
        if verify and np.linalg.norm(hole - env.bolt_points(name)["tip"][:2]) > seat.radius:
            for _ in range(2):
                error = hole - env.bolt_points(name)["tip"][:2]
                if np.linalg.norm(error) < 0.003:
                    break
                xy = self.palm()[0][:2] + error
                self.go(xy, self.palm()[0][2], r_v, 0.0, vmax=0.12, tol=0.002,
                        max_steps=35, label="centre retained bolt")
                correction = xy - p[:2]
                if not retained():
                    return False
        # 3. lower until the tip is 2 cm inside the mouth (stall detection accepts contact with the chamfer)
        gp_lo = np.array([hole[0], hole[1], seat.top_z + tip_below - 0.02])
        p = gp_lo - r_v @ g_local
        p[:2] += correction
        self.go(p[:2], p[2], r_v, 0.0, vmax=0.05, tol=0.003, label="insert")
        p_now = self.palm()[0]
        self.go(p_now[:2], p_now[2], r_v, 1.0, hold=15, label="release")
        back = p_now - 0.06 * (r_v[:, 2])                    # back off along the approach axis, then up
        self.go(back[:2], back[2], r_v, 1.0, vmax=0.15, label="back off")
        self.go(back[:2], back[2] + 0.10, r_v, 1.0, label="retreat")
        return True

    # ------------------------------------------------------------------ episode
    def run(self, seed):
        env = self.env
        self.seed = seed
        self.raw = env.reset(seed, {"profile": "public"})
        self.m, self.tip = env.model, env.tip
        self.ikd = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.q_tgt = env.target.copy()
        self.setp = self.fk(self.q_tgt)[0]
        self.steps, self.success, self.score = 0, False, 0.0
        self.trace = []
        self.skipped_goals = []
        self.end_reason = "plan_finished"
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.instruction = env.spec.instruction or ""
        # Reliable placements first (tray, hex pockets), hole insertions last.
        goals = sorted(env.task.goals, key=lambda g: env.seats[g.seat].kind == "hole_vertical" if g.seat in env.seats else False)
        try:
            for goal in goals:
                kind = env.seats[goal.seat].kind if goal.seat in env.seats else ""
                part = env._parts[goal.part].part
                _, rot = env.part_pose(goal.part)
                regrasp = False
                if kind == "hex_pocket" and part.shape == "nut" and abs(rot[2, 2]) < 0.9:
                    self.flatten_nut(goal.part)
                if part.shape == "bolt" and not self.lying(goal.part):
                    leaning = 0.25 < abs(rot[2, 0]) < 0.995
                    if kind == "hole_vertical" or (kind == "tray" and leaning):
                        if not self.lay_bolt_down(goal.part):
                            self.skipped_goals.append(goal.part)
                            continue
                        regrasp = kind == "hole_vertical"
                if goal.seat == "tray" and self.pick(goal.part):
                    self.place_tray(goal.part, goal)
                elif kind == "hex_pocket" and self.pick(goal.part):
                    if self.lifted(goal.part):
                        self.place_hex(goal.part, goal)
                    else:
                        self.skipped_goals.append(goal.part)
                elif kind == "hole_vertical" and self.lying(goal.part):
                    if regrasp:
                        if self.pick(goal.part, precise=True):
                            self.insert_hole(goal.part, goal)
                        else:
                            self.skipped_goals.append(goal.part)
                    elif not self.seat_flat_bolt(goal.part, goal):
                        self.skipped_goals.append(goal.part)
                else:
                    self.skipped_goals.append(goal.part)
                    continue
            p, r = self.palm()
            incomplete_fixture = any(env.seats[g.seat].kind == "hole_vertical" and not env._goal_ok(g)
                                     for g in goals if g.seat in env.seats)
            self.go(p[:2], p[2], r, 1.0, hold=30 if self.skipped_goals or incomplete_fixture else MAX_STEPS)
        except EpisodeDone:
            pass
        counted = env.last_eval.counted if env.last_eval is not None else 0
        self.outcome = "success" if self.success else "partial" if counted else "fail"
        return self.outcome


def parse_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--out", default="")
    ap.add_argument("--noise", type=float, default=0.0, help="executed-action noise, fraction of the joint step limit")
    ap.add_argument("--keep", default="success", choices=["success", "all"], help="which episodes to save")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    ex = Expert(a.task, a.noise, record=bool(a.out), debug=a.debug)
    episodes = []
    stats: dict[str, int] = {}
    t0 = time.time()
    part, total = 0, 0

    def flush():
        """Write the buffered episodes as OUT_partNN.npz and free them (keeps memory bounded)."""
        nonlocal part, total
        if not episodes:
            return
        stem = a.out[:-4] if a.out.endswith(".npz") else a.out
        np.savez(f"{stem}_part{part:02d}.npz",
                 **{key: np.concatenate([ep[key] for ep in episodes]) for key in episodes[0]})
        total += sum(len(ep["acts"]) for ep in episodes)
        part += 1
        episodes.clear()

    for seed in parse_range(a.seeds):
        result = ex.run(seed)
        stats[result] = stats.get(result, 0) + 1
        met = getattr(ex.env.last_eval, "counted", "?") if ex.env.last_eval is not None else "?"
        print(f"{a.task} seed {seed:4d} {result:7s} steps {ex.steps:4d} score {ex.score:6.2f} met {met} | {ex.instruction}",
              flush=True)
        if a.out and (result == "success" or (a.keep == "all" and result == "partial")) and ex.trace:
            episodes.append(ex.episode_data())
            if len(episodes) >= 25:
                flush()
    flush()
    print(f"{a.task}: {stats} | samples {total} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
