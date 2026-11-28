"""Privileged scripted expert + demonstration recorder (runs in-process in the public engine).

Reads ground-truth part poses from the simulator, plans top-down grasps with damped-least-squares IK on the
palm site, and records exactly what the judged policy sees (three JPEG'd camera frames, downscaled),
proprio, the instruction, and the expert's clean joint-delta labels. With --noise, executed actions are
perturbed (DART-style) while labels stay clean, so the learned policy sees recovery behaviour.

Run inside the engine image (rc-engine:dev), which has rc_engine at /app:

    docker run --rm --gpus all -e MUJOCO_GL=egl -e PYTHONPATH=/app:/submission -v $REPO:/submission:ro -v $WORK:/work \
      --entrypoint python rc-engine:dev -m tools.expert --task bolt_to_tray --seeds 100-399 --out /work/x.npz

Not part of the policy: judging never imports this file.
"""
from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image

from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog

from policy.skills import MotionLimiter, branch_ik, palm_down_rotation, square_rgb, waypoint_action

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


def rotate(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


class Expert:
    motion = None
    audit_trace = False

    def __init__(self, task: str, noise: float, record: bool, debug: bool, *,
                 catalog=None, max_steps: int = MAX_STEPS, headless: bool = False,
                 render_width: int | None = None, square_frames: int = 0, safe_motion: bool = False,
                 audit_trace: bool = False):
        self.env = (builtin_catalog() if catalog is None else catalog).make(task)
        self.env.configure_episode("three_view", 1200, None)
        self.env.render = not headless and render_width is None
        self.render_width = render_width
        self.square_frames = square_frames
        self.max_steps = max_steps
        self.safe_motion = safe_motion
        self.audit_trace = audit_trace
        self.noise, self.record, self.debug = noise, record, debug

    def bind_model(self):
        self.m, self.tip = self.env.model, self.env.tip
        self.ikd = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        self.ikd.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.ikd)
        mujoco.mj_comPos(self.m, self.ikd)
        return self.ikd.site_xpos[self.tip].copy(), self.ikd.site_xmat[self.tip].reshape(3, 3).copy()

    def ik(self, q, p_des, r_des, iters=8):
        if self.motion is not None:
            def jacobian():
                mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
                return np.vstack([self.jacp[:, :6], self.jacr[:, :6]])

            return branch_ik(q, p_des, r_des, self.fk, jacobian, iters=iters)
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
        return palm_down_rotation(closing_world, r_ref, self.c_loc)

    def closing_world(self, r=None):
        return (self.palm()[1] if r is None else r) @ self.c_loc

    # ------------------------------------------------------------------ execution + recording
    @staticmethod
    def measured(raw):
        return np.concatenate([raw.joint_pos, [raw.gripper], raw.joint_vel, raw.ee_pos, raw.ee_quat])

    def frames(self, images):
        out = []
        for cam in CAMS:
            buf = io.BytesIO()
            Image.fromarray(images[cam]).save(buf, format="JPEG", quality=90, subsampling=0,
                                             optimize=False, progressive=False)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            img = square_rgb(img, self.square_frames) if self.square_frames else img.resize((IMG_W, IMG_H), Image.BILINEAR)
            out.append(np.asarray(img))
        return np.concatenate(out, axis=2)

    def step(self, dq, grip, noisy):
        raw = self.raw
        nominal = dq if self.motion is None else self.motion.step(self.q_tgt, dq, commit=False)
        if self.record:
            images = raw.images
            if self.render_width:
                width = self.render_width
                self.env.model.vis.quality.shadowsize = 512
                images = {cam.name: self.env._grab(self.env.data, cam.name,
                          (width, round(width * cam.height / cam.width))) for cam in self.env.spec.cameras}
            self.buf_img.append(self.frames(images))
            self.buf_prop.append(np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32))
            self.buf_act.append(np.concatenate([nominal, [grip]]).astype(np.float32))
        exe = dq
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
        if self.motion is not None:
            exe = self.motion.step(self.q_tgt, exe)
        if not (self.record or self.audit_trace):
            self.advance(exe, grip)
            return
        clean = np.r_[nominal, grip].astype(np.float32)
        submitted = np.array([*map(float, exe), float(grip)])
        pre = self.measured(raw)
        target = self.q_tgt.copy()
        step = self.steps
        try:
            self.advance(exe, grip)
        finally:
            if self.steps == step + 1:
                post = self.measured(self.raw)
                self.trace.append(dict(
                    acts=clean, submitted_actions=submitted, pre_state=pre, post_state=post,
                    target_before=target, applied_target_delta=self.q_tgt - target,
                    measured_joint_delta=post[:6] - pre[:6], protective_stop=bool(self.protective_stop),
                    state_hash=self.env.state_hash(), score=self.score,
                ))

    def advance(self, dq, grip):
        res = self.env.step(JointDelta(tuple(float(v) for v in dq), float(grip)))
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        self.success = bool(res.success)
        self.protective_stop = res.limits.get("protective_stop")
        if self.protective_stop:
            self.end_reason = "protective_stop"
        elif self.success:
            self.end_reason = "success_hold"
        elif res.done:
            self.end_reason = "engine_limit"
        elif self.steps >= self.max_steps:
            self.end_reason = "expert_step_limit"
        if res.done or self.success or self.steps >= self.max_steps:
            raise EpisodeDone

    def episode_data(self, *, include_images=True):
        n = len(self.trace)
        if not n:
            return {}
        data = {key: np.stack([row[key] for row in self.trace]) for key in self.trace[0]}
        data.update(
            props=data["pre_state"][:, :7].astype(np.float32), eps=np.full(n, self.seed),
            instr=np.full(n, self.instruction), task=np.full(n, self.env.spec.task_id),
            seed=np.full(n, self.seed), noise=np.full(n, self.noise), step=np.arange(n),
            terminal=np.arange(n) == n - 1, outcome=np.full(n, self.outcome),
            end_reason=np.full(n, self.end_reason),
            stop_limit=np.full(n, (self.protective_stop or {}).get("limit", "")),
        )
        if include_images and self.buf_img:
            data["imgs"] = np.stack(self.buf_img)
        return data

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010, max_steps=180, label="", *, transit=False):
        """Move the palm site to (xy, z) with orientation r_des; or hold still for `hold` steps."""
        wp = np.array([xy[0], xy[1], z])
        still, done, n = 0, 0, 0
        last = self.palm()[0]
        while True:
            dq, self.setp, at_setp = waypoint_action(
                self.ik, self.q_tgt, self.setp, wp, r_des, vmax, 0.9 * MAXD)
            self.step(dq, grip, noisy=transit and hold == 0)
            n += 1
            pos = self.palm()[0]
            still = still + 1 if np.linalg.norm(pos - last) < 0.0004 else 0
            last = pos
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
    def pick(self, name, *, flatten_nut=True, near_head=False):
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
                g = (0.8 * bp["under_head"] + 0.2 * bp["tip"] if near_head
                     else 0.5 * (bp["under_head"] + bp["tip"]))
                r_g = self.r_closing(np.cross(UP, u), r_now)
                z = TABLE_Z + pad + (0.012 if part.diameter <= 0.016 else 0.004)
                kind = "lying"
            elif u[2] > 0:
                g = bp["under_head"] + (0.2 if near_head else 0.45) * (bp["tip"] - bp["under_head"])
                horiz = u.copy()
                horiz[2] = 0.0
                closing = np.cross(UP, horiz) if np.linalg.norm(horiz) > 0.05 else self.closing_world()
                r_g = self.r_closing(closing, r_now)
                z = max(TABLE_Z + pad + 0.003, g[2] + pad - 0.007)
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
                return flatten_nut and self.flatten_nut(name, pos, rot) and self.pick(name, flatten_nut=False)
            g, kind = pos, "flat"
            closing = rot @ self.nut_flat_normal_body(name)
            # choose among the three flat pairs the one closest to the current gripper yaw
            cands = [rz(k * math.pi / 3) @ closing for k in range(3)]
            cw = self.closing_world()
            closing = max(cands, key=lambda c: abs(float(c @ cw)))
            r_g = self.r_closing(closing, r_now)
            top = pos[2] + 0.5 * part.thickness
            z = top - 0.010 + pad
        self.go(g[:2], z + 0.10, r_g, 1.0, label=f"hover {kind}", transit=True)
        self.go(g[:2], z, r_g, 1.0, vmax=0.15, label="descend")
        self.go(g[:2], z, r_g, 0.0, hold=15, label="close")
        self.go(g[:2], max(z, TABLE_Z) + 0.17, r_g, 0.0, label="lift", transit=True)
        return env.part_pose(name)[0][2] > pos[2] + 0.035

    def flatten_nut(self, name, pos, rot):
        axis = rot[:, 2].copy()
        axis[2] = 0
        axis /= np.linalg.norm(axis)
        part = self.env.task.part(name).part
        r = self.r_closing(axis, self.palm()[1])
        z = pos[2] + 0.5 * part.across_flats + self.pad_tip - 0.012
        self.go(pos[:2], z + 0.09, r, 1.0, label="hover nut edge", transit=True)
        self.go(pos[:2], z, r, 1.0, vmax=0.12, label="descend to edge")
        self.go(pos[:2], z, r, 0.0, hold=15, label="close on edge")
        self.go(pos[:2], z + 0.15, r, 0.0, label="lift nut", transit=True)
        anchor, lifted_rot = self.env.part_pose(name)
        if anchor[2] < pos[2] + 0.035:
            return False
        lift, lift_rot = self.palm()
        normal = lifted_rot[:, 2]
        if normal[2] < 0:
            normal = -normal
        self.rotate_grasp(anchor, normal, UP, "turn nut flat")
        self.move_part(name, np.array([*anchor[:2], 0.065]), speed=0.16)
        palm, r = self.palm()
        self.go(palm[:2], palm[2], r, 1.0, hold=25, label="release flat nut")
        self.go(palm[:2], palm[2] + 0.12, r, 1.0, label="retreat")
        self.go(lift[:2], lift[2], lift_rot, 1.0, label="reorient above nut", transit=True)
        return abs(self.env.part_pose(name)[1][2, 2]) >= 0.9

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
        self.go(seat_pos[:2], high, r_c, 0.0, label="carry", transit=True)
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
        self.go(seat_pos[:2], high, r_c, 0.0, label="carry", transit=True)
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.04, r_c, 0.0, vmax=0.2, label="above pocket")
        self.go(seat_pos[:2], seat_pos[2] + offset + 0.004, r_c, 0.0, vmax=0.05, tol=0.004, label="lower")
        self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def align_bolt(self, name, direction):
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

    def move_part(self, name, pos, *, speed=0.1, hold=0, transit=False):
        palm, r = self.palm()
        p = palm + pos - self.env.part_pose(name)[0]
        self.go(p[:2], p[2], r, 0.0, vmax=speed, tol=0.0015, hold=hold, label="position part", transit=transit)

    def release(self):
        palm, r = self.palm()
        self.go(palm[:2], palm[2], r, 1.0, hold=15, label="release")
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
            turn = rz(angle)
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
            turn = rz(angle * i / count)
            p = anchor + turn @ (palm - anchor)
            self.go(p[:2], p[2], turn @ r, 0.0, vmax=0.20, tol=0.006, max_steps=25, label="turn grasp")

    def approach_washer_bore(self, name, target, above):
        anchor = self.env.part_pose(name)[0]
        palm, r = self.palm()
        lo, hi = self.m.jnt_range[:6].T
        start = anchor.copy()
        start[2] = max(anchor[2], above[2])
        ranked = []
        for angle in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            q = self.q_tgt
            score = 0.03 * abs(angle)
            offset = palm - anchor
            count = max(1, math.ceil(abs(angle) / 0.15), math.ceil(np.linalg.norm(above - start) / 0.03))
            waypoints = [(start + f * (above - start) + rz(angle * f) @ offset, rz(angle * f) @ r)
                         for f in np.linspace(0, 1, count + 1)]
            for p, orient in (*waypoints, (target + rz(angle) @ offset, rz(angle) @ r)):
                q = self.ik(q, p, orient, iters=20)
                actual, frame = self.fk(q)
                score += (20 * np.linalg.norm(actual - p) + np.linalg.norm(frame - orient)
                          + 4 * np.linalg.norm(q - np.clip(q, lo, hi)))
            ranked.append((score, waypoints))
        _, waypoints = min(ranked, key=lambda candidate: candidate[0])
        for p, orient in waypoints:
            self.go(p[:2], p[2], orient, 0.0, vmax=0.20, tol=0.003, max_steps=24, label="approach bore",
                    transit=True)

    def place_washer(self, name, goal):
        env = self.env
        target, _ = env.seated_pose(goal)
        above = target.copy()
        above[2] = env.bolt_points(goal.on)["tip"][2] + 0.025 if goal.on else target[2] + 0.06
        self.move_part(name, above, speed=0.22, transit=True)
        self.move_part(name, above, speed=0.12, hold=8)
        if goal.on:
            engage = target.copy()
            engage[2] = above[2] - 0.042
            self.move_part(name, engage, speed=0.035)
        self.move_part(name, target + 0.0005 * UP, speed=0.035, hold=60)
        self.release()

    def place_vertical_bolt(self, name, goal):
        env = self.env
        standing = goal.pose == "standing"
        self.align_bolt(name, UP if standing else DOWN)
        self.align_bolt(name, UP if standing else DOWN)
        slot, slots = env._tray_slots().get(name, (0, 1))
        target, _ = env.seated_pose(goal, slot, slots)
        above = target + (0.08 if standing else env.task.part(name).part.length + 0.025) * UP
        if goal.on:
            self.approach_washer_bore(name, target, above)
        elif standing:
            self.orient_for_descent(name, target, above)
        if standing:
            current = env.part_pose(name)[0]
            transit = max(current[2], above[2], 0.24)
            self.move_part(name, np.array([current[0], current[1], transit]), speed=0.22, transit=True)
            self.move_part(name, np.array([above[0], above[1], transit]), speed=0.20, transit=True)
        self.move_part(name, above, speed=0.15 if standing else 0.22, transit=not (standing or goal.on))
        self.move_part(name, above, speed=0.11, hold=8)
        if not standing:
            self.move_part(name, target + (env.task.part(name).part.length - 0.014) * UP, speed=0.045)
        self.move_part(name, target + 0.001 * UP, speed=0.04, hold=65)
        self.release()

    # ------------------------------------------------------------------ episode
    def place(self, name, goal, kind):
        if goal.pose == "standing":
            self.place_vertical_bolt(name, goal)
        elif goal.seat == "tray":
            self.place_tray(name, goal)
        elif kind == "hex_pocket":
            self.place_hex(name, goal)
        elif self.env.task.part(name).part.shape == "washer":
            self.place_washer(name, goal)
        else:
            self.place_vertical_bolt(name, goal)

    def run(self, seed):
        env = self.env
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.raw = env.reset(seed, {"profile": "public"})
        self.motion = MotionLimiter() if self.safe_motion else None
        self.protective_stop = None
        self.bind_model()
        self.q_tgt = env.target.copy()
        self.setp = self.fk(self.q_tgt)[0]
        self.steps, self.success, self.score = 0, False, 0.0
        self.buf_img, self.buf_prop, self.buf_act = [], [], []
        self.trace = []
        self.end_reason = "plan_finished"
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.instruction = env.spec.instruction or ""
        goals = env.task.goals
        if not env.task.ordered and not any(goal.on for goal in goals):
            goals = sorted(goals, key=lambda g: g.seat in env.seats and env.seats[g.seat].kind == "hole_vertical")
        try:
            for goal in goals:
                name = goal.part
                kind = env.seats[goal.seat].kind if goal.seat else ""
                part = env.task.part(name).part
                near_head = kind == "hole_vertical" and part.shape == "bolt" and part.length <= 0.05
                for _ in range(2):
                    if env._goal_ok(goal):
                        break
                    if not self.pick(name, near_head=near_head):
                        continue
                    self.place(name, goal, kind)
                if env.task.ordered and not env._goal_ok(goal):
                    break
            p, r = self.palm()
            self.go(p[:2], p[2], r, 1.0, hold=40, max_steps=40)
        except EpisodeDone:
            pass
        self.outcome = ("stop" if self.protective_stop else "success" if self.success
                        else "partial" if getattr(env.last_eval, "counted", 0) else "fail")
        return "success" if self.success else "fail"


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
    ap.add_argument("--goal-views", action="store_true", help="record one goal-image triplet per retained episode")
    ap.add_argument("--task-packs", type=Path)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--render-width", type=int, choices=(192, 224, 320, 640))
    ap.add_argument("--square-frames", type=int, choices=(224,), default=0)
    ap.add_argument("--safe-motion", action="store_true")
    a = ap.parse_args()
    if a.render_width and (not a.out or a.keep != "success"):
        ap.error("--render-width requires --out and --keep success")
    catalog = builtin_catalog()
    if a.task_packs:
        from rc_engine.packs import load_packs

        load_packs(a.task_packs, catalog)
    ex = Expert(a.task, a.noise, record=bool(a.out), debug=a.debug, catalog=catalog,
                max_steps=a.max_steps, headless=not a.out, render_width=a.render_width, square_frames=a.square_frames,
                safe_motion=a.safe_motion)
    imgs, props, acts, eps, instr, goals, goal_eps = [], [], [], [], [], [], []
    audit_rows = {}
    stats: dict[str, int] = {}
    t0 = time.time()
    part, total = 0, 0

    def flush():
        """Write the buffered episodes as OUT_partNN.npz and free them (keeps memory bounded)."""
        nonlocal part, total
        if not (a.out and acts):
            return
        stem = a.out[:-4] if a.out.endswith(".npz") else a.out
        goal_data = dict(goals=np.stack(goals), goal_eps=np.array(goal_eps)) if a.goal_views else {}
        np.savez(f"{stem}_part{part:02d}.npz", imgs=np.stack(imgs), props=np.stack(props), acts=np.stack(acts),
                 eps=np.array(eps), instr=np.array(instr), **goal_data,
                 **{key: np.concatenate(rows) for key, rows in audit_rows.items()})
        total += len(acts)
        part += 1
        for buf in (imgs, props, acts, eps, instr, goals, goal_eps):
            buf.clear()
        audit_rows.clear()

    for seed in parse_range(a.seeds):
        if a.render_width:
            ex.record = False
            result = ex.run(seed)
            if result == "success":
                ex.record = True
                if ex.run(seed) != result:
                    raise RuntimeError(f"rendered replay diverged for {a.task} seed {seed}")
        else:
            result = ex.run(seed)
        if ex.protective_stop:
            result = "stop"
        stats[result] = stats.get(result, 0) + 1
        met = getattr(ex.env.last_eval, "counted", "?") if ex.env.last_eval is not None else "?"
        print(f"{a.task} seed {seed:4d} {result:7s} steps {ex.steps:4d} score {ex.score:6.2f} met {met} | {ex.instruction}",
              flush=True)
        partial = isinstance(met, int) and met > 0
        if a.out and (result == "success" or (a.keep == "all" and partial)) and ex.buf_act:
            k = seed
            imgs += ex.buf_img
            props += ex.buf_prop
            acts += ex.buf_act
            eps += [k] * len(ex.buf_act)
            instr += [ex.instruction] * len(ex.buf_act)
            for key, values in ex.episode_data(include_images=False).items():
                if key not in {"imgs", "props", "acts", "eps", "instr"}:
                    audit_rows.setdefault(key, []).append(values)
            if a.goal_views:
                goals.append(ex.frames(ex.env.spec.episode_goal.frames()))
                goal_eps.append(k)
            if len(set(eps)) >= 10:
                flush()
    flush()
    print(f"{a.task}: {stats} | samples {total} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
