"""Generator-based manipulation skills shared by the privileged expert and policy."""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Protocol, Sequence

import mujoco
import numpy as np

DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
TABLE_Z = 0.0
MAXD = np.full(6, 0.05)


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def rotate(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


@dataclass
class StepFeedback:
    measured_q: np.ndarray
    contact: bool | None = None
    stalled: bool = False
    done: bool = False


@dataclass
class PartGeometry:
    shape: str
    diameter: float = 0.0
    length: float = 0.0
    thickness: float = 0.0
    across_flats: float = 0.0


class WorldModel(Protocol):
    seats: Mapping[str, Any]
    fixture_pose: Any
    task: Any
    model: Any
    data: Any
    tip: int

    def part_pose(self, name: str): ...
    def bolt_points(self, name: str): ...
    def seat_pose(self, goal: Any, slot: int = 0, slots: int = 1): ...
    def seated_pose(self, goal: Any, slot: int = 0, slots: int = 1): ...
    def part_geometry(self, name: str) -> Any: ...


class Executor(Protocol):
    @property
    def target_q(self) -> np.ndarray: ...
    @property
    def measured_q(self) -> np.ndarray: ...
    def send(self, dq: np.ndarray, grip: float, *, noisy: bool = False): ...


class PrivilegedWorld:
    """World-model adapter over the in-process engine environment."""

    def __init__(self, env):
        self.env = env
        self.model, self.data, self.tip = env.model, env.data, env.tip
        self.seats = env.seats

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def fixture_pose(self):
        value = self.env.fixture_pose
        return value() if callable(value) else value

    def part_pose(self, name):
        return self.env.part_pose(name)

    def bolt_points(self, name):
        return self.env.bolt_points(name)

    def seat_pose(self, goal, slot=0, slots=1):
        return self.env.seated_pose(goal, slot, slots)

    def seated_pose(self, goal, slot=0, slots=1):
        return self.seat_pose(goal, slot, slots)

    def part_geometry(self, name):
        return self.env.task.part(name).part

    def goal_ok(self, goal):
        return self.env._goal_ok(goal)

    def palm(self):
        d = self.env.data
        return d.site_xpos[self.tip].copy(), d.site_xmat[self.tip].reshape(3, 3).copy()


class PerceivedWorld:
    """World model populated only from policy-side perception and static geometry."""

    def __init__(
        self,
        *,
        part_poses: Mapping[str, Any],
        bolts: Mapping[str, Any],
        goals: Sequence[Any],
        seats: Mapping[str, Any],
        fixture_pose: Any,
        part_geometries: Mapping[str, Any],
        model,
        data,
        tip: int,
        joint_pos,
        instruction: str = "",
        ordered: bool = False,
        seat_poses: Mapping[str, Any] | None = None,
        goal_poses: Mapping[str, Any] | None = None,
        nut_flat_normals: Mapping[str, Any] | None = None,
        goal_check=None,
    ):
        self._part_poses = dict(part_poses)
        self._bolts = dict(bolts)
        self.seats = dict(seats)
        self.fixture_pose = fixture_pose
        self.part_geometries = dict(part_geometries)
        self.model, self.data, self.tip = model, data, int(tip)
        self.measured_q = np.asarray(joint_pos, dtype=float).copy()
        self.target = self.measured_q.copy()
        self._seat_poses = dict(seat_poses or {})
        self._goal_poses = dict(goal_poses or {})
        self._nut_flat_normals = dict(nut_flat_normals or {})
        self.nut_flat_normals = self._nut_flat_normals
        self._goal_check = goal_check
        self.task = SimpleNamespace(goals=list(goals), ordered=bool(ordered), part=self._task_part)
        self.spec = SimpleNamespace(instruction=instruction)

    def set_joint_state(self, joint_pos):
        self.measured_q = np.asarray(joint_pos, dtype=float).copy()
        self.data.qpos[:6] = self.measured_q
        mujoco.mj_forward(self.model, self.data)

    def _task_part(self, name):
        return SimpleNamespace(part=self.part_geometry(name))

    def part_geometry(self, name):
        geometry = self.part_geometries[name]
        if isinstance(geometry, PartGeometry):
            return geometry
        return PartGeometry(
            shape=str(geometry["shape"]),
            diameter=float(geometry.get("diameter", 0.0)),
            length=float(geometry.get("length", 0.0)),
            thickness=float(geometry.get("thickness", 0.0)),
            across_flats=float(geometry.get("across_flats", 0.0)),
        )

    def part_pose(self, name):
        pose = self._part_poses[name]
        if isinstance(pose, Mapping):
            return np.asarray(pose["position"], dtype=float), np.asarray(pose["rotation"], dtype=float)
        return np.asarray(pose[0], dtype=float), np.asarray(pose[1], dtype=float)

    def bolt_points(self, name):
        return self._bolts[name]

    def seat_pose(self, goal, slot=0, slots=1):
        name = goal.get("part") if isinstance(goal, Mapping) else getattr(goal, "part", None)
        if name in self._goal_poses:
            pose = self._goal_poses[name]
            if callable(pose):
                return pose(goal, slot, slots)
            return np.asarray(pose[0], dtype=float), np.asarray(pose[1], dtype=float)
        key = goal.get("seat") if isinstance(goal, Mapping) else getattr(goal, "seat", None)
        pose = self._seat_poses.get(key)
        if pose is None:
            pose = self._seat_poses[key or "tray"]
        if callable(pose):
            return pose(goal, slot, slots)
        return np.asarray(pose[0], dtype=float), np.asarray(pose[1], dtype=float)

    def seated_pose(self, goal, slot=0, slots=1):
        return self.seat_pose(goal, slot, slots)

    def goal_ok(self, goal):
        return bool(self._goal_check(goal)) if self._goal_check else False

    def _goal_ok(self, goal):
        return self.goal_ok(goal)

    def _tray_slots(self):
        return {}

    def nut_flat_normal_body(self, name):
        return np.asarray(self._nut_flat_normals.get(name, [1.0, 0.0, 0.0]), dtype=float)

    def palm(self):
        mujoco.mj_forward(self.model, self.data)
        return (self.data.site_xpos[self.tip].copy(),
                self.data.site_xmat[self.tip].reshape(3, 3).copy())


def _send(controller, dq, grip, *, noisy=False):
    result = controller.executor.send(dq, grip, noisy=noisy)
    if hasattr(result, "__next__"):
        feedback = yield from result
    else:
        feedback = result
    controller.done = bool(feedback.done)
    return feedback


class SkillController:
    def __init__(self, world: WorldModel, executor: Executor, *, debug: bool = False):
        self.env, self.executor, self.debug = world, executor, debug
        self.m, self.tip = world.model, world.tip
        self.ikd = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.done = False
        self.active_part = None
        self.setp = self.fk(self.executor.target_q)[0]
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()

    def fk(self, q):
        self.ikd.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.ikd)
        mujoco.mj_comPos(self.m, self.ikd)
        return (self.ikd.site_xpos[self.tip].copy(),
                self.ikd.site_xmat[self.tip].reshape(3, 3).copy())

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
        return self.env.palm()

    def pad_tip_offset(self) -> float:
        m, d = self.m, self.env.data
        r_site, p_site = self.palm()[1], self.palm()[0]
        best = 0.0
        for g in range(m.ngeom):
            if "follower" in m.body(m.geom_bodyid[g]).name and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                r_g = r_site.T @ d.geom_xmat[g].reshape(3, 3)
                rel_z = (r_site.T @ (d.geom_xpos[g] - p_site))[2]
                best = max(best, rel_z + float(np.abs(r_g[2, :]) @ m.geom_size[g]))
        return best if best > 0.0 else 0.114

    def closing_axis_local(self) -> np.ndarray:
        m, d = self.m, self.env.data
        pads = [i for i in range(m.nbody) if "pad" in m.body(i).name.lower()][:2]
        v = self.palm()[1].T @ (d.xpos[pads[0]] - d.xpos[pads[1]])
        v[2] = 0.0
        return v / np.linalg.norm(v)

    def r_closing(self, closing_world, r_ref):
        """Palm orientation pointing down with the fingers closing along `closing_world`."""
        cw = np.array(closing_world, float)
        cw[2] = 0.0
        cw /= np.linalg.norm(cw)
        best = None
        for sign in (1.0, -1.0):
            c = sign * cw
            w = np.column_stack([c, np.cross(DOWN, c), DOWN])
            loc = np.column_stack([self.c_loc, np.cross(UP, self.c_loc), UP])
            r = w @ loc.T
            ang = math.acos(max(-1.0, min(1.0, (np.trace(r_ref.T @ r) - 1) / 2)))
            if best is None or ang < best[0]:
                best = (ang, r)
        return best[1]

    def closing_world(self, r=None):
        return (self.palm()[1] if r is None else r) @ self.c_loc

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010,
           max_steps=180, label="", *, transit=False):
        """Move the palm site to (xy, z) or hold still for `hold` steps."""
        wp = np.array([xy[0], xy[1], z])
        still, done, n, stalled_steps = 0, 0, 0, 0
        last = self.palm()[0]
        while not self.done:
            delta = wp - self.setp
            dist = float(np.linalg.norm(delta))
            vstep = vmax * 0.05
            self.setp = wp if dist <= vstep else self.setp + delta * (vstep / dist)
            dq = np.clip(self.ik(self.executor.target_q, self.setp, r_des) - self.executor.target_q,
                         -0.9 * MAXD, 0.9 * MAXD)
            feedback = yield from _send(self, dq, grip, noisy=transit and hold == 0)
            if feedback.done:
                return
            n += 1
            pos = self.palm()[0]
            still = still + 1 if np.linalg.norm(pos - last) < 0.0004 else 0
            last = pos
            at_setp = dist <= vstep
            if hold:
                if at_setp and np.linalg.norm(pos - wp) < tol:
                    done += 1
                    if done >= hold:
                        break
                else:
                    done = 0
                    if (getattr(self.executor, "stall_from_q", False)
                            and at_setp and feedback.stalled):
                        stalled_steps += 1
                        if stalled_steps >= 8:
                            return False
                    else:
                        stalled_steps = 0
            else:
                stalled = (feedback.stalled if getattr(self.executor, "stall_from_q", False)
                           else still >= 8)
                if at_setp and (np.linalg.norm(pos - wp) < tol or stalled):
                    done += 1
                    if done >= 3:
                        break
            if n >= max_steps:
                break
        if self.debug:
            print(f"    {label:14s} step {getattr(self.executor, 'steps', 0):4d} "
                  f"palm_err {np.linalg.norm(self.palm()[0] - wp):.3f} "
                  f"grip {getattr(self.executor, 'gripper', 0.0):.2f}", flush=True)
        return np.linalg.norm(self.palm()[0] - wp) < tol

    def grasp_target(self, name, *, near_head=False):
        part = self.env.part_geometry(name)
        pos, rot = self.env.part_pose(name)
        r_now = self.palm()[1]
        pad = self.pad_tip
        if part.shape == "bolt":
            bp = self.env.bolt_points(name)
            u = bp["tip"] - bp["head"]
            u /= np.linalg.norm(u)
            if abs(u[2]) < 0.25:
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
                return None
        elif part.shape == "washer":
            if abs(rot[2, 2]) < 0.9:
                return None
            g, kind = pos, "flat"
            r_g = r_now
            z = TABLE_Z + pad + 0.001
        else:
            if abs(rot[2, 2]) < 0.9:
                return None
            g, kind = pos, "flat"
            closing = rot @ self.nut_flat_normal_body(name)
            cands = [rz(k * math.pi / 3) @ closing for k in range(3)]
            cw = self.closing_world()
            closing = max(cands, key=lambda c: abs(float(c @ cw)))
            r_g = self.r_closing(closing, r_now)
            top = pos[2] + 0.5 * part.thickness
            z = top - 0.010 + pad
        return g, z, r_g, kind, pos

    def pick(self, name, *, flatten_nut=True, near_head=False):
        """Top-down grasp of `name`, followed by a lift."""
        if self.done:
            return False
        part = self.env.part_geometry(name)
        target = self.grasp_target(name, near_head=near_head)
        if target is None:
            pos, rot = self.env.part_pose(name)
            if part.shape == "nut":
                return (yield from self.flatten_nut(name, pos, rot)) and (
                    yield from self.pick(name, flatten_nut=False, near_head=near_head))
            return False
        g, z, r_g, kind, pos = target
        yield from self.go(g[:2], z + 0.10, r_g, 1.0, label=f"hover {kind}", transit=True)
        if getattr(self.executor, "reobserve_enabled", False):
            yield from self.reobserve(2, grip=1.0)
            refreshed = self.grasp_target(name, near_head=near_head)
            if refreshed is not None:
                g_new, z_new, r_new, kind, pos = refreshed
                if np.linalg.norm(g_new - g) > 0.005:
                    g, z, r_g = g_new, z_new, r_new
                    yield from self.go(g[:2], z + 0.10, r_g, 1.0, label="re-hover", transit=True)
                    yield from self.reobserve(1, grip=1.0)
                    refreshed = self.grasp_target(name, near_head=near_head)
                    if refreshed is not None:
                        g, z, r_g, kind, pos = refreshed
                else:
                    g, z, r_g = g_new, z_new, r_new
            if self.done:
                return False
        yield from self.go(g[:2], z, r_g, 1.0, vmax=0.15, label="descend")
        yield from self.go(g[:2], z, r_g, 0.0, hold=15, label="close")
        yield from self.go(g[:2], max(z, TABLE_Z) + 0.17, r_g, 0.0, label="lift", transit=True)
        if self.done:
            return False
        if getattr(self.executor, "reobserve_enabled", False):
            yield from self.reobserve(2, grip=0.0)
        return self.env.part_pose(name)[0][2] > pos[2] + 0.035

    def reobserve(self, frames=2, *, grip=1.0):
        if not getattr(self.executor, "reobserve_enabled", False):
            return
        self.executor.reobserving = True
        for _ in range(frames):
            yield from _send(self, np.zeros(6), grip)
        self.executor.reobserving = False

    def flatten_nut(self, name, pos, rot):
        axis = rot[:, 2].copy()
        axis[2] = 0
        axis /= np.linalg.norm(axis)
        part = self.env.part_geometry(name)
        r = self.r_closing(axis, self.palm()[1])
        z = pos[2] + 0.5 * part.across_flats + self.pad_tip - 0.012
        yield from self.go(pos[:2], z + 0.09, r, 1.0, label="hover nut edge", transit=True)
        yield from self.go(pos[:2], z, r, 1.0, vmax=0.12, label="descend to edge")
        yield from self.go(pos[:2], z, r, 0.0, hold=15, label="close on edge")
        yield from self.go(pos[:2], z + 0.15, r, 0.0, label="lift nut", transit=True)
        if self.done:
            return False
        anchor, lifted_rot = self.env.part_pose(name)
        if anchor[2] < pos[2] + 0.035:
            return False
        lift, lift_rot = self.palm()
        normal = lifted_rot[:, 2]
        if normal[2] < 0:
            normal = -normal
        yield from self.rotate_grasp(anchor, normal, UP, "turn nut flat")
        yield from self.move_part(name, np.array([*anchor[:2], 0.065]), speed=0.16)
        palm, r = self.palm()
        yield from self.go(palm[:2], palm[2], r, 1.0, hold=25, label="release flat nut")
        yield from self.go(palm[:2], palm[2] + 0.12, r, 1.0, label="retreat")
        yield from self.go(lift[:2], lift[2], lift_rot, 1.0, label="reorient above nut", transit=True)
        return abs(self.env.part_pose(name)[1][2, 2]) >= 0.9

    def nut_flat_normal_body(self, name) -> np.ndarray:
        if hasattr(self.env, "nut_flat_normal_body"):
            return self.env.nut_flat_normal_body(name)
        if hasattr(self.env, "nut_flat_normals"):
            return np.asarray(self.env.nut_flat_normals[name], dtype=float)
        if not hasattr(self.env, "part_body"):
            return np.array([1.0, 0.0, 0.0])
        m = self.m
        body = self.env.part_body[name]
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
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
        seat_pos, seat_quat = self.env.seat_pose(goal)
        r_seat = np.zeros(9)
        mujoco.mju_quat2Mat(r_seat, seat_quat)
        r_seat = r_seat.reshape(3, 3)
        part = self.env.part_geometry(name)
        palm_now, r_now = self.palm()
        pos_now = self.env.part_pose(name)[0]
        if part.shape == "bolt" and abs(self.env.bolt_points(name)["axis"][2]) < 0.5:
            r_c = self.r_closing(np.cross(UP, r_seat[:, 0]), r_now)
        else:
            r_c = r_now
        high = TABLE_Z + 0.32
        offset = palm_now[2] - pos_now[2]
        yield from self.go(seat_pos[:2], high, r_c, 0.0, label="carry", transit=True)
        if getattr(self.executor, "reobserve_enabled", False):
            yield from self.reobserve(2, grip=0.0)
            previous_xy = seat_pos[:2].copy()
            seat_pos, seat_quat = self.env.seat_pose(goal)
            if np.linalg.norm(seat_pos[:2] - previous_xy) > 0.005:
                yield from self.go(seat_pos[:2], seat_pos[2] + 0.10, r_c, 0.0,
                                   label="re-hover place", transit=True)
                yield from self.reobserve(1, grip=0.0)
                seat_pos, seat_quat = self.env.seat_pose(goal)
            offset = self.palm()[0][2] - self.env.part_pose(name)[0][2]
        lower_z = seat_pos[2] + offset + 0.03
        yield from self.go(seat_pos[:2], lower_z, r_c, 0.0, vmax=0.2, label="lower")
        if np.linalg.norm(self.palm()[0] - np.array([*seat_pos[:2], lower_z])) > 0.01:
            self.done = True
            return False
        yield from self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        yield from self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def place_hex(self, name, goal):
        seat_pos, seat_quat = self.env.seat_pose(goal)
        n_body = self.nut_flat_normal_body(name)

        def align_to_seat(quaternion):
            r_seat = np.zeros(9)
            mujoco.mju_quat2Mat(r_seat, quaternion)
            _, rot_now = self.env.part_pose(name)
            n_now = rot_now @ n_body
            n_seat = r_seat.reshape(3, 3) @ n_body
            dyaw = wrap(math.atan2(n_seat[1], n_seat[0])
                        - math.atan2(n_now[1], n_now[0]), math.pi / 3)
            return rz(dyaw) @ self.palm()[1]

        palm_now, _ = self.palm()
        r_c = align_to_seat(seat_quat)
        pos_now = self.env.part_pose(name)[0]
        offset = palm_now[2] - pos_now[2]
        high = TABLE_Z + 0.32
        yield from self.go(seat_pos[:2], high, r_c, 0.0, label="carry", transit=True)
        yield from self.go(seat_pos[:2], seat_pos[2] + offset + 0.04, r_c, 0.0, vmax=0.2,
                           label="above pocket")
        if getattr(self.executor, "reobserve_enabled", False):
            previous_xy = seat_pos[:2].copy()
            yield from self.reobserve(2, grip=0.0)
            seat_pos, seat_quat = self.env.seat_pose(goal)
            r_c = align_to_seat(seat_quat)
            if np.linalg.norm(seat_pos[:2] - previous_xy) > 0.003:
                yield from self.go(seat_pos[:2], seat_pos[2] + offset + 0.10, r_c, 0.0,
                                   label="re-hover pocket", transit=True)
                yield from self.reobserve(1, grip=0.0)
                seat_pos, seat_quat = self.env.seat_pose(goal)
                r_c = align_to_seat(seat_quat)
        yield from self.go(seat_pos[:2], seat_pos[2] + offset + 0.004, r_c, 0.0, vmax=0.05,
                           tol=0.004, label="lower")
        lower_target = np.array([seat_pos[0], seat_pos[1], seat_pos[2] + offset + 0.004])
        if np.linalg.norm(self.palm()[0] - lower_target) > 0.01:
            self.done = True
            return False
        yield from self.go(seat_pos[:2], self.palm()[0][2], r_c, 1.0, hold=12, label="release")
        yield from self.go(seat_pos[:2], high, r_c, 1.0, label="retreat")

    def align_bolt(self, name, direction):
        bolt = self.env.bolt_points(name)
        anchor = 0.5 * (bolt["under_head"] + bolt["tip"])
        yield from self.rotate_grasp(anchor, -bolt["axis"], direction, "tilt bolt")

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
            yield from self.go(p[:2], p[2], delta @ r, 0.0, tol=0.005, max_steps=32, label=label)

    def move_part(self, name, pos, *, speed=0.1, hold=0, transit=False):
        palm, r = self.palm()
        p = palm + pos - self.env.part_pose(name)[0]
        yield from self.go(p[:2], p[2], r, 0.0, vmax=speed, tol=0.0015, hold=hold,
                           label="position part", transit=transit)

    def release(self):
        palm, r = self.palm()
        yield from self.go(palm[:2], palm[2], r, 1.0, hold=15, label="release")
        back = palm - 0.045 * r[:, 2]
        yield from self.go(back[:2], back[2], r, 1.0, vmax=0.12, label="back off")
        yield from self.go(back[:2], back[2] + 0.12, r, 1.0, label="retreat")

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
            q = self.ik(self.executor.target_q, above + offset, orient, iters=35)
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
            yield from self.go(p[:2], p[2], turn @ r, 0.0, vmax=0.20, tol=0.006, max_steps=25,
                               label="turn grasp")

    def approach_washer_bore(self, name, target, above):
        anchor = self.env.part_pose(name)[0]
        palm, r = self.palm()
        lo, hi = self.m.jnt_range[:6].T
        start = anchor.copy()
        start[2] = max(anchor[2], above[2])
        ranked = []
        for angle in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            q = self.executor.target_q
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
            yield from self.go(p[:2], p[2], orient, 0.0, vmax=0.20, tol=0.003, max_steps=24,
                               label="approach bore", transit=True)

    def place_washer(self, name, goal):
        env = self.env
        target, _ = env.seat_pose(goal)
        above = target.copy()
        above[2] = env.bolt_points(goal.on)["tip"][2] + 0.025 if goal.on else target[2] + 0.06
        yield from self.move_part(name, above, speed=0.22, transit=True)
        yield from self.move_part(name, above, speed=0.12, hold=8)
        if getattr(self.executor, "reobserve_enabled", False):
            previous_xy = target[:2].copy()
            yield from self.reobserve(2, grip=0.0)
            target, _ = env.seat_pose(goal)
            above = target.copy()
            above[2] = env.bolt_points(goal.on)["tip"][2] + 0.025 if goal.on else target[2] + 0.06
            if np.linalg.norm(target[:2] - previous_xy) > 0.002:
                yield from self.move_part(name, above, speed=0.12, transit=True)
                yield from self.reobserve(1, grip=0.0)
                target, _ = env.seat_pose(goal)
                above = target.copy()
                above[2] = env.bolt_points(goal.on)["tip"][2] + 0.025 if goal.on else target[2] + 0.06
        if goal.on:
            engage = target.copy()
            engage[2] = above[2] - 0.042
            yield from self.move_part(name, engage, speed=0.035)
        part_target = target + 0.0005 * UP
        palm_now = self.palm()[0]
        part_now = env.part_pose(name)[0]
        palm_target = palm_now + part_target - part_now
        yield from self.move_part(name, part_target, speed=0.035, hold=60)
        if np.linalg.norm(self.palm()[0] - palm_target) > 0.01:
            self.done = True
            return False
        yield from self.release()

    def place_vertical_bolt(self, name, goal):
        env = self.env
        standing = goal.pose == "standing"
        yield from self.align_bolt(name, UP if standing else DOWN)
        yield from self.align_bolt(name, UP if standing else DOWN)
        slot, slots = env._tray_slots().get(name, (0, 1))
        target, _ = env.seat_pose(goal, slot, slots)
        above = target + (0.08 if standing else env.part_geometry(name).length + 0.025) * UP
        if goal.on:
            yield from self.approach_washer_bore(name, target, above)
        elif standing:
            yield from self.orient_for_descent(name, target, above)
        if standing:
            current = env.part_pose(name)[0]
            transit = max(current[2], above[2], 0.24)
            yield from self.move_part(name, np.array([current[0], current[1], transit]), speed=0.22,
                                      transit=True)
            yield from self.move_part(name, np.array([above[0], above[1], transit]), speed=0.20,
                                      transit=True)
        yield from self.move_part(name, above, speed=0.15 if standing else 0.22,
                                  transit=not (standing or goal.on))
        yield from self.move_part(name, above, speed=0.11, hold=8)
        if getattr(self.executor, "reobserve_enabled", False):
            previous_xy = target[:2].copy()
            yield from self.reobserve(2, grip=0.0)
            target, _ = env.seat_pose(goal, slot, slots)
            above = target + (0.08 if standing else env.part_geometry(name).length + 0.025) * UP
            if np.linalg.norm(target[:2] - previous_xy) > 0.002:
                yield from self.move_part(name, above, speed=0.12, transit=True)
                yield from self.reobserve(1, grip=0.0)
                target, _ = env.seat_pose(goal, slot, slots)
                above = target + (0.08 if standing else env.part_geometry(name).length + 0.025) * UP
        if not standing:
            yield from self.move_part(name, target + (env.part_geometry(name).length - 0.014) * UP,
                                      speed=0.045)
        part_target = target + 0.001 * UP
        palm_now = self.palm()[0]
        part_now = env.part_pose(name)[0]
        palm_target = palm_now + part_target - part_now
        yield from self.move_part(name, part_target, speed=0.04, hold=65)
        if np.linalg.norm(self.palm()[0] - palm_target) > 0.01:
            self.done = True
            return False
        yield from self.release()
        return True

    def place_goal(self, name, goal, kind):
        part = self.env.part_geometry(name)
        if part.shape == "bolt" and goal.pose == "standing":
            yield from self.place_vertical_bolt(name, goal)
        elif goal.seat == "tray":
            yield from self.place_tray(name, goal)
        elif kind == "hex_pocket":
            yield from self.place_hex(name, goal)
        elif part.shape == "nut":
            yield from self.place_hex(name, goal)
        elif part.shape == "washer":
            yield from self.place_washer(name, goal)
        else:
            yield from self.place_vertical_bolt(name, goal)

    def execute_goal(self, goal):
        if self.done:
            return
        name = goal.part
        self.active_part = name
        kind = self.env.seats[goal.seat].kind if goal.seat else ""
        for _ in range(2):
            if self.env.goal_ok(goal):
                break
            if not (yield from self.pick(name)):
                continue
            yield from self.place_goal(name, goal, kind)
            if self.done:
                return
        if self.env.task.ordered and not self.env.goal_ok(goal):
            return

    def execute(self, goals=None):
        goals = list(self.env.task.goals if goals is None else goals)
        if not self.env.task.ordered and not any(goal.on for goal in goals):
            goals = sorted(
                goals,
                key=lambda g: g.seat in self.env.seats and self.env.seats[g.seat].kind == "hole_vertical",
            )
        for goal in goals:
            if self.done:
                break
            yield from self.execute_goal(goal)
            if self.env.task.ordered and not self.env.goal_ok(goal):
                break
        if not self.done:
            p, r = self.palm()
            yield from self.go(p[:2], p[2], r, 1.0, hold=40, max_steps=40)
