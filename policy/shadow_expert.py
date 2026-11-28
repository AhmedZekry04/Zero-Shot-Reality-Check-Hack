"""Bridge the synchronous expert to measured-state policy actions."""
from dataclasses import dataclass, replace
import math
from queue import Empty, Queue
import re
from threading import Event, Thread
from types import SimpleNamespace

import mujoco
import numpy as np

from .camera_geometry import WRIST_MOUNT, WRIST_OFFSET
from .fixture_pose import seat_observations
from .instruction_parser import PartObservation, parse_instruction
from .pose_estimator import frame_triplet
from .scene_model import BORES, PARTS, POCKETS, WORLD_FROM_BASE, quaternion
from .scene_perception import PartPose
from .wrist_alignment import wrist_offset
from .skills import (DOWN, UP, EpisodeDone, Expert, ROBOT_HOME_Q, SAFETY_BOX_HI, arm_box_points, rotation_error,
                     safe_branch_ik, yaw)

MIN_CONFIDENCE = .50
SURVEY_CENTERS = ((.70, -.27), (.70, -.46))
SURVEY_HEIGHT = .35
HELD_SEARCH_RADIUS = .10
HELD_SLIP_DISTANCE = .035
BORE_FRONT_CLEARANCE = .025


class HeldPartDropped(Exception):
    pass


class BoreFrontClearanceLost(Exception):
    pass


@dataclass(frozen=True)
class Part:
    name: str
    shape: str
    length: float = 0.
    head_height: float = 0.
    across_flats: float = 0.
    thickness: float = 0.
    diameter: float = 0.

    @property
    def under_head_x(self):
        return (self.length - self.head_height) / 2

    @property
    def tip_x(self):
        return -(self.length + self.head_height) / 2

    @property
    def lying_radius(self):
        return (self.across_flats if self.shape == "bolt" else self.thickness) / 2

    @property
    def footprint(self):
        if self.shape == "bolt":
            return -self.tip_x
        if self.shape == "nut":
            return self.across_flats / np.sqrt(3)
        return self.diameter / 2

    @classmethod
    def from_sku(cls, sku):
        kind = sku.split("_", 1)[0]
        dims = PARTS[sku]
        if kind == "bolt":
            diameter, length, head, flats = dims
            return cls(sku, kind, length, head, flats, diameter=diameter)
        width, height = dims
        return cls(sku, kind, across_flats=width if kind == "nut" else 0.,
                   thickness=height, diameter=width)


def part_rotation(pose):
    if pose.rotation is not None and np.isfinite(pose.rotation).all():
        return pose.rotation
    shape = pose.part.kind
    axis = pose.axis
    if axis is None or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
        if shape == "bolt":
            return None
        part = Part.from_sku(pose.part.part_id)
        if abs(pose.part.position[2] + WORLD_FROM_BASE[2] - part.lying_radius) > .010:
            return None
        axis = UP
    axis = axis / np.linalg.norm(axis)
    if shape == "bolt":
        normal = UP if abs(axis[2]) < .90 else np.array([0., 1., 0.])
        tangent = np.cross(normal, axis)
        tangent /= np.linalg.norm(tangent)
        return np.column_stack((axis, tangent, np.cross(axis, tangent)))
    # A flat nut is symmetric through its midplane; RGB yaw gives a flat's direction.
    normal = -axis if axis[2] < 0 else axis
    flat = yaw(pose.yaw_rad or 0.)[:, 0]
    tangent = np.cross(normal, flat)
    if np.linalg.norm(tangent) < 1e-6:
        tangent = np.cross(normal, yaw(np.pi / 2) @ flat)
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((np.cross(tangent, normal), tangent, normal))


@dataclass(frozen=True)
class Goal:
    part: str
    seat: str
    on: str
    pose: str


class ShadowScene:
    task_id = None

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.tip = model.site("gripper/grasp_site").id
        self.part_body = {sku: model.body(sku).id for sku in PARTS}
        self._geom_part = {int(g): sku for sku, body in self.part_body.items()
                           for g in np.flatnonzero(model.geom_bodyid == body)}
        self._robot_geom = model.body_rootid[model.geom_bodyid] == model.body("base_link").id
        self._parts, self.poses = {}, {}
        self.measured_nut_yaw = set()
        self.seats = {}
        self.goals = ()
        self.ordered = False

    def update_arm(self, proprio):
        self.data.qpos[:6] = proprio["joint_pos"]
        self.data.qvel[:6] = proprio["joint_vel"]
        mujoco.mj_kinematics(self.model, self.data)

    def _set_body(self, body, position, rotation):
        mocap = self.model.body_mocapid[body]
        self.data.mocap_pos[mocap] = position
        self.data.mocap_quat[mocap] = quaternion(rotation)

    def set_pose(self, sku, position, rotation):
        self.poses[sku] = (np.asarray(position).copy(), np.asarray(rotation).copy())
        self._set_body(self.part_body[sku], position, rotation)

    def observe_fixture(self, pose, seats):
        x, y, angle = pose
        self.fixture = np.asarray(pose)
        self._set_body(self.model.body("fixture").id, [x, y, 0], yaw(angle))
        self.seats = {}
        for seat in seats:
            x, y, z = np.asarray(seat.position) + WORLD_FROM_BASE
            radius, floor = BORES.get(seat.seat_id, (0., 0., 0., z))[2:]
            if seat.seat_id in POCKETS:
                floor = POCKETS[seat.seat_id][3]
            self.seats[seat.seat_id] = SimpleNamespace(xy=(x, y), kind=seat.kind, top_z=z, floor_z=floor,
                                                       yaw=angle, radius=radius, chamfer=.008)

    @staticmethod
    def observation_rotation(item):
        sku = item.part.part_id
        if sku not in PARTS or item.probability < MIN_CONFIDENCE or not np.isfinite(item.part.position).all():
            return None
        return part_rotation(item)

    def observe_part(self, item):
        sku = item.part.part_id
        rotation = self.observation_rotation(item)
        if rotation is None:
            return False
        self._parts[sku] = SimpleNamespace(part=Part.from_sku(sku))
        self.set_pose(sku, item.part.position + WORLD_FROM_BASE, rotation)
        if item.part.kind == "nut":
            if ((item.yaw_rad is not None and np.isfinite(item.yaw_rad))
                    or (item.rotation is not None and np.isfinite(item.rotation).all())):
                self.measured_nut_yaw.add(sku)
            else:
                self.measured_nut_yaw.discard(sku)
        return True

    @property
    def task(self):
        return self

    def part(self, sku):
        return self._parts[sku]

    def part_pose(self, sku):
        return self.poses[sku]

    def _contact_parts(self):
        return ()

    def bolt_points(self, sku):
        p, r = self.part_pose(sku)
        part = self.part(sku).part
        axis = r[:, 0]
        return dict(head=p + axis * part.length / 2, under_head=p + axis * part.under_head_x,
                    tip=p + axis * part.tip_x, axis=axis, centre=p)

    def _tray_slots(self):
        parts = [goal.part for goal in self.goals if goal.seat == "tray"]
        return {sku: (i, len(parts)) for i, sku in enumerate(parts)}

    def seated_pose(self, goal, slot=0, slots=1):
        part = self.part(goal.part).part
        if not goal.seat:
            position = self.bolt_points(goal.on)["under_head"] + part.thickness / 2 * UP
            return position, quaternion(np.eye(3))
        seat = self.seats[goal.seat]
        xy, angle = np.array(seat.xy), seat.yaw
        if seat.kind == "hex_pocket":
            z = seat.floor_z + part.thickness / 2
            rotation = yaw(angle + np.pi / 6)
        elif seat.kind == "hole_vertical":
            if part.shape == "washer":
                z = seat.top_z + part.thickness / 2
                rotation = yaw(angle)
            else:
                sink = np.clip(seat.radius + seat.chamfer - part.across_flats / np.sqrt(3), 0., seat.chamfer)
                rest = seat.top_z + (self.part(goal.on).part.thickness if goal.on else -sink)
                z = rest - part.under_head_x
                rotation = np.column_stack((UP, [0, 1, 0], [-1, 0, 0]))
        else:
            xy += yaw(angle)[:2, 1] * (.222 * ((slot + .5) / slots - .5))
            standing = goal.pose == "standing"
            z = seat.floor_z + (-part.tip_x if standing else part.lying_radius)
            if standing:
                rotation = np.column_stack((DOWN, [0, 1, 0], [1, 0, 0]))
            else:
                rotation = yaw(angle + (np.pi / 2 if part.shape == "bolt" else 0))
        return np.r_[xy, z], quaternion(rotation)

    def _goal_ok(self, goal):
        if goal.part not in self.poses or goal.on and goal.on not in self.poses:
            return False
        p, r = self.part_pose(goal.part)
        target, _ = self.seated_pose(goal, *self._tray_slots().get(goal.part, (0, 1)))
        if goal.seat == "tray":
            seat = self.seats["tray"]
            local = yaw(seat.yaw)[:2, :2].T @ (p[:2] - seat.xy)
            aligned = r[2, 0] < -.9 if goal.pose == "standing" else (
                abs(r[2, 0]) < .2 if goal.part.startswith("bolt") else abs(r[2, 2]) > .9)
            return bool(np.all(abs(local) < [.0475, .111]) and abs(p[2] - target[2]) < .016 and aligned)
        if goal.part.startswith("bolt"):
            aligned = r[2, 0] > .94
        else:
            aligned = abs(r[2, 2]) > .94
        return bool(aligned and np.linalg.norm(p[:2] - target[:2]) < .008 and abs(p[2] - target[2]) < .014)


class ObservedExpert(Expert):
    def __init__(self, scene, perception, exchange):
        self.env = scene
        self.perception = perception
        self.exchange = exchange
        self.debug = False
        self.steps = 0
        self.active = None
        self.grasp = None
        self.measured_release = False
        self.release_goal = None
        self.bind_model()

    def ik(self, q, p_des, r_des, iters=8):
        def jacobian():
            mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
            return np.vstack((self.jacp[:, :6], self.jacr[:, :6]))

        return safe_branch_ik(q, p_des, r_des, self.fk, jacobian, path_start=self.env.data.qpos[:6],
                              iters=iters)

    def mirror(self, obs, target):
        self.obs, self.q_tgt = obs, np.asarray(target)
        self.raw = SimpleNamespace(gripper=float(obs["proprio"]["gripper"]))
        self.env.update_arm(obs["proprio"])
        if self.grasp is not None:
            palm, orient = self.palm()
            position, rotation = self.grasp
            self.env.set_pose(self.active, palm + orient @ position, orient @ rotation)
            mujoco.mj_kinematics(self.m, self.env.data)

    def step(self, dq, grip, noisy):
        if (self.phase == "approach bore" and
                arm_box_points(self.obs["proprio"]["joint_pos"])[:, 0].max() >= SAFETY_BOX_HI[0] - BORE_FRONT_CLEARANCE):
            raise BoreFrontClearanceLost
        if grip >= .5 and self.grasp is not None:
            self.grasp = None
            self.measured_release = False
        obs, target = self.exchange(dq, grip)
        self.steps += 1
        self.mirror(obs, target)

    def _wrist_down(self, xy, height, label):
        _, reference = self.palm()
        mount = yaw(np.pi / 2) @ WRIST_MOUNT
        rotation = max((yaw(angle) @ mount.T for angle in (0., np.pi)),
                       key=lambda r: np.trace(reference.T @ r))
        target = np.r_[xy, height] - rotation @ yaw(np.pi / 2) @ WRIST_OFFSET
        self.go(target[:2], target[2], rotation, 1., vmax=.20, tol=.012, rot_tol=.06,
                max_steps=90, label=label, transit=True)
        position, measured = self.palm()
        return np.linalg.norm(position - target) <= .018 and np.linalg.norm(rotation_error(rotation, measured)) <= .08

    def _survey_views(self, centers, label):
        views = []
        for center in centers:
            if self._wrist_down(center, SURVEY_HEIGHT, label):
                frames = frame_triplet(self.obs["images"], native_wrist=True)
                views.append((frames, self.obs["proprio"]["joint_pos"]))
        return views

    def _survey(self, current, end):
        return self.perception.survey(self._survey_views(SURVEY_CENTERS, "survey"), current, end)

    def _refine_fixture(self):
        if not self._wrist_down(self.env.fixture[:2], .40, "hover fixture"):
            return
        try:
            frames = frame_triplet(self.obs["images"], native_wrist=True)
            fixture = self.perception.refine_fixture(frames, self.obs["proprio"]["joint_pos"])
        except (OSError, KeyError, ValueError):
            return
        if fixture is not None and np.isfinite(fixture).all():
            self.env.observe_fixture(fixture, seat_observations(fixture))

    def _grasp_part(self, name, adjustment=0., *, near_head=False):
        if getattr(self.perception, "native_wrist", False) is True:
            position, _ = self.env.part_pose(name)
            if self._wrist_down(position[:2], max(.25, position[2] + .21), "hover refine"):
                self._refine(held=False)
            if self.env.part(name).part.shape == "washer":
                self.orient_for_pick()
        return super()._grasp_part(name, adjustment, near_head=near_head)

    def grasp_hover(self, name, xy, height, rotation, kind):
        super().grasp_hover(name, xy, height, rotation, kind)
        if getattr(self.perception, "native_wrist", False) is not True:
            return xy
        position, part_rotation = self.env.part_pose(name)
        camera = self.perception.rig(self.obs["proprio"]["joint_pos"])[1]
        offset = wrist_offset(self.m, name, position - WORLD_FROM_BASE, part_rotation,
                              camera, self.obs["images"]["wrist"])
        if offset is None or np.linalg.norm(offset) < .0015:
            return xy
        corrected = xy + offset
        self.go(corrected, height, rotation, 1., vmax=.10, tol=.004, rot_tol=.08,
                max_steps=20, label="align grasp")
        palm, orientation = self.palm()
        if (np.linalg.norm(palm - np.r_[corrected, height]) > .005
                or np.linalg.norm(rotation_error(rotation, orientation)) > .08):
            return None
        self.env.set_pose(name, position + np.r_[offset, 0.], part_rotation)
        return corrected

    def _resolve_part(self, sku, pending):
        if sku in self.env.poses:
            return True
        if sku not in pending:
            return False
        item = pending[sku]
        position = np.asarray(item.part.position) + WORLD_FROM_BASE
        if not self._wrist_down(position[:2], max(.25, position[2] + .21), "hover refine"):
            return False
        try:
            frames = frame_triplet(self.obs["images"], native_wrist=True)
            fit = self.perception.refine_part(frames, self.obs["proprio"]["joint_pos"], item)
        except (OSError, KeyError, ValueError):
            return False
        return self.env.observe_part(fit)

    def _refine(self, *, held, expected_position=None):
        if self.active is None or held and self.grasp is None:
            return False
        sku = self.active
        p, r = self.env.part_pose(sku)
        part = self.env.part(sku).part
        base = (p if expected_position is None else expected_position) - WORLD_FROM_BASE
        kind, size = sku.split("_", 1)
        length = int(round(part.length * 1000)) if part.length else None
        observation = PartObservation(sku, kind, int(size[1:].split("x")[0]), tuple(base), length)
        axis = r[:, 0 if kind == "bolt" else 2]
        yaw_known = kind != "nut" or sku in self.env.measured_nut_yaw
        guess = PartPose(observation, axis, math.atan2(r[1, 0], r[0, 0]) if yaw_known else None,
                         1., r if yaw_known else None)
        try:
            frames = frame_triplet(self.obs["images"], native_wrist=getattr(self.perception, "native_wrist", False))
            search = {"search_radius": HELD_SEARCH_RADIUS} if held else {}
            fit = self.perception.refine_part(frames, self.obs["proprio"]["joint_pos"], guess,
                                              expected_z=float(base[2]) if held else None, **search)
        except (OSError, KeyError, ValueError):
            return False
        if fit is guess:
            return False
        if held:
            displacement = np.linalg.norm(np.asarray(fit.part.position) - base)
            if displacement > HELD_SLIP_DISTANCE:
                self.grasp = None
                self.env.observe_part(fit)
                raise HeldPartDropped
            if displacement > .012:
                return False
        if not self.env.observe_part(fit):
            return False
        if held:
            new_p, new_r = self.env.part_pose(sku)
            palm, orient = self.palm()
            self.grasp = (orient.T @ (new_p - palm), orient.T @ new_r)
        return True

    def place(self, name, goal, kind):
        self.measured_release = False
        self.release_goal = goal
        try:
            return super().place(name, goal, kind)
        finally:
            self.release_goal = None

    def release(self, *, final=False):
        palm, orient = self.palm()
        self.go(palm[:2], palm[2], orient, 1., hold=15, label="release")
        back = palm - .045 * orient[:, 2]
        self.go(back[:2], back[2], orient, 1., vmax=.12, label="back off")
        self.go(back[:2], back[2] + .12, orient, 1., label="retreat")

    def _release_position(self, goal):
        return self.env.seated_pose(goal, *self.env._tray_slots().get(goal.part, (0, 1)))[0]

    def _confirm_release(self, goal):
        if self.grasp is not None:
            return False
        expected = self._release_position(goal)
        return (self._wrist_down(expected[:2], max(.35, expected[2] + .21), "hover release")
                and self._refine(held=False, expected_position=expected))

    def go(self, *args, label="", **kwargs):
        super().go(*args, label=label, **kwargs)
        if self.active is None:
            return
        if label == "close" and .035 < self.raw.gripper < .85:
            p, r = self.env.part_pose(self.active)
            palm, orient = self.palm()
            local = orient.T @ (p - palm)
            if abs(local[1]) < .036 and .058 < local[2] < .20 and abs(local[0]) < .075:
                self.grasp = (local, orient.T @ r)
        elif self.grasp is not None and label in {"lift", "carry", "over hole", "align bolt", "above pocket",
                                                   "above washer seat", "above bolt seat", "approach bore"}:
            self._refine(held=True)
        elif label in {"retreat", "retreat for regrasp", "release for regrasp"}:
            expected_position = None
            if label == "retreat" and self.release_goal is not None:
                expected_position = self._release_position(self.release_goal)
            self.measured_release = self._refine(held=False, expected_position=expected_position)

    def nut_top_z(self, name, pos, rot, part):
        corners = np.arange(6) * np.pi / 3 + np.pi / 6
        return (pos[2] + part.footprint * max(rot[2, 0] * np.cos(corners) + rot[2, 1] * np.sin(corners))
                + part.thickness / 2 * abs(rot[2, 2]))

    def stage_upright_bolt(self, name):
        part = self.env.part(name).part
        start, _ = self.env.part_pose(name)
        palm, orient = self.palm()
        axis = np.cross(UP, orient @ self.c_loc)
        if np.linalg.norm(axis) < .05:
            return False
        fixture = self.env.fixture
        for offset in ((0., -.1), (-.1, 0.), (0., .1), (-.1, -.1), (.10, 0.)):
            xy = start[:2] + offset
            local = yaw(fixture[2])[:2, :2].T @ (xy - fixture[:2])
            if (not (.42 < xy[0] < .85 and -.40 < xy[1] < .31)
                    or np.all(abs(local) < np.array([.125, .115]) + part.footprint)):
                continue
            if any(np.linalg.norm(p[:2] - xy) < part.footprint + self.env.part(sku).part.footprint + .025
                   for sku, (p, _) in self.env.poses.items() if sku != name):
                continue
            break
        else:
            return False
        self.go(xy, .33, orient, 0., label="carry to regrasp", transit=True)
        direction = axis / np.linalg.norm(axis)
        orient = self.turn_bolt(name, direction if direction @ palm > 0 else -direction, max_steps=22)
        p, _ = self.env.part_pose(name)
        destination = np.r_[xy, part.lying_radius + .018] + self.palm()[0] - p
        self.go(destination[:2], destination[2], orient, 0., vmax=.20, max_steps=55, label="lower for regrasp")
        palm, orient = self.palm()
        self.go(palm[:2], palm[2], orient, 1., hold=15, label="release for regrasp")
        self.go(palm[:2], .34, orient, 1., label="retreat for regrasp")
        return self.measured_release and abs(self.env.bolt_points(name)["axis"][2]) < .25

    def align_bolt(self, name, direction):
        if self.grasp is None:
            return
        palm, orient = self.palm()
        if palm[2] < .36:
            self.go(palm[:2], .39, orient, 0., vmax=.20, label="lift for tilt", transit=True)
        if palm[0] > .72 or palm[1] < -.40:
            self.go([.62, -.27], .39, orient, 0., vmax=.20, label="center for tilt", transit=True)
        super().align_bolt(name, direction)
        self._refine(held=True)

    def _plan(self, instruction, current, seats, end):
        pending = {}
        accepted = []
        for item in current:
            if self.env.observation_rotation(item) is not None:
                accepted.append(item.part)
                continue
            sku = item.part.part_id
            if (getattr(self.perception, "native_wrist", False) is True and sku in PARTS
                    and item.part.kind == "bolt" and item.axis is None and item.rotation is None
                    and item.probability >= MIN_CONFIDENCE and np.isfinite(item.part.position).all()):
                pending[sku] = item
                accepted.append(item.part)
        plan = parse_instruction(instruction, accepted, seats,
                                 [p.part for p in end if p.probability >= MIN_CONFIDENCE],
                                 goal_motion=getattr(self.perception, "goal_motion", None), require_complete=True)
        return plan, pending

    def run_observed(self, obs, target):
        self.mirror(obs, target)
        self.setp = self.fk(self.q_tgt)[0]
        self.pad_tip = self.pad_tip_offset()
        self.c_loc = self.closing_axis_local()
        self.home_r = self.fk(ROBOT_HOME_Q)[1]
        current, seats, end = self.perception.start(obs)
        fixture = self.perception.fixture
        if fixture is None or not np.isfinite(fixture).all():
            return "no_reliable_plan"
        survey = getattr(self.perception, "native_wrist", False) is True
        if survey:
            current = self._survey(current, end)
        self.env.observe_fixture(fixture, seats)
        plan, pending = self._plan(obs["instruction"], current, seats, end)
        if not plan and survey:
            views = self._survey_views(self.perception.survey_regions(), "survey goal change")
            current = self.perception.resurvey(views, current, end)
            plan, pending = self._plan(obs["instruction"], current, seats, end)
        if not plan:
            return "no_reliable_plan"
        for item in current:
            self.env.observe_part(item)
        if getattr(self.perception, "native_wrist", False) is True and any(step.target_seat_id for step in plan):
            self._refine_fixture()
        self.env.goals = tuple(Goal(s.part_id, s.target_seat_id, s.on_part_id, s.pose) for s in plan)
        self.env.ordered = len(plan) > 1 and (
            any(goal.on for goal in self.env.goals)
            or bool(re.search(r"\b(?:then|before|after)\b", obs["instruction"], re.IGNORECASE))
        )
        mujoco.mj_kinematics(self.m, self.env.data)
        try:
            return self._execute_goals(pending)
        except HeldPartDropped:
            return "held_part_dropped"
        except BoreFrontClearanceLost:
            return "bore_front_clearance"

    def _execute_goals(self, pending):
        for self.active_goal, goal in enumerate(self.env.goals):
            self.active = goal.part
            if not self._resolve_part(goal.part, pending) or goal.on and not self._resolve_part(goal.on, pending):
                return "missing_target_or_support"
            kind = self.env.seats[goal.seat].kind if goal.seat else ""
            for attempt in range(3):
                if attempt:
                    if self.grasp is not None:
                        self.release()
                    if not self._refine(held=False):
                        return "unconfirmed_retry"
                if self.env._goal_ok(goal):
                    break
                if self.pick(goal.part, for_bore=kind == "hole_vertical" and not goal.on,
                             for_pocket=kind == "hex_pocket", near_head=bool(goal.on)):
                    if kind == "hex_pocket" and goal.part not in self.env.measured_nut_yaw:
                        return "unconfirmed_nut_yaw"
                    if self.place(goal.part, goal, kind) is not False:
                        if not self.measured_release and not self._confirm_release(goal):
                            return "unconfirmed_release"
                        if self.env._goal_ok(goal):
                            break
            else:
                return "placement_or_grasp_failed"
        return "plan_complete"


class ExpertSession:
    def __init__(self, model, perception):
        self.model, self.perception = model, perception
        self.inbox, self.outbox = Queue(), Queue()
        self.cancelled = Event()
        self.worker = None

    def _exchange(self, dq, grip):
        if self.cancelled.is_set():
            raise EpisodeDone
        self.outbox.put((dq, grip, None))
        obs, target = self.inbox.get()
        if self.cancelled.is_set():
            raise EpisodeDone
        return obs, target

    def _run(self, obs, target):
        try:
            expert = ObservedExpert(ShadowScene(self.model), self.perception, self._exchange)
            reason = expert.run_observed(obs, target)
        except EpisodeDone:
            return
        except (OSError, KeyError, ValueError, np.linalg.LinAlgError):
            reason = "invalid_images_or_perception"
        except Exception:
            import traceback

            traceback.print_exc()
            reason = "expert_error"
        self.outbox.put((None, None, reason))

    def advance(self, obs, target, timeout):
        if self.worker is None:
            self.worker = Thread(target=self._run, args=(obs, target), daemon=True)
            self.worker.start()
        else:
            self.inbox.put((obs, target))
        try:
            return self.outbox.get(timeout=max(0., timeout))
        except Empty:
            self.close()
            return None, None, "act_budget_reserve"

    def close(self):
        self.cancelled.set()
        self.inbox.put((None, None))
