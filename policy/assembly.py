"""Camera-only assembly using the in-policy manipulation skills."""
from dataclasses import replace
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from rc_sdk.policy import Policy as BasePolicy
from scipy.spatial.transform import Rotation

from .camera import CameraPlanner, _Move
from .fixture_pose import seat_observations
from .instruction_parser import parse_instruction
from .pose_estimator import frame_triplet
from .scene_perception import ScenePerception
from .skills import CLOSING_LOCAL, DOWN, TABLE_Z, UP, MotionLimiter, axis_turn, grasp_target, palm_kinematics, yaw

MIN_CONFIDENCE = 0.50
ACT_BUDGET = 90.0
STOP_PLANNING = 85.0
FLANGE_SPEED_CAP = 0.50
FLAT_HEIGHT = {"nut_m24": 0.01075, "nut_m30": 0.0128, "nut_m36": 0.0155, "washer_m33": 0.003}


def _usable(poses):
    return {p.part.part_id: p for p in poses
            if p.probability >= MIN_CONFIDENCE and np.isfinite(p.part.position).all()}


def _axis(part):
    if part.axis is not None:
        return part.axis if np.isfinite(part.axis).all() else None
    height = FLAT_HEIGHT.get(part.part.part_id)
    if height is not None and abs(part.part.position[2] - TABLE_Z - height) <= 0.010:
        return UP
    return None


def _destination(step, item, seats, support, fixture, grasp_axis):
    seat = seats.get(step.target_seat_id)
    if step.on_part_id and support is None:
        return None
    if seat is None:
        if support is None or item.kind != "washer" or support.part.kind != "bolt":
            return None
        axis = _axis(support)
        if axis is None or axis[2] > -0.85 or support.part.length_mm is None:
            return None
        center = np.asarray(support.part.position) + abs(support.part.length_mm / 2000
                                                         - support.part.size_mm * 0.00032) * axis
        return center + 0.003 * UP, UP, None
    center = np.asarray(seat.position).copy()
    if item.kind == "bolt":
        length = item.length_mm / 1000
        head = 0.64 * item.size_mm / 1000
        if seat.kind == "hole_vertical":
            center[2] += 0.5 * (length - head) + (0.006 if support is not None else 0.0)
            return center, UP, None
        if seat.kind == "tray" and step.pose == "standing":
            return center + 0.5 * (length + head) * UP, DOWN, None
        if seat.kind == "tray":
            axis = yaw(fixture[2])[:, 1]
            if axis @ grasp_axis < 0:
                axis = -axis
            return center + 0.0008 * item.size_mm * UP, axis, None
    height = FLAT_HEIGHT.get(item.part_id)
    if height is None:
        return None
    if seat.kind == "hex_pocket" and item.kind == "nut":
        return center + (height - 0.017) * UP, UP, fixture[2] + np.pi / 6
    if seat.kind in ("tray", "hole_vertical") and item.kind == "washer":
        return center + height * UP, UP, None
    return None


class AssemblyPlanner(CameraPlanner):
    def __init__(self, perception):
        super().__init__(None)
        self.perception = perception
        self.stop_reason = None

    def _command_delta(self, _joints, waypoint):
        position, rotation, jacobian = palm_kinematics(self.commanded)
        linear = waypoint.position - position
        angular = Rotation.from_matrix(waypoint.rotation @ rotation.T).as_rotvec()
        linear *= min(0.5, 0.006 / max(np.linalg.norm(linear), 1e-9))
        angular *= min(0.5, 0.04 / max(np.linalg.norm(angular), 1e-9))
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6),
                                            np.r_[linear, angular])
        return delta * min(1., 0.02 / max(np.abs(delta).max(), 1e-9))

    def _stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            print(f"[assembly] episode={self.episode} hold={reason}", flush=True)

    def _sequence(self, obs):
        self.stop_reason = None
        try:
            current, seats, goal = self.perception.start(obs)
        except (OSError, KeyError, ValueError):
            self._stop("invalid_images_or_perception")
            return
        current, goal = _usable(current), _usable(goal)
        steps = parse_instruction(obs["instruction"], [p.part for p in current.values()], seats,
                                  [p.part for p in goal.values()])
        if not steps:
            self._stop("no_reliable_plan")
            return
        prior = {}
        for index, step in enumerate(steps):
            joints = obs["proprio"]["joint_pos"]
            if index:
                current = _usable(self.perception.coarse(frame_triplet(obs["images"]), joints).values())
            part = current.get(step.part_id)
            support = current.get(step.on_part_id)
            if step.on_part_id in prior:
                support = support if support is not None and np.linalg.norm(
                    np.asarray(support.part.position) - prior[step.on_part_id]) < 0.020 else None
            if part is None or (step.on_part_id and support is None):
                self._stop("missing_target_or_support")
                return
            _, reference, _ = palm_kinematics(joints)
            axis = _axis(part)
            stack = part.part.kind == "bolt" and bool(step.on_part_id)
            grasp = grasp_target(step.part_id, np.asarray(part.part.position), axis, reference,
                                 near_head=stack) if axis is not None else None
            if grasp is None:
                hover = np.asarray(part.part.position) + 0.20 * UP
                obs = yield _Move(hover, reference, 1.0)
            else:
                target, rotation = grasp
                obs = yield _Move(target + 0.10 * UP, rotation, 1.0)
            frames = frame_triplet(obs["images"])
            joints = obs["proprio"]["joint_pos"]
            refined = self.perception.refine_part(frames, joints, part)
            axis = _axis(refined)
            _, reference, _ = palm_kinematics(joints)
            grasp = grasp_target(step.part_id, np.asarray(refined.part.position), axis, reference,
                                 near_head=stack) if axis is not None else None
            if grasp is None:
                self._stop("unreliable_grasp_orientation")
                return
            part = refined
            fixture = self.perception.fixture
            dest = _destination(step, part.part, {s.seat_id: s for s in seats}, support, fixture, axis)
            if dest is None:
                self._stop("unresolved_destination")
                return
            center, desired_axis, desired_yaw = dest
            if desired_yaw is not None and part.yaw_rad is None:
                self._stop("unreliable_nut_yaw")
                return
            target, rotation = grasp
            obs = yield _Move(target, rotation, 1.0, tolerance=0.004)
            obs = yield _Move(target, rotation, 0.0, hold=18)
            obs = yield _Move(target + 0.17 * UP, rotation, 0.0)
            if obs["proprio"]["gripper"] <= 0.02:
                self._stop("empty_grasp")
                return
            palm, carried_rotation, _ = palm_kinematics(obs["proprio"]["joint_pos"])
            turn = axis_turn(axis, desired_axis, carried_rotation @ CLOSING_LOCAL)
            if desired_yaw is not None:
                symmetry = np.pi / 3
                turn = yaw((desired_yaw - part.yaw_rad + symmetry / 2) % symmetry - symmetry / 2) @ turn
            offset = turn @ (target - part.part.position)
            rotation = turn @ carried_rotation
            clearance = max(0.085, (part.part.length_mm or 0) / 1000 + 0.025)
            hover = center + offset + clearance * UP
            hover[2] = max(hover[2], TABLE_Z + 0.32)
            raised = palm + 0.055 * UP
            raised[2] = max(raised[2], hover[2])
            obs = yield _Move(raised, carried_rotation, 0.0)
            obs = yield _Move(hover, rotation, 0.0)
            frames = frame_triplet(obs["images"])
            joints = obs["proprio"]["joint_pos"]
            if step.target_seat_id and part.part.kind in ("bolt", "washer"):
                palm, _, _ = palm_kinematics(joints)
                carried_center = palm - offset
                carried = replace(part, part=replace(part.part, position=tuple(carried_center)))
                observed = self.perception.refine_part(frames, joints, carried, expected_z=carried_center[2])
                if (observed.probability >= MIN_CONFIDENCE
                        and np.linalg.norm(np.asarray(observed.part.position) - carried_center) <= 0.020):
                    offset = palm - observed.part.position
            fixture = self.perception.refine_fixture(frames, joints)
            if step.target_seat_id:
                if fixture is None:
                    self._stop("missing_fixture")
                    return
                fitted = {s.seat_id: s for s in seat_observations(fixture)}
                updated = _destination(step, part.part, fitted, support, fixture, axis)
                if updated is None:
                    self._stop("unresolved_destination")
                    return
                center, _, seat_yaw = updated
                if seat_yaw is not None:
                    correction = yaw(seat_yaw - desired_yaw)
                    offset, rotation = correction @ offset, correction @ rotation
            elif support is not None:
                support = self.perception.refine_part(frames, joints, support)
                updated = _destination(step, part.part, {}, support, fixture, axis)
                if updated is None:
                    self._stop("unreliable_support")
                    return
                center, _, _ = updated
            tray = step.target_seat_id == "tray" and not step.pose
            release_clearance = 0.045 if tray else 0.019 if (
                part.part.kind == "washer" and step.target_seat_id) else 0.002
            lower = center + offset + release_clearance * UP
            obs = yield _Move(lower, rotation, 0.0, tolerance=0.005)
            obs = yield _Move(lower, rotation, 1.0, hold=18)
            obs = yield _Move(lower + 0.10 * UP, rotation, 1.0)
            prior[step.part_id] = center
        self._stop("plan_complete")


class Policy(BasePolicy):
    def load(self):
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        self._initialize(ScenePerception(Path("/weights"), device="cpu"))

    def _initialize(self, perception):
        self.planner = AssemblyPlanner(perception)
        self.lock = Lock()
        self.episode = None

    def act(self, obs):
        started = perf_counter()
        with self.lock:
            episode, step = obs["episode_id"], obs["step"]
            joints = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
            if episode != self.episode:
                self.episode, self.motion, self.act_seconds = episode, MotionLimiter(), 0.0
                self.responses = {}
            if step in self.responses:
                result = self.responses[step]
            else:
                if self.act_seconds >= STOP_PLANNING:
                    self.planner.waypoint = None
                    self.planner._stop("act_budget_reserve")
                    action = {"actions": [], "type": "action_chunk"}
                else:
                    action = self.planner.act(obs)
                if self.planner.waypoint is None:
                    self.planner._stop("waypoint_timeout")
                    grip = float(obs["proprio"]["gripper"])
                    actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": grip}] * 16
                elif action["type"] == "joint_delta":
                    actions = [action]
                else:
                    actions = action["actions"]
                velocity = np.asarray(obs["proprio"]["joint_vel"], dtype=float)
                deltas = self.motion.guard_chunk(joints, velocity, step,
                                                 (a["values"] for a in actions), FLANGE_SPEED_CAP)
                result = {"type": "action_chunk", "actions": [
                    dict(a, values=delta.tolist()) for a, delta in zip(actions, deltas, strict=True)]}
                self.planner.commanded = self.motion.targets[-1]
                self.responses[step] = result
            self.act_seconds += perf_counter() - started
            assert self.act_seconds < ACT_BUDGET, "cumulative /act compute exceeded 90 seconds"
            return result
