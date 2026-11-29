"""Observation-only fastener manipulation using visual current and goal poses."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from threading import Lock
from typing import Callable

import numpy as np
from rc_sdk.policy import Policy

from .pose_estimator import PoseEstimate, PoseEstimator
from .skills import CLOSING_LOCAL, DOWN, JOINT_LIMITS, TABLE_Z, UP, axis_turn, grasp_target, palm_delta, palm_kinematics


def _size(name):
    return int(name.split("_m", 1)[1].split("x")[0])


def infer_order(instruction, current, goal):
    visible = {name for name, pose in goal.items()
               if pose.probability >= 0.5 and current[name].probability >= 0.5}
    displacement = {name: np.linalg.norm(goal[name].position - current[name].position) for name in visible}
    segments = re.split(r"([.;]|\b(?:then|before|and|next)\b)", instruction.lower())
    ordered = []
    excluded = set()
    governed = False
    for i in range(0, len(segments), 2):
        segment = segments[i]
        part = re.search(r"\b(bolt|washer|nut)\b", segment)
        inherited = i > 0 and segments[i - 1] == "and" and governed
        if part is None:
            governed = False
            continue
        kind = part[1]
        context = segment[:part.start()]
        governed = bool(re.search(
            r"\b(?:stand|lay|cent(?:er|re)|slid\w*|seat\w*|insert\w*|put|plac\w*|leave|drop|move|carry|pick|set)\b",
            context,
        )) or inherited
        if not governed:
            continue
        candidates = [name for name in visible if name.startswith(kind + "_")]
        size = re.search(r"\bm(\d+)\b", context)
        if size:
            candidates = [name for name in candidates if _size(name) == int(size[1])]
        if not candidates:
            continue
        if re.search(r"\b(?:smaller|shorter|smallest|shortest)\b", context):
            name = min(candidates, key=lambda name: (_size(name), name))
        elif re.search(r"\b(?:larger|longer|largest|longest)\b", context):
            name = max(candidates, key=lambda name: (_size(name), name))
        else:
            name = max(candidates, key=lambda name: (displacement[name], name))
        if re.search(r"\b(?:out|untouched|alone)\b", segment[part.end():]):
            excluded.add(name)
        elif name not in ordered:
            ordered.append(name)
    if not ordered:
        ordered = sorted((name for name in visible if displacement[name] > 0.07),
                         key=lambda name: (-displacement[name], name))
    return [name for name in ordered if name not in excluded]


STALL_ELAPSED = int(os.environ.get("ZS_STALL_ELAPSED", "24"))  # min steps on a waypoint before a stall counts
STALL_STILL = int(os.environ.get("ZS_STALL_STILL", "3"))  # consecutive /act calls with the palm still
STILL_M = float(os.environ.get("ZS_STILL_MM", "0.8")) / 1000  # palm motion per /act call below which it counts as still
BLOCKED_DOWN = os.environ.get("ZS_BLOCKED_DOWN", "1") != "0"
GRIP_STILL = float(os.environ.get("ZS_GRIP_STILL", "0.004"))  # gripper reading change per /act call that counts as settled
LEAD_CAP = float(os.environ.get("ZS_LEAD_CAP", "0"))  # rad; >0 caps commanded-vs-measured lead while in contact
TRACE = os.environ.get("ZS_TRACE", "0") == "1"  # evaluation only: per-call waypoint trace
RESYNC = os.environ.get("ZS_RESYNC", "0") != "0"  # after a stall, pull the commanded target back (off: cost 3 completions in A/B, no force or stop gain)  # a descent stopped by contact is a stall at any depth


class WaypointTimeout(Exception):
    """Thrown into the plan when a waypoint is not reached in time, so the plan can recover."""


@dataclass
class _Move:
    position: np.ndarray
    rotation: np.ndarray
    grip: float
    tolerance: float = 0.009
    hold: int = 0
    speed: float = 0.0  # metres per 50 ms step; 0 keeps the planner default
    stall: int = 0  # min steps on this waypoint before a stall counts; 0 keeps STALL_ELAPSED
    settle: int = 0  # hold waypoints: may end after this many steps once the gripper reading stops changing (0 = off)
    still: float = 0.0  # palm motion per /act call (m) below which this waypoint counts the palm as still; 0 = STILL_M
    ang: float = 0.0  # angular speed (rad per 50 ms step) for planners that use it; 0 keeps their default
    rot_tol: float = 0.18  # rotation error (Frobenius) below which the waypoint counts as reached


class CameraPlanner:
    def __init__(self, estimate: Callable[..., dict[str, PoseEstimate]]):
        self.estimate = estimate
        self.episode = None
        self.step = -1
        self.actions = {}

    def _sequence(self, obs):
        current, goal = self.estimate(obs), self.estimate(obs, goal=True)
        instruction = obs["instruction"]
        order = infer_order(instruction, current, goal)
        for index, name in enumerate(order):
            if index:
                current = self.estimate(obs)
            part = current[name]
            if part.probability < 0.5:
                continue
            _, reference, _ = palm_kinematics(obs["proprio"]["joint_pos"])
            stack = "through" in instruction.lower()
            grasp = grasp_target(name, part.position, part.axis, reference, near_head=stack)
            if grasp is None:
                continue
            target, rotation = grasp
            obs = yield _Move(target + 0.10 * UP, rotation, 1.0)
            # Fresh three-view image, including the wrist directly over the pick.
            part = self.estimate(obs)[name]
            if part.probability < 0.5:
                continue
            grasp = grasp_target(name, part.position, part.axis, rotation, near_head=stack)
            if grasp is None:
                continue
            target, rotation = grasp
            obs = yield _Move(target, rotation, 1.0, tolerance=0.004)
            obs = yield _Move(target, rotation, 0.0, hold=18)
            obs = yield _Move(target + 0.17 * UP, rotation, 0.0)
            palm, rotation, _ = palm_kinematics(obs["proprio"]["joint_pos"])

            destination = goal[name]
            is_bolt = name.startswith("bolt_")
            axis = destination.axis
            if is_bolt and abs(axis[2]) > 0.7:
                axis = UP if axis[2] > 0 else DOWN
            elif not is_bolt and part.axis @ axis < 0:
                axis = -axis
            turn = axis_turn(part.axis, axis, rotation @ CLOSING_LOCAL) if is_bolt else np.eye(3)
            nominal_part = part.position + palm - target
            offset = turn @ (palm - nominal_part)
            rotation = turn @ rotation
            above = destination.position + max(0.075, 0.20 + TABLE_Z - destination.position[2]) * UP
            if is_bolt and axis[2] > 0.7:
                length = int(name.rsplit("x", 1)[1]) / 1000
                above[2] = max(above[2], destination.position[2] + length + 0.025)
            obs = yield _Move(palm + 0.06 * UP, rotation, 0.0)
            obs = yield _Move(above + offset, rotation, 0.0)
            current = self.estimate(obs)
            carried = current[name]
            observed_palm, _, _ = palm_kinematics(obs["proprio"]["joint_pos"])
            if carried.probability >= 0.5 and np.linalg.norm(carried.position - above) < 0.065:
                offset = observed_palm - carried.position
            seat = destination.position.copy()
            companion = "washer_" if is_bolt else "bolt_" if name.startswith("washer_") else None
            for other in sorted(current.keys() - {name}):
                # Coincident XY in the goal scene identifies a stacked assembly.
                if (companion and other.startswith(companion) and goal[other].probability >= 0.5
                        and current[other].probability >= 0.5
                        and np.linalg.norm(goal[other].position[:2] - seat[:2]) < 0.020
                        and np.linalg.norm(current[other].position[:2] - seat[:2]) < 0.045):
                    seat[:2] = current[other].position[:2]
                    break
            tray = "tray" in instruction.lower() and (not is_bolt or abs(axis[2]) < 0.7)
            lower = seat + offset + (0.025 if tray else 0.004) * UP
            obs = yield _Move(lower, rotation, 0.0, tolerance=0.005)
            obs = yield _Move(lower, rotation, 1.0, hold=18)
            obs = yield _Move(lower - 0.045 * rotation[:, 2] + 0.06 * UP, rotation, 1.0)

    def _command_delta(self, joints, waypoint):
        delta = palm_delta(self.commanded, waypoint.position, waypoint.rotation)
        delta = np.clip(delta, -0.025, 0.025)
        target = np.clip(self.commanded + delta, joints - 0.07, joints + 0.07)
        return np.clip(target - self.commanded, -0.025, 0.025)

    def act(self, obs):
        episode, step = obs["episode_id"], obs["step"]
        joints = np.asarray(obs["proprio"]["joint_pos"])
        if episode == self.episode and step in self.actions:
            return self.actions[step]
        if episode != self.episode:
            self.episode, self.step = episode, -1
            self.actions.clear()
            self.timing = {}
            self.plan = self._sequence(obs)
            self.waypoint = next(self.plan, None)
            self.started = step
            self.commanded = joints.copy()
            self.grip = float(obs["proprio"]["gripper"])
        if step < self.step:
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": self.grip}
        self.step = step
        palm, rotation, _ = palm_kinematics(joints)
        if self.waypoint is not None:
            wp = self.waypoint
            elapsed = step - self.started
            near = (np.linalg.norm(wp.position - palm) < wp.tolerance
                    and np.linalg.norm(wp.rotation - rotation) < getattr(wp, "rot_tol", 0.18))
            if TRACE:  # evaluation only: one line per /act call (palm error, rotation error, joints, commanded lead)
                print(f"[diag] trace s={step} e={elapsed} h={wp.hold} err_mm={1000 * np.linalg.norm(wp.position - palm):.0f} "
                      f"rot={np.linalg.norm(wp.rotation - rotation):.2f} g={float(obs['proprio']['gripper']):.3f} "
                      f"p={np.round(palm, 3).tolist()} q={np.round(joints, 2).tolist()} "
                      f"lead={np.round(self.commanded - joints, 3).tolist()}", flush=True)
            # Stall: contact (part, table, seat) can stop the palm short of the target; accept where it rests
            # instead of timing out into a permanent hold.
            moved = np.linalg.norm(palm - getattr(self, "_last_palm", palm))
            self._still = getattr(self, "_still", 0) + 1 if moved < (getattr(wp, "still", 0.0) or STILL_M) else 0
            self._last_palm = palm
            err = wp.position - palm
            # contact below (a part on the tray floor, a seat): the remaining error is straight down, at any depth
            blocked_down = BLOCKED_DOWN and err[2] < -0.01 and np.linalg.norm(err[:2]) < 0.03
            stalled = (not wp.hold and elapsed >= (getattr(wp, "stall", 0) or STALL_ELAPSED) and self._still >= STALL_STILL
                       and (np.linalg.norm(err) < 0.04 or blocked_down)
                       and np.linalg.norm(wp.rotation - rotation) < 0.25)
            grip_now = float(obs["proprio"]["gripper"])
            grip_still = abs(grip_now - getattr(self, "_last_grip", -1.0)) < GRIP_STILL
            self._last_grip = grip_now
            settled = bool(wp.hold and getattr(wp, "settle", 0) and elapsed >= wp.settle and grip_still)
            if (elapsed >= (wp.hold or 1) and (wp.hold or near or stalled)) or settled:
                kind = "hold" if wp.hold else ("near" if near else "stall")
                timing = self.__dict__.setdefault("timing", {})
                timing[kind] = timing.get(kind, 0) + elapsed
                timing[kind + "_n"] = timing.get(kind + "_n", 0) + 1
                if kind == "stall" and RESYNC:
                    self._resync = True  # contact stopped the arm: the commanded target ran ahead of it
                timing.setdefault("seq", []).append((kind[0], int(elapsed), round(float(wp.position[2]), 3),
                                                     round(float(wp.grip), 1)))
                self.waypoint = next_waypoint(self.plan, obs)
                self.started = step
                self._still = 0
            elif elapsed > 160:
                timing = self.__dict__.setdefault("timing", {})
                timing["timeout"] = timing.get("timeout", 0) + elapsed
                if __import__("os").environ.get("ZS_DIAG") == "1":
                    print(f"[diag] waypoint_timeout target={np.round(wp.position, 3).tolist()} palm={np.round(palm, 3).tolist()} "
                          f"rot_err={np.linalg.norm(wp.rotation - rotation):.2f} joints={np.round(joints, 2).tolist()}", flush=True)
                try:
                    self.waypoint = self.plan.throw(WaypointTimeout())
                except (StopIteration, WaypointTimeout):
                    self.waypoint = None
                self.started = step
        wp = self.waypoint
        if wp is not None:
            self.grip = wp.grip
        actions = []
        for _ in range(4):
            delta = np.zeros(6)
            if getattr(self, "_resync", False):
                # walk the commanded target back to where the arm really is before anything else moves, so releasing
                # a contact (opening the gripper) cannot snap the arm toward a target left below the obstruction
                delta = np.clip(joints - self.commanded, -0.02, 0.02)
                self.commanded = self.commanded + delta
                if np.max(np.abs(joints - self.commanded)) < 0.002:
                    self._resync = False
            elif wp is not None and not wp.hold:
                delta = self._command_delta(joints, wp)
                new = np.clip(self.commanded + delta, -JOINT_LIMITS, JOINT_LIMITS)
                if LEAD_CAP > 0 and getattr(self, "_still", 0) >= 1:
                    # in contact (palm not moving): the stiff position loop (2000 N m/rad) turns any lead of the
                    # commanded target into force; keep the lead small so the tool pushes gently (real-arm 150 N stop)
                    new = np.clip(new, joints - LEAD_CAP, joints + LEAD_CAP)
                delta = new - self.commanded
                self.commanded = new
            actions.append({"type": "joint_delta", "values": delta.tolist(), "gripper": self.grip})
        self.actions[step] = {"type": "action_chunk", "actions": actions}
        return self.actions[step]


def next_waypoint(plan, obs):
    try:
        return plan.send(obs)
    except StopIteration:
        return None


class CameraPolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        estimator = PoseEstimator(root)
        if not estimator.supports_goal:
            raise ValueError("CameraPolicy requires a pose checkpoint trained on goal views")
        self.planner = CameraPlanner(estimator.estimate)
        self.lock = Lock()

    def act(self, obs):
        with self.lock:
            return self.planner.act(obs)
