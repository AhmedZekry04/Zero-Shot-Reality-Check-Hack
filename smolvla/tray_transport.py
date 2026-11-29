"""Observation-only tray transport for single-part instructions."""

import re

import numpy as np
from scipy.spatial.transform import Rotation

from smolvla.policy import UR12eSmolVLA
from smolvla.safety import palm_kinematics
from smolvla.tray_vision import TABLE_Z, locate_tray


_TRAY_TASK = re.compile(
    r"(?:pick up (?:the |an? )?(?P<pick>[^,.]+?) and )?"
    r"(?:put|move|place|drop|set|carry|lay) (?:the |an? )?(?P<item>[^,.]+?) "
    r"(?:in|into|inside|onto) (?:the |an? )?tray[. ]*",
    re.IGNORECASE,
)
_PART = re.compile(r"(?:m\s*\d+(?:\s*[x×]\s*\d+)?\s+)?(?:bolt|nut|washer)", re.IGNORECASE)


def simple_tray_instruction(instruction):
    match = _TRAY_TASK.fullmatch(instruction.strip())
    if not match:
        return False
    item, pick = match["item"], match["pick"]
    return bool(_PART.fullmatch(item if item.lower() != "it" else pick or "")
                and (pick is None or item.lower() == "it"))


class TrayTransport:
    def __init__(self, tray):
        self.tray = np.asarray(tray)
        self.phase = "approach"
        self.close_z = None
        self.previous_grip = None
        self.stable = 0

    def observe_grasp(self, palm, rotation, grip, requested_grip):
        if requested_grip is None or requested_grip > .30:
            self.close_z, self.previous_grip, self.stable = None, None, 0
            return
        self.close_z = palm[2] if self.close_z is None else min(palm[2], self.close_z)
        blocked = requested_grip + .04 <= grip <= .80
        settled = self.previous_grip is not None and abs(grip - self.previous_grip) <= .025
        self.previous_grip = grip
        self.stable = self.stable + 1 if blocked and settled else 0
        if self.stable < 2 or palm[2] < self.close_z + .025 or rotation[2, 2] > -.80:
            return
        self.start_carry(palm, rotation)

    def start_carry(self, palm, rotation):
        self.phase = "raise"
        self.rotation = rotation
        self.raised = np.array([*palm[:2], max(palm[2] + .04, TABLE_Z + .32)])
        self.hover = np.array([*self.tray[:2], self.raised[2]])
        self.release = self.tray + [0, 0, .160]

    def waypoints(self, measured, commanded, prefix, step):
        palm, rotation, _ = palm_kinematics(measured)
        if self.phase == "raise" and np.linalg.norm(palm - self.raised) < .012:
            self.phase = "carry"
        if self.phase == "carry" and np.linalg.norm(palm - self.hover) < .012:
            self.phase = "lower"
        if (self.phase == "lower" and np.linalg.norm(palm - self.release) < .008
                and np.linalg.norm(Rotation.from_matrix(self.rotation @ rotation.T).as_rotvec()) < .12):
            self.phase, self.opened_at = "release", step
        if self.phase == "release" and step - self.opened_at >= 24:
            self.phase = "retreat"
        waypoint = {"raise": self.raised, "carry": self.hover, "lower": self.release,
                    "release": self.release, "retreat": self.hover}[self.phase]
        grip = float(self.phase in {"release", "retreat"})
        return move_chunk(commanded, waypoint, self.rotation, prefix, grip, .002 if self.phase == "lower" else .004)


def move_chunk(commanded, waypoint, orientation, prefix, grip, speed):
    position, rotation, jacobian = palm_kinematics(commanded)
    linear = waypoint - position
    angular = Rotation.from_matrix(orientation @ rotation.T).as_rotvec()
    linear *= min(1 / prefix, speed / max(np.linalg.norm(linear), 1e-9))
    angular *= min(1 / prefix, .025 / max(np.linalg.norm(angular), 1e-9))
    delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), np.r_[linear, angular])
    return joint_chunk(np.clip(delta, -.020, .020).tolist(), grip, prefix)


def joint_chunk(delta, grip, prefix):
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": list(delta), "gripper": grip}
        for _ in range(prefix)]}


class TrayTransportPolicy(UR12eSmolVLA):
    transport = None

    def make_transport(self, tray, obs, joints):
        return TrayTransport(tray)

    def observe_transport(self, transport, obs, joints, last_grip):
        if transport.phase == "approach" and last_grip is not None:
            palm, rotation, _ = palm_kinematics(joints)
            transport.observe_grasp(palm, rotation, float(obs["proprio"]["gripper"]), last_grip)

    def act(self, obs):
        episode, step = obs["episode_id"], obs["step"]
        if self.memo is not None and self.memo[:2] == (episode, step):
            return self.memo[2]
        joints = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
        if episode != self.episode or step == 0:
            self.transport = None
            if self.feedback_prefix and simple_tray_instruction(obs["instruction"]):
                tray = locate_tray(obs["images"], joints)
                if tray is not None:
                    self.transport = self.make_transport(tray, obs, joints)
        transport = self.transport
        if transport is None:
            return super().act(obs)
        last_grip = None
        if episode == self.episode and self.memo and step > self.memo[1]:
            last_index = min(step - self.memo[1], len(self.memo[2]["actions"])) - 1
            last_grip = self.memo[2]["actions"][last_index]["gripper"]
        self.observe_transport(transport, obs, joints, last_grip)
        if transport.phase == "approach":
            return super().act(obs)
        self.sync_target(episode, step)
        return self.submit_intents(transport.waypoints(joints, self.target, self.prefix, step),
                                   episode, step, joints)
