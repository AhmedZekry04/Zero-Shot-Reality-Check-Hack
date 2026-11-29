"""Diagnostic tray variants with visual pickup verification and guided hover."""

import numpy as np
from scipy.spatial.transform import Rotation

from smolvla.grasp_vision import part_candidates, part_follows
from smolvla.safety import palm_kinematics
from smolvla.tray_transport import TrayTransport, TrayTransportPolicy, joint_chunk, move_chunk
from smolvla.tray_vision import TABLE_Z


class VerifiedTransport(TrayTransport):
    def __init__(self, tray, obs, joints, guided):
        super().__init__(tray)
        self.goal_images = obs.get("goal", {})
        self.parts = part_candidates(obs["images"], self.goal_images, self.tray)
        self.attempts = 0
        if guided and len(self.parts) == 1:
            palm, rotation, _ = palm_kinematics(joints)
            direction = rotation[:, 1].copy()
            direction[2] = 0.
            if np.linalg.norm(direction) > .2:
                closing = direction / np.linalg.norm(direction)
                down = np.array([0., 0., -1.])
                self.guide_rotation = np.column_stack((np.cross(closing, down), closing, down))
                self.guide_hover = np.array([*self.parts[0].point[:2], TABLE_Z + .195])
                self.guide_high = np.array([*self.guide_hover[:2], max(palm[2], TABLE_Z + .32)])
                self.phase = "guide_transit"

    def start_carry(self, palm, rotation):
        self.phase = "verify"
        self.probe_start = palm.copy()
        self.probe_goal = palm + [0., 0., .028]
        self.probe_rotation = rotation

    def observe(self, obs, joints, last_grip):
        palm, rotation, _ = palm_kinematics(joints)
        step, grip = obs["step"], float(obs["proprio"]["gripper"])
        if self.phase == "guide_transit" and np.linalg.norm(palm - self.guide_high) < .02:
            self.phase = "guide_hover"
        if self.phase.startswith("guide") and (step >= 224 or (
                self.phase == "guide_hover" and np.linalg.norm(palm - self.guide_hover) < .013
                and np.linalg.norm(Rotation.from_matrix(self.guide_rotation @ rotation.T).as_rotvec()) < .16)):
            self.phase = "approach"
        if self.phase == "reopen" and step - self.attempt_started >= 16:
            self.phase = "approach"
            self.close_z, self.previous_grip, self.stable = None, None, 0
            self.parts = part_candidates(obs["images"], self.goal_images, self.tray)
        if self.phase == "approach" and self.attempts < 3:
            if self.close_z is None or palm[2] <= self.close_z:
                self.close_palm = palm.copy()
                self.close_rotation = rotation.copy()
            self.observe_grasp(palm, rotation, grip, last_grip)
            if self.phase == "verify":
                self.attempt_started = step
                self.attempts += 1
        elif self.phase == "verify":
            if palm[2] >= self.probe_start[2] + .018 or step - self.attempt_started >= 48:
                tip = self.close_palm + .107 * self.close_rotation[:, 2]
                candidates = [part for part in self.parts if np.linalg.norm(part.point - tip) < .07]
                lift = palm - self.close_palm
                if lift[2] >= .042 and .04 <= grip <= .80 and len(candidates) == 1:
                    part = candidates[0]
                    relative = part.point - self.close_palm
                    displacement = lift + rotation @ self.close_rotation.T @ relative - relative
                    if part_follows(obs["images"], part, displacement):
                        super().start_carry(palm, rotation)
                        return
                self.phase, self.attempt_started = "reopen", step

    def waypoints(self, measured, commanded, prefix, step):
        if self.phase.startswith("guide"):
            waypoint = self.guide_high if self.phase == "guide_transit" else self.guide_hover
            return move_chunk(commanded, waypoint, self.guide_rotation, prefix, 1., .004)
        if self.phase == "verify":
            return move_chunk(commanded, self.probe_goal, self.probe_rotation, prefix, 0., .002)
        if self.phase == "reopen":
            return joint_chunk([0.] * 6, 1., prefix)
        return super().waypoints(measured, commanded, prefix, step)


class VerifiedTrayTransportPolicy(TrayTransportPolicy):
    guided = False

    def make_transport(self, tray, obs, joints):
        return VerifiedTransport(tray, obs, joints, self.guided)

    def observe_transport(self, transport, obs, joints, last_grip):
        transport.observe(obs, joints, last_grip)


class GuidedTrayTransportPolicy(VerifiedTrayTransportPolicy):
    guided = True
