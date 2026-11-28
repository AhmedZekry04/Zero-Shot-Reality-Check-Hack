"""Opt-in policy-side unloading of a lagged target near the work surface."""

import numpy as np

from smolvla.safety import joint_origins, palm_kinematics
from smolvla.tray_transport import TrayTransportPolicy


def contact_lag(measured, target, palm_z):
    flange_gap = joint_origins(target)[-1] - joint_origins(measured)[-1]
    return palm_z < .075 and np.linalg.norm(flange_gap) > .005


class ContactRecoveryTrayPolicy(TrayTransportPolicy):
    recovery = None

    def act(self, obs):
        episode, step = obs["episode_id"], obs["step"]
        if self.memo is not None and self.memo[:2] == (episode, step):
            return self.memo[2]
        if episode != self.episode or step == 0:
            self.recovery = None
        elif self.feedback_prefix and self.memo is not None:
            offset = min(len(self.pending), max(0, step - self.memo[1]))
            target = self.target.copy()
            for delta in self.pending[:offset]:
                target += delta
            q = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
            palm, _, jacobian = palm_kinematics(q)
            if self.recovery is not None:
                goal_z, start, grip = self.recovery
                if palm[2] >= goal_z - .004 or step - start >= 32:
                    self.recovery = None
                else:
                    return self.unload(episode, step, q, target, palm, jacobian, goal_z, grip)
            if contact_lag(q, target, palm[2]):
                grip = self.memo[2]["actions"][max(0, offset - 1)]["gripper"]
                goal_z = palm[2] + .020
                self.recovery = goal_z, step, grip
                return self.unload(episode, step, q, target, palm, jacobian, goal_z, grip)
        return super().act(obs)

    def unload(self, episode, step, measured, target, palm, jacobian, goal_z, grip):
        self.sync_target(episode, step)
        count = min(4, self.prefix)
        clearance = min(.002, (goal_z - palm[2]) / count)
        z_step = np.array([0., 0., clearance, 0., 0., 0.])
        raise_delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), z_step)
        recenter = (measured - target) / count
        values = np.clip(recenter + raise_delta, -.020, .020).tolist()
        action = {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": values.copy(), "gripper": grip} for _ in range(count)
        ]}
        return self.submit_intents(action, episode, step, measured)
