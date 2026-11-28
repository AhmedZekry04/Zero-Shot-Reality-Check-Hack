"""Apply the attached pack's command envelope to the pinned offline expert."""

import numpy as np
from tools import expert

from smolvla.safety import JOINT_HIGH, JOINT_LOW, MARGIN, feedback_demo_delta, safe_delta


class AttachedExpert(expert.Expert):
    feedback_prefix = 0

    def ik(self, q, p_des, r_des, iters=8):
        q = q.copy()
        for _ in range(iters):
            p, rotation = self.fk(q)
            angular = 0.5 * np.cross(rotation.T, r_des.T).sum(axis=0)
            expert.mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
            jac = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            error = np.r_[p_des - p, 0.6 * angular]
            update = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            q = np.clip(q + np.clip(update, -0.25, 0.25), JOINT_LOW + MARGIN, JOINT_HIGH - MARGIN)
        return q

    def step(self, dq, grip, noisy):
        if self.feedback_prefix:
            if self.steps % self.feedback_prefix == 0:
                self.query_joints = self.raw.joint_pos.copy()
            self.adapter_intent = np.asarray([*dq, grip], dtype=np.float32)
            delta = feedback_demo_delta(self.q_tgt, self.adapter_intent[:6], self.query_joints)
            super().step(delta, float(self.adapter_intent[6]), noisy=False)
        else:
            super().step(safe_delta(self.q_tgt, dq, self.raw.joint_pos), grip, noisy=False)

    def go(self, xy, z, r_des, grip, hold=0, vmax=0.30, tol=0.010, max_steps=180, label="", *, transit=False):
        if not self.feedback_prefix:
            return super().go(xy, z, r_des, grip, hold, vmax, tol, max_steps, label, transit=transit)
        goal = np.array([*xy, z])
        settled = 0
        budget = max(hold, max_steps) if hold else 2 * max_steps
        for _ in range(budget):
            position = self.palm()[0]
            error = goal - position
            distance = np.linalg.norm(error)
            waypoint = position + error * min(1.0, vmax * 0.05 / max(distance, 1e-12))
            delta = np.clip(self.ik(self.q_tgt, waypoint, r_des) - self.q_tgt, -0.045, 0.045)
            self.step(delta, grip, noisy=False)
            in_position = np.linalg.norm(self.palm()[0] - goal) < tol
            settled = settled + 1 if in_position else 0
            if settled >= (hold or 3):
                break
        if self.debug:
            print(f"    {label:14s} step {self.steps:4d} palm_err {np.linalg.norm(self.palm()[0] - goal):.3f} "
                  f"grip {self.raw.gripper:.2f}", flush=True)

    def run(self, seed):
        result = super().run(seed)
        if self.env.protective_stop:
            return f"stop:{self.env.protective_stop['limit']}"
        return result


if __name__ == "__main__":
    expert.Expert = AttachedExpert
    expert.main()
