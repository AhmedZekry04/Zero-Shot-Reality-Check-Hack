"""Apply the attached pack's command envelope to the pinned offline expert."""

import numpy as np
from tools import expert

from smolvla.safety import JOINT_HIGH, JOINT_LOW, MARGIN, safe_delta


class AttachedExpert(expert.Expert):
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
        super().step(safe_delta(self.q_tgt, dq, self.raw.joint_pos), grip, noisy=False)

    def run(self, seed):
        result = super().run(seed)
        if self.env.protective_stop:
            return f"stop:{self.env.protective_stop['limit']}"
        return result


if __name__ == "__main__":
    expert.Expert = AttachedExpert
    expert.main()
