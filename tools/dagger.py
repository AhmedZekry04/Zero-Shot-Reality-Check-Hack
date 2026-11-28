"""Collect privileged corrective labels during BC/expert training rollouts."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from infra.suite import MOCK, PACK, PUBLIC
from infra.training_pack import FIRST_SEED, LAST_SEED
from policy.bc import BCPolicy
from policy.skills import grasp_lost, waypoint_setpoint
from tools.expert import Expert, parse_range


@dataclass
class EpisodeStats:
    expert_steps: int = 0
    learner_steps: int = 0
    recoveries: int = 0
    pickup_attempts: int = 0
    pickups: int = 0
    drops: int = 0


class LostGrasp(Exception):
    pass


class MixedExpert(Expert):
    def __init__(self, task, catalog, learner, beta, max_steps, drift=0.045, *, record=True):
        super().__init__(task, 0.0, record, False, catalog=catalog, max_steps=max_steps,
                         headless=True, render_width=192)
        self.learner = learner
        self.beta, self.drift = beta, drift

    def run(self, seed):
        self.mix_rng = np.random.default_rng(seed)
        self.pending = deque()
        self.stats = EpisodeStats()
        self.buf_expert = []
        self.recovery_steps = 0
        self.holding = False
        self.grasp = None
        return super().run(seed)

    def go(self, xy, z, rotation, grip, hold=0, vmax=0.30, tol=0.010, **kwargs):
        self.holding = bool(hold)
        self.waypoint = np.array([*xy, z])
        self.reference = self.palm()[0]
        self.distance = np.linalg.norm(self.waypoint - self.reference)
        self.speed, self.tolerance = vmax, tol
        self.stalled_steps = 0
        if self.holding:
            self.pending.clear()
        return super().go(xy, z, rotation, grip, hold=hold, vmax=vmax, tol=tol, **kwargs)

    def pick(self, name, **kwargs):
        self.stats.pickup_attempts += 1
        lifted = super().pick(name, **kwargs)
        self.stats.pickups += int(lifted)
        return lifted

    def place(self, name, goal, kind):
        self.grasp = (name, self._relative_part(name), self.raw.gripper)
        try:
            super().place(name, goal, kind)
        except LostGrasp:
            self.stats.drops += 1
            self.pending.clear()
            self.setp = self.fk(self.q_tgt)[0]
        finally:
            self.grasp = None

    def _relative_part(self, name):
        palm, rotation = self.palm()
        return rotation.T @ (self.env.part_pose(name)[0] - palm)

    def _check_grasp(self):
        if self.grasp is None:
            return
        name, anchor, grip_at_pickup = self.grasp
        env = self.env
        gripper = env._safety.gripper_geom
        touching = any((gripper[c.geom1] and env._geom_part.get(c.geom2) == name)
                       or (gripper[c.geom2] and env._geom_part.get(c.geom1) == name)
                       for c in env.data.contact[:env.data.ncon])
        if grasp_lost(anchor, grip_at_pickup, self._relative_part(name), self.raw.gripper, touching):
            raise LostGrasp

    def step(self, dq, grip, noisy):
        from rc_runner.motion import clamp_action

        if grip >= 0.5:
            self.grasp = None
        raw = self.raw
        frames = None
        if self.record or not (self.holding or self.recovery_steps or self.pending or self.beta == 1):
            self.env.model.vis.quality.shadowsize = 512
            frames = self.frames({cam.name: self.env._grab(self.env.data, cam.name,
                                  (self.render_width, round(self.render_width * cam.height / cam.width)))
                                  for cam in self.env.spec.cameras})
        if self.holding or self.recovery_steps:
            self.pending.clear()
        elif not self.pending and self.mix_rng.random() >= self.beta:
            self.pending.extend(self.learner.predict(frames, raw.joint_pos, raw.gripper, self.instruction))

        expert_used = not self.pending
        if self.record:
            self.buf_img.append(frames)
            self.buf_prop.append(np.r_[raw.joint_pos, raw.gripper].astype(np.float32))
            self.buf_act.append(np.r_[dq, grip].astype(np.float32))
            self.buf_expert.append(expert_used)

        if expert_used:
            self.stats.expert_steps += 1
            recovering = self.recovery_steps > 0
            if recovering:
                self.recovery_steps -= 1
            self.advance(dq, grip)
            self._check_grasp()
            if not self.recovery_steps:
                current = self.palm()[0]
                self.reference = current if recovering else waypoint_setpoint(self.reference, self.waypoint, self.speed)[0]
                self.distance = np.linalg.norm(self.waypoint - current)
            self.stalled_steps = 0
            return

        self.stats.learner_steps += 1
        action, _, _ = clamp_action(self.pending.popleft(), self.q_tgt.tolist())
        self.advance(action["values"], action["gripper"])
        self._check_grasp()
        current = self.palm()[0]
        self.reference = waypoint_setpoint(self.reference, self.waypoint, self.speed)[0]
        remaining = np.linalg.norm(self.waypoint - current)
        stalled = remaining > self.tolerance and self.distance - remaining < 0.001
        self.stalled_steps = self.stalled_steps + 1 if stalled else 0
        self.distance = remaining
        if np.linalg.norm(current - self.reference) > self.drift or self.stalled_steps >= 4:
            self.stats.recoveries += 1
            self.recovery_steps = 8
            self.pending.clear()
            self.reference = current
        self.setp = self.fk(self.q_tgt)[0]


def main():
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    import os
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=PUBLIC + MOCK)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--beta", required=True, type=float)
    parser.add_argument("--max-steps", default=650, type=int)
    a = parser.parse_args()
    seeds = parse_range(a.seeds)
    if not FIRST_SEED <= seeds.start < seeds.stop <= LAST_SEED + 1:
        parser.error("DAgger requires training-only seeds in 20000–29999")
    if not 0 <= a.beta < 1 or not 1 <= a.max_steps <= 1200:
        parser.error("require 0 <= beta < 1 and 1 <= max-steps <= 1200")
    torch.set_num_threads(1)
    os.environ["RC_WEIGHTS_DIR"] = str(a.weights.resolve())
    learner = BCPolicy()
    learner.load()
    if learner.uses_goal:
        parser.error("DAgger collection requires a BC checkpoint without goal inputs")
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    expert = MixedExpert(a.task, catalog, learner, a.beta, a.max_steps)
    rows = []
    try:
        for seed in seeds:
            expert.run(seed)
            row = {"seed": seed, "success": expert.success, "frames": expert.steps, **asdict(expert.stats)}
            rows.append(row)
            final = a.out.with_name(f"{a.out.name}_part{seed}.npz")
            temp = final.with_suffix(".tmp.npz")
            np.savez(temp, imgs=np.stack(expert.buf_img), props=np.stack(expert.buf_prop),
                     acts=np.stack(expert.buf_act), eps=np.full(expert.steps, seed),
                     instr=np.full(expert.steps, expert.instruction), expert_used=np.asarray(expert.buf_expert))
            temp.replace(final)
            print(json.dumps(row), flush=True)
    finally:
        expert.env.close()
    a.out.with_suffix(".rows").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
