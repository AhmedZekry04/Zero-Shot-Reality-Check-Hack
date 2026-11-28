"""Record clean tray demonstrations using the shared RL-ground-zero Expert hooks."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rc_engine.arm_limits import STOP_SPEED
from policy.skills import MotionLimiter

from tools.independent_bc.replay import ENGINE, Pickup, poses, state, verify_engine

CAMS = ("wrist", "left", "right")
TASK = "bolt_to_tray"
EXPERT_REV = "03c624cc3a866e68f7dca13650f3ab1b432ec855"
EXPERT_BLOB = "999c3ff90f82729046ab003b509e15de666ee6f6"


def frames(images):
    return np.concatenate([images[c] for c in CAMS], axis=2)


def load_expert(path):
    source = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
    if blob != EXPERT_BLOB:
        raise ValueError(f"expected policy/skills.py from RL-ground-zero at {EXPERT_REV}")
    spec = importlib.util.spec_from_file_location("paired_tray_expert", path)
    skills = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skills)
    return skills.Expert


class GuardPreviewBlocked(Exception):
    """The guarded expert action failed the shared expert's substep safety preview."""


class ExpertServingGuard:
    """Apply the serving guard as the expert generates one proposal at a time within a four-tick chunk."""
    def step(self, raw, tick, proposal):
        if tick == 0:
            self.target = raw.joint_pos.copy()
        if tick % 4 == 0:
            self.pos, self.vel = raw.joint_pos, raw.joint_vel
        delta, self.pos, self.vel, self.target = MotionLimiter._guard_action(
            self.pos, self.vel, self.target, proposal, .50)
        return delta


def collect(seed, directory, expert, *, serving_guard=False, retain_failed=False):
    verify_engine()
    rows = []

    class PairedExpert(expert):
        def advance(self, dq, grip, sample=None):
            obs, clean_next, clean_command = sample
            env = self.env
            if not rows:
                self.pickup = Pickup(env)
                self.guard = ExpertServingGuard()
            if serving_guard:
                dq = self.guard.step(obs, self.steps, dq)
                clean_next = self.preview_step(dq, grip, STOP_SPEED, 0.)
                if clean_next is None:
                    raise GuardPreviewBlocked
            geometry = poses(env)
            target = env.target.copy()
            pre = state(obs)
            row = dict(step=self.steps, phase=self.phase, pre_state=pre, target_before=target,
                       imgs=frames(obs.images), acts=np.r_[clean_command, grip],
                       submitted_actions=np.r_[dq, grip], clean_next_q=clean_next[:6],
                       object_pose=geometry[:7], goal_target_pose=geometry[7:])
            try:
                return super().advance(dq, grip, sample)
            finally:
                if self.steps == row["step"] + 1:
                    post = state(self.raw)
                    self.pickup.observe(env, grip, row["step"])
                    row.update(post_state=post, measured_joint_delta=post[:6]-pre[:6],
                               applied_target_delta=env.target-target, state_hash=env.state_hash(),
                               score=self.score, protective_stop=bool(self.protective_stop))
                    rows.append(row)

    # A callable requests the clean next-measured preview from the shared expert.
    ex = PairedExpert(TASK, 0, record=lambda *args: None, safe_path_ik=True, max_steps=1200)
    try:
        try:
            status = ex.run(seed)
        except GuardPreviewBlocked:
            status = "guard_preview_blocked"
        record = dict(seed=seed, task=TASK, outcome=status, steps=ex.steps, score=ex.score,
                      protective_stop=ex.protective_stop, instruction=ex.instruction)
        if rows:
            record.update(ex.pickup.summary())
        if rows and (status == "success" or retain_failed):
            destination = directory if status == "success" else directory / "failed"
            destination.mkdir(exist_ok=True)
            goal, = ex.env.task.goals
            data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
            data.update(seed=np.full(ex.steps, seed), task=np.full(ex.steps, TASK),
                        outcome=np.full(ex.steps, status), instr=np.full(ex.steps, ex.env.spec.sentence()),
                        object_kind=ex.env.task.part(goal.part).part.shape,
                        end_reason="success_hold" if status == "success" else status,
                        engine_revision=ENGINE, expert_revision=EXPERT_REV, noise=0., safety="enforce",
                        goals=frames(ex.env.spec.episode_goal.frames()), camera_order=CAMS, serving_guard=serving_guard,
                        fps=20, render_backend=os.environ.get("MUJOCO_GL", "default"),
                        milestones=json.dumps(ex.pickup.summary()))
            with TemporaryDirectory(dir=destination) as temp:
                staged = Path(temp) / f"{seed}.npz"
                np.savez_compressed(staged, **data)
                (destination / staged.name).hardlink_to(staged)
        return record
    finally:
        ex.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="team-allocated training seeds")
    p.add_argument("--out", type=Path, required=True, help="new directory for these attempts")
    p.add_argument("--expert", type=Path, required=True, help="RL-ground-zero policy/skills.py")
    p.add_argument("--serving-guard", action="store_true", help="execute expert proposals through the BC four-step guard")
    p.add_argument("--retain-failed", action="store_true", help="store failed reference traces in a separate failed directory")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate seeds")
    expert = load_expert(args.expert)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "attempts.jsonl").open("w") as file:
        for seed in args.seeds:
            row = collect(seed, args.out, expert, serving_guard=args.serving_guard, retain_failed=args.retain_failed)
            print(json.dumps(row), flush=True, file=file)
            print(seed, row["outcome"], row["steps"], flush=True)
