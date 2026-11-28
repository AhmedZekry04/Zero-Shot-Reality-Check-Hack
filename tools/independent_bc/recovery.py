"""Paired simulator-only approach corrections from expert and learner roll-ins on training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rc_engine.arm_limits import STOP_SPEED

from policy.net import CHUNK, MAX_STEP
from tools.independent_bc.collect import ExpertServingGuard, GuardPreviewBlocked, TASK, load_expert
from tools.independent_bc.evaluate_privileged import Diagnostic
from tools.independent_bc.replay import Pickup, dispatch, poses, read_trace, state, verify_engine
from tools.independent_bc.train import features

PREFIX = 24
WINDOW = 24


def correction(expert, model, trace, mode):
    seed = int(trace["seed"][0])
    rows, tape = [], []
    result = dict(seed=seed, mode=mode)

    class Relabel(expert):
        def pick(self, name, **kwargs):
            if self.steps == 0:
                self.guard = ExpertServingGuard()
                self.pickup = Pickup(self.env)
                start = poses(self.env)[:3]
                for i in range(PREFIX):
                    if mode == "expert":
                        proposal = trace["acts"][i]
                    else:
                        if i % model.exec_steps == 0:
                            _, x = features(state(self.raw), poses(self.env), self.env.spec.sentence())
                            with torch.inference_mode():
                                chunk = model.net(torch.tensor(x[None], dtype=torch.float32))[0].numpy()
                        y = chunk[i % model.exec_steps]
                        proposal = np.r_[np.clip(y[:6].astype(float), -1, 1)*MAX_STEP, float(y[6] >= .5)]
                    if proposal[6] != 1:
                        raise GuardPreviewBlocked("prefix commanded closure")
                    self.advance(proposal[:6], proposal[6])
                movement = np.linalg.norm(poses(self.env)[:3] - start)
                if movement > .002 or self.raw.gripper < .9:
                    raise GuardPreviewBlocked("handoff requires an undisturbed object and open gripper")
                np.testing.assert_array_equal(self.q_tgt, self.env.target)
                self.setp = self.fk(self.q_tgt)[0]
                result.update(object_shift_m=float(movement), handoff_opening=float(self.raw.gripper),
                              handoff_joint_deviation_rad=float(np.max(np.abs(
                                  self.raw.joint_pos - trace["post_state"][PREFIX-1, :6]))))
            # Recompute the grasp and first hover waypoint from the live object and palm.
            return super().pick(name, **kwargs)

        def advance(self, dq, grip, sample=None):
            i = self.steps
            pre = state(self.raw)
            guarded = self.guard.step(self.raw, i, dq)
            clean = self.preview_step(guarded, grip, STOP_SPEED, 0.)
            if clean is None:
                raise GuardPreviewBlocked("guarded action failed the expert substep preview")
            if sample is not None:
                np.testing.assert_array_equal(sample[2], dq)
                rows.append((pre, poses(self.env), np.r_[dq, grip], self.phase))
            try:
                return super().advance(guarded, grip, sample)
            finally:
                if self.steps == i+1:
                    np.testing.assert_allclose(self.raw.joint_pos, clean, atol=3e-7, rtol=0)
                    self.pickup.observe(self.env, grip, i)
                    tape.append((guarded.copy(), grip, self.env.state_hash()))

    ex = Relabel(TASK, 0, headless=True, record=lambda *args: None, safe_path_ik=True, max_steps=1200)
    try:
        try:
            outcome = ex.run(seed)
        except GuardPreviewBlocked as err:
            return dict(result, outcome=str(err)), None
        result.update(outcome=outcome, steps=ex.steps, score=ex.score, **ex.pickup.summary())
        if outcome != "success" or ex.pickup.first_stable is None:
            return result, None
        if not rows[0][3].startswith("hover") or len(rows) < WINDOW+CHUNK-1:
            raise ValueError("correction must restart in hover with complete action chunks")
        ex.env.reset(seed, {"profile": "public"})
        for delta, grip, expected_hash in tape:
            step, clipped = dispatch(ex.env, delta, grip)
            if clipped or ex.env.state_hash() != expected_hash:
                raise ValueError("correction replay diverged")
        if not step.success:
            raise ValueError("correction replay missed success")
        states, geometry, commands, phases = map(np.asarray, zip(*rows[:WINDOW+CHUNK-1], strict=True))
        result.update(verified_ticks=len(tape), first_phase=str(phases[0]), supervised_rows=WINDOW)
        return result, dict(states=states, poses=geometry, command=commands, phase=phases,
                            eps=np.full(len(states), seed), instr=np.full(len(states), trace["instr"][0]),
                            sample_rows=WINDOW, command_space="before_serving_guard")
    finally:
        ex.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--expert", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("trace", type=Path, nargs="+")
    a = p.parse_args()
    verify_engine()
    expert, model = load_expert(a.expert), Diagnostic(a.weights)
    train_seeds = json.loads((a.weights / "config.json").read_text())["train_seeds"]
    a.out.mkdir(parents=True, exist_ok=False)
    for mode in ("expert", "learner"):
        (a.out / mode).mkdir()
    for path in a.trace:
        trace = read_trace(path)
        if int(trace["seed"][0]) not in train_seeds or not bool(trace["serving_guard"]):
            raise ValueError("expected a guarded training demonstration for the roll-in policy")
        pairs = {mode: correction(expert, model, trace, mode) for mode in ("expert", "learner")}
        keep = all(data is not None for _, data in pairs.values())
        for mode, (record, data) in pairs.items():
            print(json.dumps(dict(record, kept_pair=keep)), flush=True)
            if keep:
                np.savez_compressed(a.out / mode / path.name, **data)
