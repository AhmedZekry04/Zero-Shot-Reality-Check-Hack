"""Evaluate an existing visual BC checkpoint on the starts of paired expert traces."""
import argparse
import json
from pathlib import Path

import numpy as np
from rc_engine.schema import encode_obs, parse_action
from rc_engine.tasks import builtin_catalog
from rc_runner.motion import clamp_action

from policy.bc import BCPolicy
from tools.independent_bc.replay import Pickup, read_trace, state, verify_engine


def rollout(policy, d, *, simulator_callback=False, stop_at_trace_end=False):
    seed = int(d["seed"][0])
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = not simulator_callback
    try:
        raw = env.reset(seed, {"profile": "public"})
        np.testing.assert_array_equal(state(raw), d["pre_state"][0])
        probe = Pickup(env)
        clamps = scaled = 0
        first_error = first_action_error = None
        close_ticks = np.flatnonzero(d["submitted_actions"][:, 6] < .5)
        expert_close = int(close_ticks[0]) if len(close_ticks) else None
        initial_mae = first_grip = at_close = None
        approach_min = float("inf")
        while True:
            index = env.step_count
            if simulator_callback:
                command = policy(env, raw)
            else:
                obs = encode_obs(env.spec, index, raw, 90)
                command = policy.act(dict(obs, episode_id=str(seed)))
            hits = []
            wire, _, _ = clamp_action(command, env.target.tolist(), hits=hits)
            for offset, (action, limits) in enumerate(zip(parse_action(wire), hits, strict=True)):
                i = env.step_count
                env.render = not simulator_callback and offset == len(hits) - 1
                res = env.step(action)
                probe.observe(env, action.gripper, i)
                if i == 0:
                    initial_mae = float(np.abs(action.values - d["submitted_actions"][0, :6]).mean() * 1000)
                    first_grip = float(action.gripper)
                if expert_close is None or i <= expert_close:
                    approach_min = min(approach_min, probe.distance)
                if i == expert_close:
                    at_close = probe.distance
                clamps += bool(limits)
                scaled += any(res.limits["speed_scaled"].values())
                if i < len(d["step"]):
                    if first_action_error is None:
                        err = np.abs(action.values - d["submitted_actions"][i,:6]).max()
                        if err > .001:
                            first_action_error = dict(tick=i, max_arm_error_rad=err)
                    if first_error is None:
                        err = np.abs(res.obs.joint_pos - d["post_state"][i,:6]).max()
                        if err > np.deg2rad(1):
                            first_error = dict(tick=i, max_joint_error_rad=err, expert_phase=str(d["phase"][i]))
                if res.done or (stop_at_trace_end and env.step_count == len(d["step"])):
                    stop = res.limits.get("protective_stop")
                    return dict(seed=seed, steps=env.step_count, success=bool(res.success), score=res.score,
                                end_reason="protective_stop" if stop else "success_hold" if res.success
                                else "engine_limit" if res.done else "trace_exhausted",
                                protective_stop=stop, runner_clamp_steps=clamps, engine_limit_steps=scaled,
                                initial_served_arm_mae_mrad=initial_mae, initial_gripper=first_grip,
                                false_close_tick0=bool(first_grip < .5 and d["submitted_actions"][0, 6] >= .5),
                                expert_close_tick=expert_close, distance_at_expert_close_m=at_close,
                                approach_min_distance_m=approach_min,
                                first_command_difference_gt_1mrad=first_action_error,
                                first_joint_difference_gt_1deg=first_error, **probe.summary())
            raw = res.obs
    finally:
        env.close()


if __name__ == "__main__":
    verify_engine()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", nargs="+", type=Path)
    args = p.parse_args()
    policy = BCPolicy()
    policy.load()
    for path in args.trace:
        d = read_trace(path)
        row = rollout(policy, d)
        print(json.dumps(row), flush=True)
