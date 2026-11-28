"""Replay paired tray traces through the pack's runner clamp and engine parser."""
import argparse
import json
from pathlib import Path

import numpy as np
import rc_engine
from policy.skills import MotionLimiter
from rc_engine.arm_limits import safety_stop_mode
from rc_engine.schema import parse_action
from rc_engine.tasks import builtin_catalog
from rc_runner.motion import clamp_action

ENGINE = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"


def verify_engine():
    pack = Path(rc_engine.__file__).resolve().parents[2]
    if (pack / "PUBLISHED_FROM").read_text().strip() != ENGINE or safety_stop_mode() != "enforce":
        raise ValueError("use the a4979fc pack and RC_SAFETY_STOP=enforce")


def read_trace(path):
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in data.files if k not in ("imgs", "goals")}
    if d["engine_revision"].item() != ENGINE or set(d["task"]) != {"bolt_to_tray"}:
        raise ValueError(f"wrong engine or task in {path}")
    if not len(d["step"]) or len(set(d["seed"])) != 1:
        raise ValueError(f"{path}: expected one nonempty episode")
    np.testing.assert_array_equal(d["step"], np.arange(len(d["submitted_actions"])))
    return d


def state(raw):
    return np.r_[raw.joint_pos, raw.gripper, raw.joint_vel, raw.ee_pos, raw.ee_quat]


def poses(env):
    goal, = env.task.goals
    body = env.part_body[goal.part]
    return np.r_[env.data.xpos[body], env.data.xquat[body],
                 *env.seated_pose(goal, *env._tray_slots()[goal.part])]


def dispatch(env, delta, grip):
    command = {"type": "joint_delta", "values": delta.tolist(), "gripper": float(grip)}
    wire, _, clipped = clamp_action(command, env.target.tolist())
    action, = parse_action(wire)
    return env.step(action), clipped


class Pickup:
    """Post-action measurements for the single active object on bolt_to_tray."""
    def __init__(self, env):
        goal, = env.task.goals
        self.name = goal.part
        self.initial = env.part_pose(self.name)[0].copy()
        self.target = env.seated_pose(goal, *env._tray_slots().get(self.name, (0, 1)))[0]
        self.pads = {env.model.geom(f"gripper/{s}_pad1").id for s in ("left", "right")}
        self.min_dist = float("inf")
        self.first_close = self.first_grasp = self.first_stable = None
        self.first_close_distance = None
        self.max_lift = 0.0
        self.consecutive = 0
        self.transport = self.placed = False

    def observe(self, env, grip, tick):
        pos = env.part_pose(self.name)[0]
        midpoint = np.mean([env.data.geom_xpos[i] for i in self.pads], axis=0)
        self.distance = float(np.linalg.norm(midpoint - pos))
        self.min_dist = min(self.min_dist, self.distance)
        lift = float(pos[2] - self.initial[2])
        self.max_lift = max(self.max_lift, lift)
        contacts = set()
        for c in env.data.contact[:env.data.ncon]:
            for pad, obj in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if pad in self.pads and env._geom_part.get(obj) == self.name:
                    contacts.add(pad)
        closed = grip < 0.5
        grasp = closed and contacts == self.pads
        if closed and self.first_close is None:
            self.first_close = tick
            self.first_close_distance = self.distance
        if grasp and self.first_grasp is None:
            self.first_grasp = tick
        self.consecutive = self.consecutive + 1 if grasp and lift >= .03 else 0
        if self.consecutive >= 3 and self.first_stable is None:
            self.first_stable = tick
        if self.first_stable is not None:
            self.transport |= grasp and np.linalg.norm(pos[:2] - self.target[:2]) < .05
            self.placed |= bool(env.last_eval.goals[0].met)

    def summary(self):
        return dict(min_pad_midpoint_distance_m=self.min_dist, close_tick=self.first_close,
                    first_close_distance_m=self.first_close_distance,
                    grasp_tick=self.first_grasp, stable_pickup_tick=self.first_stable,
                    max_lift_m=self.max_lift,
                    transport_given_pickup=bool(self.transport) if self.first_stable is not None else None,
                    placement_given_pickup=bool(self.placed) if self.first_stable is not None else None)


def replay(d, mode, *, verify_frames=False):
    verify_engine()
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = verify_frames
    seed = int(d["seed"][0])
    try:
        raw = env.reset(seed, {"profile": "public"})
        np.testing.assert_array_equal(state(raw), d["pre_state"][0])
        probe = Pickup(env)
        if verify_frames:
            cams = d["camera_order"]
            goals = env.spec.episode_goal.frames()
            np.testing.assert_array_equal(d["goals"], np.concatenate([goals[c] for c in cams], axis=2))
            np.testing.assert_array_equal(d["instr"], np.full(len(d["step"]), env.spec.sentence()))
        deviations = []
        mismatches = []
        clamps = scaled = 0
        commands = d["submitted_actions"]
        motion = MotionLimiter()
        guard_changes = 0
        guarded_inputs = d["acts"] if bool(d.get("serving_guard", False)) else commands
        guard_errors = []
        for i, (cmd, measured) in enumerate(zip(commands, d["measured_joint_delta"], strict=True)):
            if verify_frames:
                np.testing.assert_array_equal(d["imgs"][i], np.concatenate([raw.images[c] for c in cams], axis=2))
                np.testing.assert_array_equal(np.r_[d["object_pose"][i], d["goal_target_pose"][i]], poses(env))
            joint = measured if mode == "measured" else cmd[:6]
            if mode == "guarded":
                if i % 4 == 0:
                    guarded = motion.guard_chunk(raw.joint_pos, raw.joint_vel, i, guarded_inputs[i:i+4, :6], .5)
                joint = guarded[i % 4]
                error = np.abs(joint - guarded_inputs[i, :6])
                guard_errors.append(error)
                guard_changes += int(np.max(error) > 1e-10)
                if bool(d.get("serving_guard", False)):
                    np.testing.assert_array_equal(joint, cmd[:6])
            before = env.target.copy()
            res, clipped = dispatch(env, joint, cmd[6])
            raw = res.obs
            clamps += int(clipped)
            scaled += int(any(res.limits["speed_scaled"].values()))
            probe.observe(env, cmd[6], i)
            deviations.append(res.obs.joint_pos - d["post_state"][i, :6])
            matches = (env.state_hash() == d["state_hash"][i] and
                       np.array_equal(state(res.obs), d["post_state"][i]) and
                       np.array_equal(before, d["target_before"][i]) and
                       np.array_equal(env.target - before, d["applied_target_delta"][i]) and
                       res.score == d["score"][i] and
                       bool(res.limits.get("protective_stop")) == bool(d["protective_stop"][i]))
            if not matches:
                mismatches.append(i)
            if res.done:
                break
        stop = res.limits.get("protective_stop")
        return dict(seed=seed, mode=mode, steps=i+1, success=bool(res.success), score=res.score,
                    end_reason="protective_stop" if stop else "success_hold" if res.success
                    else "engine_limit" if res.done else "trace_exhausted",
                    protective_stop=stop, runner_clamp_steps=clamps, engine_limit_steps=scaled,
                    policy_guard_changes=guard_changes,
                    guard_mean_abs_rad=float(np.mean(guard_errors)) if guard_errors else None,
                    guard_max_abs_rad=float(np.max(guard_errors)) if guard_errors else None,
                    trajectory_rmse_rad=float(np.sqrt(np.mean(np.square(deviations)))),
                    trajectory_max_abs_rad=float(np.abs(deviations).max()),
                    first_divergence_tick=next(iter(mismatches), None),
                    exact_match=not mismatches and len(deviations) == len(commands) and
                    bool(res.success) == (str(d["outcome"][-1]) == "success"),
                    **probe.summary())
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", nargs="+", type=Path)
    p.add_argument("--guarded", action="store_true", help="also test the visual BC serving guard")
    args = p.parse_args()
    ok = True
    for path in args.trace:
        d = read_trace(path)
        for mode in (("exact", "measured", "guarded") if args.guarded else ("exact", "measured")):
            row = replay(d, mode)
            print(json.dumps(row), flush=True)
            if mode == "exact":
                ok &= row["exact_match"]
    raise SystemExit(0 if ok else 1)
