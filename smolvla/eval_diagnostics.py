"""Read-only simulator diagnostics for held-out tabletop evaluations."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

VERSION = "tabletop-manipulation-v1"
LIFT_M = 0.02
PICKUP_STEPS = 5
DROP_STEPS = 3


def require_protective_stop(build):
    if (build or {}).get("safety_stop") != "enforce":
        raise ValueError("scored SmolVLA evaluation requires engine protective stops")


def evaluation_prefix(settings, requested):
    if settings.get("feedback_prefix"):
        return settings.get("prefix", 8)
    return requested or settings.get("prefix", 8)


def require_tray_feedback(settings, tray_transport):
    if tray_transport and not settings.get("feedback_prefix"):
        raise ValueError("tray transport requires a feedback checkpoint")


@dataclass
class TargetTrace:
    grasp_success: bool = False
    pickup_success: bool = False
    max_lift_m: float = 0.0
    placement_success: bool = False
    dropped: bool = False
    transport_steps: int = 0
    held_steps: int = 0
    lift_streak: int = 0
    loss_streak: int = 0
    released_at_goal: bool = False

    def sample(self, held, lift_m, released_at_goal, placed):
        self.grasp_success |= held
        self.max_lift_m = max(self.max_lift_m, lift_m)
        self.placement_success = placed
        if self.pickup_success and not self.released_at_goal:
            if released_at_goal:
                self.released_at_goal = True
            else:
                self.transport_steps += 1
                self.held_steps += held
                self.loss_streak = 0 if held else self.loss_streak + 1
                self.dropped |= self.loss_streak >= DROP_STEPS
        self.lift_streak = self.lift_streak + 1 if held and lift_m >= LIFT_M else 0
        self.pickup_success |= self.lift_streak >= PICKUP_STEPS

    def failure_stage(self):
        if not self.grasp_success:
            return "no_grasp"
        if not self.pickup_success:
            return "no_pickup"
        return "dropped" if self.dropped else "misplaced"

    def report(self):
        return {
            "grasp_success": self.grasp_success, "pickup_success": self.pickup_success,
            "max_lift_m": self.max_lift_m, "placement_success": self.placement_success,
            "dropped": self.dropped, "transport_steps": self.transport_steps, "held_steps": self.held_steps,
            "transport_retention": self.held_steps / self.transport_steps if self.transport_steps else None,
        }


def read_diagnostics(stream):
    episodes = {}
    for line in stream:
        episode_id, step, samples = json.loads(line)
        if step == 0:
            episodes[episode_id] = (0, {name: TargetTrace() for name in samples})
            continue
        previous, targets = episodes[episode_id]
        if step != previous + 1 or samples.keys() != targets.keys():
            raise ValueError(f"incomplete diagnostic trace for episode {episode_id} at step {step}")
        for name, sample in samples.items():
            targets[name].sample(*sample)
        episodes[episode_id] = (step, targets)
    return episodes


def episode_diagnostics(trace, row):
    stop = row.get("protective_stop")
    if stop or row["end_reason"] == "protective_stop":
        stage = "protective_stop:" + (stop or {}).get("limit", "unknown")
    elif row["failure_code"] and row["failure_code"] not in ("policy_timeout", "episode_timeout"):
        stage = "protocol_error"
    elif row["success"]:
        stage = None
    else:
        stage = "timeout"
    report = {"definition": VERSION, "full_task_completion": row["success"],
              "protective_stop": stop, "failure_stage": stage, "targets": None,
              "pickup_success": None, "placement_success": None}
    if trace is None or not row["steps"]:
        return report
    steps, targets = trace
    if steps != row["steps"]:
        raise ValueError(f"diagnostic trace length {steps} differs from official steps {row['steps']}")
    if stage == "timeout" and not row["failure_code"] and row["end_reason"] != "act_budget_exceeded":
        unmet = {target.failure_stage() for target in targets.values() if not target.placement_success}
        report["failure_stage"] = next(
            (name for name in ("no_grasp", "no_pickup", "dropped", "misplaced") if name in unmet), "timeout"
        )
    report["targets"] = {name: target.report() for name, target in targets.items()}
    report["pickup_success"] = all(target.pickup_success for target in targets.values())
    report["placement_success"] = all(target.placement_success for target in targets.values())
    return report


def target_samples(env, pad_indices, start_heights):
    contacts = dict.fromkeys(start_heights, 0)
    for contact in env.data.contact[:env.data.ncon]:
        a, b = int(contact.geom1), int(contact.geom2)
        if b in pad_indices:
            a, b = b, a
        if a in pad_indices and (part := env._geom_part.get(b)) in contacts:
            contacts[part] |= pad_indices[a]
    goals = {name: [] for name in start_heights}
    for state in env.last_eval.goals:
        goals[state.goal.part].append(state)
    return {
        name: [contacts[name] == 3, float(env.data.xpos[env.part_body[name], 2]) - z,
               any(state.pose_ok and state.released for state in goals[name]),
               all(state.met for state in goals[name])]
        for name, z in start_heights.items()
    }


def observe_engine(stream, serve):
    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks.tabletop import TabletopEnv

    reset = EpisodeManager.reset
    step = TabletopEnv.step
    active = None
    episode_id = None
    pads = {}
    heights = {}

    def record(step_number, samples):
        stream.write(json.dumps([episode_id, step_number, samples], separators=(",", ":")) + "\n")

    def observed_reset(manager, body):
        nonlocal active, episode_id, pads, heights
        active = None
        result = reset(manager, body)
        env = manager.env
        if isinstance(env, TabletopEnv):
            episode_id = result["episode_id"]
            pads = {env.model.geom("gripper/left_pad1").id: 1, env.model.geom("gripper/right_pad1").id: 2}
            heights = {goal.part: float(env.data.xpos[env.part_body[goal.part], 2]) for goal in env.task.goals}
            record(0, list(heights))
            active = env
        return result

    def observed_step(env, action):
        result = step(env, action)
        if env is active:
            record(env.step_count, target_samples(env, pads, heights))
        return result

    with patch.object(EpisodeManager, "reset", observed_reset), patch.object(TabletopEnv, "step", observed_step):
        serve()


def main():
    from rc_engine.__main__ import main as serve

    with os.fdopen(int(os.environ.pop("SMOLVLA_DIAGNOSTIC_FD")), "w", buffering=1) as stream:
        if motion := os.environ.get("SMOLVLA_MOTION_TRACE"):
            from smolvla.motion_trace import trace_engine

            with Path(motion).open("w", buffering=1) as trace:
                observe_engine(stream, lambda: trace_engine(trace))
        else:
            observe_engine(stream, serve)


if __name__ == "__main__":
    main()
