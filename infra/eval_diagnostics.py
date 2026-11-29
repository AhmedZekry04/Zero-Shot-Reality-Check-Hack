"""Read-only simulator diagnostics for held-out tabletop evaluations."""
from __future__ import annotations

import json
from dataclasses import dataclass
from unittest.mock import patch

VERSION = "tabletop-manipulation-v1"
LIFT_M = 0.02
PICKUP_STEPS = 5
DROP_STEPS = 3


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
            "grasp_success": self.grasp_success,
            "pickup_success": self.pickup_success,
            "max_lift_m": self.max_lift_m,
            "placement_success": self.placement_success,
            "dropped": self.dropped,
            "transport_steps": self.transport_steps,
            "held_steps": self.held_steps,
            "transport_retention": self.held_steps / self.transport_steps if self.transport_steps else None,
        }


def read_diagnostics(stream):
    episodes = {}
    for line in stream:
        episode_id, step, samples, protective_stop = json.loads(line)
        if step == 0:
            episodes[episode_id] = {
                "steps": 0,
                "targets": {name: TargetTrace() for name in samples},
                "protective_stop": protective_stop,
            }
            continue
        trace = episodes[episode_id]
        targets = trace["targets"]
        if step != trace["steps"] + 1 or samples.keys() != targets.keys():
            raise ValueError(f"incomplete diagnostic trace for episode {episode_id} at step {step}")
        for name, sample in samples.items():
            targets[name].sample(*sample)
        trace["steps"] = step
        trace["protective_stop"] = protective_stop or trace["protective_stop"]
    return episodes


def episode_diagnostics(trace, row):
    stop = row.get("protective_stop") or (trace or {}).get("protective_stop")
    if stop or row["end_reason"] == "protective_stop":
        stage = "protective_stop:" + (stop or {}).get("limit", "unknown")
    elif row["failure_code"] and row["failure_code"] not in ("policy_timeout", "episode_timeout"):
        stage = "protocol_error"
    elif row["success"]:
        stage = None
    else:
        stage = "timeout"
    report = {
        "definition": VERSION,
        "full_task_completion": row["success"],
        "protective_stop": stop,
        "failure_stage": stage,
        "targets": None,
        "pickup_success": None,
        "placement_success": None,
    }
    if trace is None or not row["steps"]:
        return report
    steps, targets = trace["steps"], trace["targets"]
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
        geom_a, geom_b = int(contact.geom1), int(contact.geom2)
        if geom_b in pad_indices:
            geom_a, geom_b = geom_b, geom_a
        if geom_a in pad_indices and (part := env._geom_part.get(geom_b)) in contacts:
            contacts[part] |= pad_indices[geom_a]
    goals = {name: [] for name in start_heights}
    for state in env.last_eval.goals:
        goals[state.goal.part].append(state)
    return {
        name: [
            contacts[name] == 3,
            float(env.data.xpos[env.part_body[name], 2]) - start_height,
            any(state.pose_ok and state.released for state in goals[name]),
            all(state.met for state in goals[name]),
        ]
        for name, start_height in start_heights.items()
    }


def oracle_snapshot(env, seed):
    parts = {}
    bolts = {}
    sku_to_name = {}
    for task_part in env.task.parts:
        name, part = task_part.name, task_part.part
        position, rotation = env.part_pose(name)
        sku_to_name[part.part_id] = name
        parts[name] = {
            "sku": part.part_id,
            "position": position.tolist(),
            "rotation": rotation.reshape(3, 3).tolist(),
        }
        if part.shape == "bolt":
            bolts[name] = {key: value.tolist() for key, value in env.bolt_points(name).items()}
    slots = env._tray_slots()
    seated_poses = {}
    goals = []
    for goal in env.task.goals:
        part = env.task.part(goal.part).part
        position, quaternion = env.seated_pose(goal, *slots.get(goal.part, (0, 1)))
        seated_poses[part.part_id] = {
            "position": position.tolist(),
            "quaternion": quaternion.tolist(),
        }
        goals.append({
            "part": part.part_id,
            "name": goal.part,
            "seat": goal.seat,
            "on": goal.on,
            "pose": goal.pose,
        })
    fixture = env.fixture_pose
    seat_data = {
        name: {
            "kind": seat.kind,
            "xy": list(seat.xy),
            "floor_z": float(seat.floor_z),
            "top_z": float(seat.top_z),
            "yaw": float(seat.yaw),
            "flat_normal_yaw": float(seat.flat_normal_yaw),
            "half": list(seat.half),
        }
        for name, seat in env.seats.items()
    }
    return {
        "seed": int(seed),
        "step": int(env.step_count),
        "fixture_pose": [float(fixture.x), float(fixture.y), float(fixture.yaw)],
        "part_poses": parts,
        "bolt_points": bolts,
        "sku_to_name": sku_to_name,
        "seats": seat_data,
        "seated_poses": seated_poses,
        "goals": goals,
        "ordered": bool(env.task.ordered),
        "engine_target_q": env.target.tolist(),
        "engine_measured_q": env.data.qpos[:6].tolist(),
    }


def observe_engine(stream, serve, *, include_oracle=False):
    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks.tabletop import TabletopEnv

    reset = EpisodeManager.reset
    episode_step = EpisodeManager.step
    step = TabletopEnv.step
    active = None
    episode_id = None
    seed = None
    pads = {}
    heights = {}

    def record(step_number, samples, protective_stop):
        stream.write(json.dumps([episode_id, step_number, samples, protective_stop],
                                separators=(",", ":")) + "\n")

    def observed_reset(manager, body):
        nonlocal active, episode_id, seed, pads, heights
        active = None
        result = reset(manager, body)
        env = manager.env
        if isinstance(env, TabletopEnv):
            episode_id = result["episode_id"]
            seed = body["seed"]
            pads = {
                env.model.geom("gripper/left_pad1").id: 1,
                env.model.geom("gripper/right_pad1").id: 2,
            }
            heights = {
                goal.part: float(env.data.xpos[env.part_body[goal.part], 2])
                for goal in env.task.goals
            }
            active = env
            record(0, list(heights), None)
            if include_oracle:
                result = attach_oracle(manager, result)
        return result

    def attach_oracle(manager, result):
        payload = {
            **result,
            "observation": {
                **result["observation"],
                "_debug_oracle": oracle_snapshot(manager.env, seed),
            },
        }
        manager.last_payload = payload
        return payload

    def observed_step(env, action):
        result = step(env, action)
        if env is active:
            record(env.step_count, target_samples(env, pads, heights), env.protective_stop)
        return result

    def observed_episode_step(manager, body):
        result = episode_step(manager, body)
        if include_oracle and manager.env is active and isinstance(manager.env, TabletopEnv):
            result = attach_oracle(manager, result)
        return result

    with (patch.object(EpisodeManager, "reset", observed_reset),
          patch.object(EpisodeManager, "step", observed_episode_step),
          patch.object(TabletopEnv, "step", observed_step)):
        serve()
