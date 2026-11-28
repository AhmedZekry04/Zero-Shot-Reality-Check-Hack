"""Public/mock phase metrics; the probe never adds fields to policy observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from infra.suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, ROOT

PHASES = ("approach", "descent", "grasp", "lift", "transport", "alignment", "placement")


def sample(env):
    pads = {int(env.model.geom(f"gripper/{side}_pad1").id) for side in ("left", "right")}
    touching = {}
    for contact in env.data.contact[:env.data.ncon]:
        pair = (int(contact.geom1), int(contact.geom2))
        for finger, other in (pair, pair[::-1]):
            name = env._geom_part.get(other)
            if finger in pads and name is not None:
                touching.setdefault(name, set()).add(finger)
    evaluation = env.last_eval
    goals = {g.goal.part: g for g in evaluation.goals} if evaluation is not None else {}
    grip = float(env.data.ctrl[env.grip_act])
    closed = abs(grip - env.grip_closed_ctrl) < abs(grip - env.grip_open_ctrl)
    return {
        "ee": env.data.site_xpos[env.tip].tolist(),
        "closed": closed,
        "parts": {
            g.part: {
                "pos": env.part_pose(g.part)[0].tolist(),
                "two_pads": len(touching.get(g.part, ())) == 2,
                "met": goals[g.part].met if g.part in goals else False,
                "pose_ok": goals[g.part].pose_ok if g.part in goals else False,
                "distance": goals[g.part].distance if g.part in goals else None,
            }
            for g in env.task.goals
        },
        "goals_met": evaluation.counted if evaluation is not None else 0,
    }


def diagnostic_engine(port, tasks):
    import signal

    from rc_engine.packs import load_packs
    from rc_engine.server import EngineServer
    from rc_engine.tasks import builtin_catalog

    catalog = builtin_catalog()
    load_packs(PACK, catalog)

    def factory(task):
        env = catalog.make(task)
        snapshot = env.replay_snapshot

        def with_metrics():
            return {**snapshot(), "audit_phases": sample(env)}

        env.replay_snapshot = with_metrics
        return env

    with EngineServer(("127.0.0.1", port), tasks, factory=factory) as server:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


class PhaseTrace:
    def __init__(self, start):
        self.start = start
        self.previous = start
        self.parts = {name: {"grasp": False, "pickup": False, "lift_m": 0.0}
                      for name in start["parts"]}
        self.counts = Counter()
        self.phase = None
        self.max_goals_met = 0
        self.stop = None

    def observe(self, state, info):
        ee = np.asarray(state["ee"])
        dz = ee[2] - self.previous["ee"][2]
        for name, p in state["parts"].items():
            metrics = self.parts[name]
            rise = p["pos"][2] - self.start["parts"][name]["pos"][2]
            grasp = p["two_pads"] and state["closed"]
            metrics["grasp"] |= grasp
            metrics["pickup"] |= grasp and rise >= 0.03
            metrics["lift_m"] = max(metrics["lift_m"], rise)
        candidates = [(name, p) for name, p in state["parts"].items() if not p["met"]] or list(state["parts"].items())
        name, part = min(candidates, key=lambda pair: (not pair[1]["two_pads"],
                                                       np.linalg.norm(ee - pair[1]["pos"])))
        rise = part["pos"][2] - self.start["parts"][name]["pos"][2]
        close = float(np.linalg.norm(ee - part["pos"])) <= 0.10
        near_seat = part["distance"] is not None and part["distance"] <= 0.10
        if part["pose_ok"] or state["goals_met"] > self.previous["goals_met"]:
            phase = "placement"
        elif state["closed"] and (part["two_pads"] or close):
            if near_seat and self.parts[name]["pickup"]:
                phase = "alignment"
            elif rise >= 0.03 and self.parts[name]["pickup"]:
                phase = "lift" if dz > 0.002 else "transport"
            elif part["two_pads"] and dz > 0.002:
                phase = "lift"
            else:
                phase = "grasp"
        elif close and dz < 0:
            phase = "descent"
        else:
            phase = "approach"
        self.phase = phase
        self.counts[phase] += 1
        self.previous = state
        self.max_goals_met = max(self.max_goals_met, state["goals_met"])
        self.stop = info.get("protective_stop") or self.stop

    def report(self):
        return {
            "phase_steps": {name: self.counts[name] for name in PHASES},
            "last_phase": self.phase,
            "parts": self.parts,
            "grasp": any(p["grasp"] for p in self.parts.values()),
            "pickup": any(p["pickup"] for p in self.parts.values()),
            "max_lift_m": max((p["lift_m"] for p in self.parts.values()), default=0.0),
            "max_goals_met": self.max_goals_met,
            "protective_stop": self.stop,
        }


class ExpertDeviation:
    def __init__(self, trace):
        self.trace = trace
        self.run = 0
        self.first = None
        self.first_action_mae = None

    def observe(self, step, action, joints, phase):
        if step >= len(self.trace["post_state"]):
            return
        if step == 0:
            self.first_action_mae = float(np.mean(np.abs(action - self.trace["submitted_actions"][0, :6])))
        deviation = float(np.max(np.abs(joints - self.trace["post_state"][step, :6])))
        if deviation < 0.05:
            self.run = 0
            return
        if not self.run:
            self.candidate = {"step": step, "expert_phase": str(self.trace["phase"][step]),
                              "policy_phase": phase, "max_joint_error_rad": deviation}
        self.run += 1
        if self.run == 5 and self.first is None:
            self.first = self.candidate

    def report(self):
        return {"first_action_mae_rad": self.first_action_mae, "first_sustained": self.first}


def evaluate_phases(engine_url, weights, tasks, seeds, out, max_steps, sdk=False, ablation=None, policy_port=8080,
                    *, references=None, timing_samples=False):
    from rc_runner.engine_client import EngineClient

    from infra.eval import evaluate
    from tools.audit.oracle_replay import sdk_command

    traces, deviations = {}, {}

    class PhaseClient(EngineClient):
        def reset(self, task_id, seed, **options):
            payload = super().reset(task_id, seed, **options)
            self.trace = PhaseTrace(payload["simulator_state"]["audit_phases"])
            traces[task_id, seed] = self.trace
            self.deviation = None
            if references is not None:
                reference = references[task_id, seed]
                np.testing.assert_allclose(payload["observation"]["proprio"]["joint_pos"],
                                           reference["pre_state"][0, :6], atol=1e-12, rtol=0)
                self.deviation = deviations[task_id, seed] = ExpertDeviation(reference)
            if ablation is not None:
                ablation.episodes[payload["episode_id"]] = task_id, seed
            return payload

        def step(self, episode_id, step, action, **options):
            payload = super().step(episode_id, step, action, **options)
            self.trace.observe(payload["simulator_state"]["audit_phases"], payload["info"])
            if self.deviation is not None:
                self.deviation.observe(step, np.asarray(action["values"]),
                                       np.asarray(payload["observation"]["proprio"]["joint_pos"]),
                                       self.trace.phase)
            return payload

    command = sdk_command(ROOT, "policy.bc:BCPolicy") if sdk else None
    result = evaluate(engine_url, ROOT, weights, tasks, seeds, out, max_steps, engine_factory=PhaseClient,
                      policy_command=command, policy_factory=None if ablation is None else ablation.client,
                      policy_port=policy_port, timing_samples=timing_samples)
    for row in result["episodes"]:
        trace = traces.get((row["task"], row["seed"]))
        row.update(trace.report() if trace else {})
        if deviation := deviations.get((row["task"], row["seed"])):
            row["expert_deviation"] = deviation.report()
        if ablation is not None:
            row["action_divergence"] = ablation.divergence(row["task"], row["seed"])
    result["phase_summary"] = {}
    for task in tasks:
        rows = [row for row in result["episodes"] if row["task"] == task and "pickup" in row]
        if rows:
            clamps = defaultdict(Counter)
            for row in rows:
                for limit, joints in row["clamps"].items():
                    clamps[limit].update(joints)
            result["phase_summary"][task] = {
                "episodes": len(rows),
                "grasp_success_rate": sum(row["grasp"] for row in rows) / len(rows),
                "pickup_success_rate": sum(row["pickup"] for row in rows) / len(rows),
                "max_lift_m": max(row["max_lift_m"] for row in rows),
                "safety_stops": sum(row["protective_stop"] is not None for row in rows),
                "stop_limits": dict(Counter(row["protective_stop"]["limit"] for row in rows
                                            if row["protective_stop"] is not None)),
                "clamps": {limit: dict(joints) for limit, joints in clamps.items()},
                "end_reasons": dict(Counter(row["end_reason"] or ("success" if row["success"] else "failed")
                                            for row in rows)),
            }
    return result


def main():
    from rc_runner.practice import parse_seeds

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=int, metavar="PORT")
    parser.add_argument("--engine-url", default="http://127.0.0.1:8090")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tasks", default=",".join(PUBLIC + MOCK))
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--policy-port", type=int, default=8080)
    parser.add_argument("--sdk", action="store_true")
    args = parser.parse_args()
    if args.serve is not None:
        diagnostic_engine(args.serve, args.tasks.split(","))
    else:
        if args.weights is None or args.out is None:
            parser.error("--weights and --out are required")
        result = evaluate_phases(args.engine_url, args.weights, args.tasks.split(","), parse_seeds(args.seeds),
                                 args.out, args.max_steps, args.sdk, policy_port=args.policy_port)
        (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
