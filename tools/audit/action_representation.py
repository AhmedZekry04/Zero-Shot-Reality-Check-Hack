"""Collect aligned tray labels, measure representation error, and replay both action streams."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import subprocess
import tempfile
import types

import numpy as np

from infra.suite import ROOT

ENGINE_REV = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
EXPERT_REV = "305d632a0158cfa842006f61085661bf6e20e4ac"
EXPERT_SKILLS_SHA256 = "07c8f13bf5e8b401f4da979d7499e6651d3a43a163bcb658f42a2b558c26d369"
MAX_DELTA = 0.05


def clean_servo(env, scratch, delta, grip):
    import mujoco
    from rc_engine.tasks.tabletop import CONTROL_DT

    mujoco.mj_copyData(scratch, env.model, env.data)
    start = env.target
    delta = np.clip(delta, -MAX_DELTA, MAX_DELTA)
    lo, hi = env.ctrl_range[:6].T
    target = np.clip(start + delta, lo, hi)
    scale, _, _ = env._speed.scale_step(start, target - start)
    if scale < 1.0:
        target = start + scale * (target - start)
    qd_des = delta / CONTROL_DT
    if scale < 1.0:
        qd_des *= scale
    control = env.grip_closed_ctrl + grip * (env.grip_open_ctrl - env.grip_closed_ctrl)
    env._drive(scratch, target, env.q_cmd, qd_des, control)
    return scratch.qpos[:6].copy()


def collect(args, skills_source=None, *, reference=False):
    import mujoco
    import rc_engine
    from rc_engine.arm_limits import safety_stop_mode

    from tools.audit.validate_expert import Probe, supported_seed, validate

    revision = (Path(rc_engine.__file__).resolve().parents[2] / "PUBLISHED_FROM").read_text()
    if ENGINE_REV not in revision.split() or safety_stop_mode() != "measure":
        raise ValueError("collection requires the pinned source engine in default measure mode")
    skills = types.ModuleType("pinned_expert_skills")
    source = skills_source if skills_source is not None else subprocess.check_output(
        ["git", "show", f"{EXPERT_REV}:policy/skills.py"], cwd=ROOT)
    if hashlib.sha256(source).hexdigest() != EXPERT_SKILLS_SHA256:
        raise ValueError("expert skills source does not match the pinned revision")
    exec(compile(source, f"{EXPERT_REV}:policy/skills.py", "exec"), skills.__dict__)

    class PairedProbe(Probe):
        def bind_model(self):
            super().bind_model()
            self.motion = skills.MotionLimiter()
            self.clean_data = mujoco.MjData(self.m)

        def ik(self, q, p_des, r_des, iters=8):
            def jacobian():
                mujoco.mj_jacSite(self.m, self.ikd, self.jacp, self.jacr, self.tip)
                return np.vstack([self.jacp[:, :6], self.jacr[:, :6]])

            return skills.safe_branch_ik(q, p_des, r_des, self.fk, jacobian,
                                         path_start=self.raw.joint_pos, iters=iters,
                                         step_limit=0.9 * MAX_DELTA)

        def step(self, dq, grip, noisy):
            step = self.steps
            clean = self.motion.step(self.q_tgt, dq, commit=False)
            next_q = clean_servo(self.env, self.clean_data, clean, grip)
            try:
                return super().step(dq, grip, noisy)
            finally:
                if self.steps == step + 1:
                    self.trace[-1].update(requested_clean=dq.copy(), safe_clean=clean,
                                          clean_next_q=next_q)

    allowed = range(51000, 51100) if reference else range(50000, 51000)
    if any(seed not in allowed for seed in args.seeds) or (reference and (args.noise or args.render)):
        raise ValueError("use the allocated seed range and a clean headless reference")
    args.out.mkdir(parents=True, exist_ok=True)
    probe = PairedProbe("bolt_to_tray", args.noise, args.render, safe_motion=True, max_steps=1200)
    try:
        for seed in args.seeds:
            if not reference and not supported_seed(probe.env, seed):
                print(f"{seed} excluded pose", flush=True)
                continue
            probe.run(seed)
            data = probe.episode_data()
            validate(data, args.render)
            data["phase"] = np.asarray(probe.phase_labels)
            same = (data["safe_clean"] == data["submitted_actions"][:, :6]).all(axis=1)
            np.testing.assert_allclose(data["clean_next_q"][same], data["post_state"][same, :6],
                                       atol=1e-14, rtol=0)
            np.testing.assert_array_equal(data["safe_clean"].astype(np.float32), data["acts"][:, :6])
            np.savez_compressed(args.out / f"{seed}.npz", **data, engine_revision=ENGINE_REV,
                                expert_revision=EXPERT_REV, phase_report=json.dumps(probe.phases.report()))
            print(f"{seed} {probe.outcome} {probe.steps} score={probe.score:.5f} "
                  f"clean-servo parity {same.sum()}/{len(same)}", flush=True)
    finally:
        probe.env.close()


def errors(command, measured):
    diff = measured - command
    total = np.abs(command).sum(axis=0)
    mean = lambda x: np.mean(x, axis=0)
    correlations = [float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None
                    for a, b in zip(command.T, measured.T, strict=True)]
    return {"rows": len(command), "mae": mean(np.abs(diff)).tolist(),
            "rmse": np.sqrt(mean(diff**2)).tolist(), "pearson": correlations,
            "magnitude_ratio": [float(a / b) if b else None
                                for a, b in zip(np.abs(measured).sum(axis=0), total, strict=True)],
            "sign_disagreement": mean(np.sign(command) != np.sign(measured)).tolist(),
            "error_quantiles": np.quantile(diff, [0.01, 0.5, 0.99], axis=0).tolist()}


def quantify(traces):
    fields = {
        "requested_to_safe": lambda d: (d["requested_clean"], d["safe_clean"]),
        "clean_command_to_clean_measured": lambda d: (d["safe_clean"], d["clean_next_q"] - d["pre_state"][:, :6]),
        "submitted_to_applied": lambda d: (d["submitted_actions"][:, :6], d["applied_target_delta"]),
        "submitted_to_actual_measured": lambda d: (d["submitted_actions"][:, :6], d["measured_joint_delta"]),
    }
    phases = np.concatenate([d["phase"] for d in traces])
    result = {}
    for label, pair in fields.items():
        pairs = [pair(d) for d in traces]
        a, b = (np.concatenate(x) for x in zip(*pairs, strict=True))
        result[label] = {
            "all": errors(a, b),
            "phases": {phase: errors(a[phases == phase], b[phases == phase]) for phase in sorted(set(phases))},
            "integrated_measured_minus_command": [(y - x).sum(axis=0).tolist() for x, y in pairs],
            "lag_pearson": {},
        }
        for delay in range(-5, 6):
            aligned = [(x[max(-delay, 0):len(x) - max(delay, 0)],
                        y[max(delay, 0):len(y) - max(-delay, 0)])
                       for x, y in pairs if len(x) > abs(delay)]
            if aligned:
                x, y = (np.concatenate(v) for v in zip(*aligned, strict=True))
                result[label]["lag_pearson"][delay] = errors(x, y)["pearson"]
    return result


def plot_error(traces, path):
    import matplotlib.pyplot as plt

    phases = np.concatenate([d["phase"] for d in traces])
    errors = np.concatenate([d["clean_next_q"] - d["pre_state"][:, :6] - d["safe_clean"] for d in traces])
    errors *= 1000
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    axes[0].boxplot(errors, showfliers=False)
    axes[0].set(xlabel="Joint index (J1–J6)", ylabel="Measured minus command (mrad)")
    labels = [phase for phase in ("approach", "descent", "grasp", "lift", "transport", "alignment", "placement")
              if phase in phases]
    axes[1].barh(labels, [np.abs(errors[phases == label]).mean() for label in labels])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Mean absolute error (mrad)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def read_trace(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def replay_pair(args):
    from rc_runner.engine_client import EngineClient
    from rc_runner.motion import clamp_action

    from infra.eval import evaluate
    from tools.audit.oracle_replay import action as wire_action, replay, replay_repo
    from tools.audit.phase_eval import PhaseTrace

    data = read_trace(args.trace)
    task, seed = str(data["task"][0]), int(data["seed"][0])
    n = len(data["step"])
    commanded = data["submitted_actions"]
    altered = np.column_stack([data["measured_joint_delta"], commanded[:, 6]])

    class MeasuredReplayClient(EngineClient):
        def reset(self, *args, **kwargs):
            payload = super().reset(*args, **kwargs)
            np.testing.assert_array_equal(payload["observation"]["proprio"]["joint_pos"],
                                          data["pre_state"][0, :6])
            self.phase = PhaseTrace(payload["simulator_state"]["audit_phases"])
            self.target = payload["simulator_state"]["target"]
            self.diffs = []
            return payload

        def step(self, episode_id, step, action, **kwargs):
            expected, _, _ = clamp_action(wire_action(altered[step]), self.target)
            assert action == expected, (step, action, expected)
            payload = super().step(episode_id, step, action, **kwargs)
            self.target = payload["simulator_state"]["target"]
            self.phase.observe(payload["simulator_state"]["audit_phases"], payload["info"])
            q = payload["observation"]["proprio"]["joint_pos"]
            self.diffs.append(np.asarray(q) - data["post_state"][step, :6])
            return payload

    a = replay(args.engine_url, args.trace, args.out / "exact", policy_port=args.policy_port)
    if "phase_report" in data:
        a.update(json.loads(data["phase_report"].item()))
    a.update(trajectory_rmse_rad=[0.0] * 6, trajectory_max_abs_rad=[0.0] * 6)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "measured.npz"
        np.savez(path, submitted_actions=altered)
        with replay_repo(ROOT, path) as repo:
            client = MeasuredReplayClient(args.engine_url)
            report = evaluate(args.engine_url, repo, repo, [task], [seed], args.out / "measured", n,
                              engine_factory=lambda _: client, policy_port=args.policy_port)
    b, = report["episodes"]
    diff = np.stack(client.diffs)
    b.update(client.phase.report(), trajectory_rmse_rad=np.sqrt(np.mean(diff**2, axis=0)).tolist(),
             trajectory_max_abs_rad=np.abs(diff).max(axis=0).tolist())
    return {"exact": a, "measured": b, "cap": n, "engine": report["engine"]}


def paired_training_data(root, out, seeds, label):
    if label not in {"measured", "commanded"}:
        raise ValueError(label)
    out.mkdir()
    shared = hashlib.sha256()
    stats = {"rows": 0, "outside_step_bound": 0, "max_abs_arm_rad": 0.0}
    for seed in seeds:
        with np.load(root / f"{seed}.npz") as data:
            if (data["engine_revision"].item() != ENGINE_REV or data["expert_revision"].item() != EXPERT_REV
                    or data["outcome"][0] != "success" or data["seed"][0] != seed
                    or data["task"][0] != "bolt_to_tray" or not 50000 <= seed < 51000):
                raise ValueError(f"unaccepted paired trace {seed}")
            acts = data["acts"]
            np.testing.assert_array_equal(acts[:, :6], data["safe_clean"].astype(np.float32))
            np.testing.assert_array_equal(acts[:, 6], data["submitted_actions"][:, 6])
            columns = {k: data[k] for k in ("imgs", "props", "eps", "instr")}
            for values in (*columns.values(), acts[:, 6]):
                shared.update(np.ascontiguousarray(values).view(np.uint8))
            if label == "measured":
                acts[:, :6] = data["clean_next_q"].astype(np.float32) - columns["props"][:, :6]
            stats["rows"] += len(acts)
            stats["outside_step_bound"] += int(np.any(np.abs(acts[:, :6]) > np.float32(MAX_DELTA), axis=1).sum())
            stats["max_abs_arm_rad"] = max(stats["max_abs_arm_rad"], float(np.abs(acts[:, :6]).max()))
            np.savez(out / f"{seed}.npz", **columns, acts=acts)
    return {**stats, "shared_columns_sha256": shared.hexdigest()}


def summarize_pilot(shards, seeds):
    result = {}
    speed_limits = {"tcp_speed", "elbow_speed"}
    for label in ("measured", "commanded"):
        for train_seed in (0, 1):
            reports = [r for r in shards if (r["label"], r["train_seed"]) == (label, train_seed)]
            rows = sorted((r for report in reports for r in report["episodes"]), key=lambda r: r["seed"])
            if [r["seed"] for r in rows] != sorted(seeds) or any(
                    r["failure_code"] or r["score"] is None for r in rows):
                raise ValueError(f"incomplete or invalid evaluation for {label}-{train_seed}")
            if any(r["engine"]["safety_stop"] != "measure" or r["max_steps"] != 1200 for r in reports):
                raise ValueError("use default engine safety mode and the full judged step budget")
            failed = [r for r in rows if not r["success"]]
            picked = [r for r in rows if r["pickup"]]
            n = len(rows)
            steps = sum(r["steps"] for r in rows)
            clamps = Counter()
            for row in rows:
                clamps.update({f"{limit}/{joint}": count for limit, joints in row["clamps"].items()
                               for joint, count in joints.items() if limit not in speed_limits})
            comparisons = [r["expert_deviation"]["first_sustained"] for r in rows]
            divergent = [r for r in comparisons if r is not None]
            phases = rows[0]["phase_steps"]
            result[f"{label}-{train_seed}"] = {
                "episodes": n,
                "successes": n - len(failed),
                "partial_successes": sum(r["max_goals_met"] > 0 for r in failed),
                "score_mean": float(np.mean([r["score"] for r in rows])),
                "grasps": sum(r["grasp"] for r in rows),
                "pickups": len(picked),
                "placed_given_pickup": sum(r["success"] for r in picked) / len(picked) if picked else None,
                "lift_max_mm": 1000 * max(r["max_lift_m"] for r in rows),
                "lift_median_mm": 1000 * float(np.median([r["max_lift_m"] for r in rows])),
                "protective_stops": dict(Counter(r["protective_stop"]["limit"] for r in rows if r["protective_stop"])),
                "end_reasons": dict(Counter(r["end_reason"] or "success" for r in rows)),
                "episodes_with_clips": sum(bool(r["clamps"].keys() - speed_limits) for r in rows),
                "clamps": dict(clamps),
                "speed_scaled": {k: sum(sum(r["clamps"].get(k, {}).values()) for r in rows)
                                 for k in sorted(speed_limits)},
                "clip_hits_per_100_steps": 100 * sum(clamps.values()) / steps,
                "length_mean": steps / n,
                "length_range": [min(r["steps"] for r in rows), max(r["steps"] for r in rows)],
                "act_p50_p95_ms": np.quantile([x for r in reports for x in r["act_samples_ms"]], [0.5, 0.95]).tolist(),
                "eval_gpus": sorted({r["gpu"] for r in reports}),
                "phase_steps": {p: sum(r["phase_steps"][p] for r in rows) for p in phases},
                "failed_last_phase": dict(Counter(r["last_phase"] for r in failed)),
                "first_action_mae_mmrad": 1000 * float(np.median(
                    [r["expert_deviation"]["first_action_mae_rad"] for r in rows])),
                "divergent_episodes": len(divergent),
                "divergence_steps": [min(d["step"] for d in divergent),
                                     float(np.median([d["step"] for d in divergent])),
                                     max(d["step"] for d in divergent)] if divergent else None,
                "divergence_expert_phase": dict(Counter(d["expert_phase"] for d in divergent)),
            }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    recorder = commands.add_parser("collect")
    recorder.add_argument("--seeds", type=int, nargs="+", required=True)
    recorder.add_argument("--noise", type=float, default=0.0)
    recorder.add_argument("--render", action="store_true")
    recorder.add_argument("--out", type=Path, required=True)
    analysis = commands.add_parser("quantify")
    analysis.add_argument("traces", type=Path, nargs="+")
    analysis.add_argument("--plot", type=Path)
    comparison = commands.add_parser("replay")
    comparison.add_argument("trace", type=Path)
    comparison.add_argument("--engine-url", required=True)
    comparison.add_argument("--policy-port", type=int, required=True)
    comparison.add_argument("--out", type=Path, required=True)
    summary = commands.add_parser("summarize-pilot")
    summary.add_argument("evaluation", type=Path)
    summary.add_argument("collection", type=Path)
    args = ap.parse_args()
    if args.command == "collect":
        collect(args)
    elif args.command == "quantify":
        traces = [read_trace(path) for path in args.traces]
        if args.plot:
            plot_error(traces, args.plot)
        print(json.dumps(quantify(traces), indent=2))
    elif args.command == "replay":
        print(json.dumps(replay_pair(args), indent=2))
    else:
        seeds = [r["seed"] for r in json.loads(args.collection.read_text())["heldout"]]
        shards = [json.loads(line) for line in args.evaluation.read_text().splitlines()]
        print(json.dumps(summarize_pilot(shards, seeds), indent=2))


if __name__ == "__main__":
    main()
