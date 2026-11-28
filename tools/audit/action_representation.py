"""Collect aligned tray labels, measure representation error, and replay both action streams."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess
import tempfile
import types

import numpy as np

from infra.suite import ROOT

ENGINE_REV = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
EXPERT_REV = "305d632a0158cfa842006f61085661bf6e20e4ac"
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


def collect(args):
    import mujoco
    import rc_engine
    from rc_engine.arm_limits import safety_stop_mode

    from tools.audit.validate_expert import Probe, supported_seed, validate

    revision = (Path(rc_engine.__file__).resolve().parents[2] / "PUBLISHED_FROM").read_text()
    if ENGINE_REV not in revision.split() or safety_stop_mode() != "measure":
        raise ValueError("collection requires the pinned source engine in default measure mode")
    skills = types.ModuleType("pinned_expert_skills")
    source = subprocess.check_output(["git", "show", f"{EXPERT_REV}:policy/skills.py"], cwd=ROOT)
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

    if any(not 50000 <= seed <= 50999 for seed in args.seeds):
        raise ValueError("use the allocated experiment seed range 50000–50999")
    args.out.mkdir(parents=True, exist_ok=True)
    probe = PairedProbe("bolt_to_tray", args.noise, args.render, safe_motion=True, max_steps=1200)
    try:
        for seed in args.seeds:
            if not supported_seed(probe.env, seed):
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
    args = ap.parse_args()
    if args.command == "collect":
        collect(args)
    elif args.command == "quantify":
        traces = [read_trace(path) for path in args.traces]
        if args.plot:
            plot_error(traces, args.plot)
        print(json.dumps(quantify(traces), indent=2))
    else:
        print(json.dumps(replay_pair(args), indent=2))


if __name__ == "__main__":
    main()
