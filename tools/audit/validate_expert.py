"""Run a bounded public expert seed sweep or render a subset on the same noise stream."""
import argparse
import csv
import json
from pathlib import Path
import traceback

import numpy as np
from rc_engine.schema import parse_action

from tools.expert import Expert
from tools.audit.phase_eval import PhaseTrace, sample


def supported_seed(env, seed):
    env._use_variant(env.task_def.variant_index(seed))
    _, layout = env._draw_episode(seed, "public", None)
    return all(layout[g.part].pose not in {"leaning", "on_edge"} for g in env.task.goals)


class Probe(Expert):
    def __init__(self, task, noise, render, safe_motion=False, max_steps=900):
        super().__init__(task, noise, record=render, debug=False, headless=not render, audit_trace=True,
                         safe_motion=safe_motion, max_steps=max_steps)
        self.reset = self.env.reset
        self.env.reset = self.observe_reset

    def observe_reset(self, seed, options):
        raw = self.reset(seed, options)
        _, layout = self.env._draw_episode(seed, "public", None)
        self.initial = {
            g.part: {"shape": self.env._parts[g.part].part.shape, "pose": layout[g.part].pose,
                     "engine_lying_at_reset": self.env._lying(g.part)}
            for g in self.env.task.goals
        }
        self.grasps = {}
        self.phases = PhaseTrace(sample(self.env))
        self.phase_labels = []
        return raw

    def step(self, dq, grip, noisy):
        step = self.steps
        try:
            return super().step(dq, grip, noisy)
        finally:
            if self.steps == step + 1:
                self.phase_labels.append(self.phases.phase or "approach")
                self.phases.observe(sample(self.env), {"protective_stop": self.protective_stop})

    def pick(self, name, **kwargs):
        before = self.env.part_pose(name)[0]
        try:
            return super().pick(name, **kwargs)
        finally:
            after = self.env.part_pose(name)[0]
            self.grasps[name] = {
                "lift_m": round(float(after[2] - before[2]), 4),
                "distance_from_palm_m": round(float(np.linalg.norm(after - self.palm()[0])), 4),
            }


def validate(data, render):
    n = len(data["acts"])
    assert n and np.array_equal(data["step"], np.arange(n))
    assert np.array_equal(np.flatnonzero(data["terminal"]), [n - 1])
    assert np.array_equal(np.flatnonzero(data["protective_stop"]),
                          [n - 1] if data["outcome"][0] == "stop" else [])
    for key in ("eps", "seed", "task", "outcome", "instr", "noise", "end_reason"):
        assert len(np.unique(data[key])) == 1
    for key in ("pre_state", "post_state"):
        state = data[key]
        assert state.shape == (n, 20) and np.isfinite(state).all()
        assert ((0 <= state[:, 6]) & (state[:, 6] <= 1)).all()
        np.testing.assert_allclose(np.linalg.norm(state[:, -4:], axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(data["pre_state"][1:], data["post_state"][:-1])
    np.testing.assert_array_equal(data["props"], data["pre_state"][:, :7].astype(np.float32))
    np.testing.assert_array_equal(data["measured_joint_delta"],
                                  data["post_state"][:, :6] - data["pre_state"][:, :6])
    np.testing.assert_allclose(data["target_before"][1:],
                               (data["target_before"] + data["applied_target_delta"])[:-1], atol=1e-14, rtol=0)
    assert np.isfinite(data["applied_target_delta"]).all()
    assert (np.abs(data["applied_target_delta"]) <= 0.05 + 1e-14).all()
    for key in ("acts", "submitted_actions"):
        actions = data[key]
        assert actions.shape == (n, 7)
        assert np.isin(actions[:, 6], (0.0, 1.0)).all()
        for row in actions:
            values = row.tolist()
            parsed, = parse_action({"type": "joint_delta", "values": values[:6], "gripper": values[6]})
            np.testing.assert_array_equal(np.asarray((*parsed.values, parsed.gripper), dtype=row.dtype), row,
                                          err_msg=key)
    np.testing.assert_array_equal(data["acts"][:, 6], data["submitted_actions"][:, 6])
    if data["noise"][0] == 0:
        np.testing.assert_array_equal(data["acts"], data["submitted_actions"].astype(np.float32))
    if render:
        assert data["imgs"].shape == (n, 54, 96, 9) and data["imgs"].dtype == np.uint8
        for cam in range(3):
            views = data["imgs"][..., cam * 3:(cam + 1) * 3]
            assert np.ptp(views[0]) > 0 and np.any(views[1:] != views[:-1])
    else:
        assert "imgs" not in data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["bolt_to_tray", "bolt_and_nut_to_fixture"])
    ap.add_argument("--noise", required=True, type=float)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", type=Path, help="render a sweep and compare its nonimage traces")
    ap.add_argument("--render", action="store_true", help="include pre-action camera frames")
    ap.add_argument("--supported-only", action="store_true", help="omit leaning bolts and edge-standing nuts")
    ap.add_argument("--safe-motion", action="store_true")
    ap.add_argument("--max-steps", type=int, default=900)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    render = args.render or args.replay is not None
    ex = Probe(args.task, args.noise, render, args.safe_motion, args.max_steps)
    noise_tag = f"{args.noise:.2f}"
    stem = f"{args.task}_{noise_tag}"
    rows = []
    for seed in args.seeds:
        if args.supported_only and not supported_seed(ex.env, seed):
            print(f"{stem}_{seed} excluded start pose", flush=True)
            continue
        name = f"{stem}_{seed}"
        row = dict(task=args.task, noise=args.noise, seed=seed, outcome="", steps=0, score="",
                   counted="", end_reason="", stop_limit="", initial="", grasps="", final_goals="",
                   decoys_clear="", execution_error="", validation_error="", data_file="")
        try:
            ex.run(seed)
            evaluation = ex.env.last_eval
            row.update(outcome=ex.outcome, steps=ex.steps, score=ex.score, counted=evaluation.counted,
                       end_reason=ex.end_reason, stop_limit=(ex.protective_stop or {}).get("limit", ""),
                       initial=json.dumps(ex.initial),
                       grasps=json.dumps(ex.grasps),
                       final_goals=json.dumps({g.goal.part: {
                           "met": g.met, "pose_ok": g.pose_ok, "released": g.released, "at_rest": g.at_rest,
                           "wrong_seat": g.wrong_seat, "distance_m": round(g.distance, 4),
                       } for g in evaluation.goals}), decoys_clear=evaluation.decoys_clear)
        except Exception as exc:
            row.update(outcome="execution_error", execution_error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            try:
                data = ex.episode_data()
                data["phase"] = np.asarray(ex.phase_labels)
                validate(data, render)
                if args.replay:
                    with np.load(args.replay / f"{name}.npz") as original:
                        for key in original.files:
                            np.testing.assert_array_equal(data[key], original[key], err_msg=key)
                row["data_file"] = f"{name}.npz"
                np.savez(args.out / row["data_file"], **data)
            except Exception as exc:
                row["validation_error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
        rows.append(row)
        print(name, row["outcome"], row["steps"], row["initial"],
              row["validation_error"] or row["execution_error"], flush=True)
    if rows:
        with (args.out / f"{stem}_{args.seeds[0]}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ex.env.close()
    if any(row["execution_error"] or row["validation_error"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
