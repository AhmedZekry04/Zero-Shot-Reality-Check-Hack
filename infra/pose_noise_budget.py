"""Measure pose-error tolerance of the safe expert; inject noise into reads, not simulation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
from zlib import crc32

import mujoco
import numpy as np
from rc_engine.cameras import frame_size
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

from infra.suite import MOCK, PACK, PUBLIC
from policy.camera_geometry import CAMERAS, camera_rig, triangulate
from policy import skills
from policy.skills import ROBOT_HOME_Q, yaw
from tools.check_camera_geometry import BASE, engine_projection
from tools.expert import Expert

TASKS = PUBLIC + MOCK
POSITION = (0, 2, 5, 10)
YAW = (0, 3, 10)
LEVELS = tuple(product(POSITION, YAW))
TRIPOD = (-1, -1)
FIRST_SEED, REPS = 50100, 16
MAX_STEPS = 1200
SAFETY_MODE = "measure"  # a4979fc always enforces the box, joint and speed stops; force is telemetry only.


@dataclass(frozen=True)
class Bias:
    translation: np.ndarray
    angle: float

    def apply(self, position, rotation, pivot=None):
        r = yaw(self.angle)
        if pivot is not None:
            position = pivot + r @ (position - pivot)
        return position + self.translation, r @ rotation

    def describe(self):
        return [*(self.translation * 1000).tolist(), float(np.rad2deg(self.angle))]


def gaussian_biases(task, seed, names, pos_mm, yaw_deg):
    rng = np.random.default_rng([seed, pos_mm, yaw_deg, crc32(task.encode())])
    samples = rng.standard_normal((len(names), 4))
    return {name: Bias(row[:3] * pos_mm / 1000, np.deg2rad(row[3] * yaw_deg))
            for name, row in zip(names, samples, strict=True)}


def fit_tripod_bias(origin, rotation, distance, actual, nominal):
    local = distance * np.r_[np.eye(3), -np.eye(3)]
    points = np.vstack((origin, origin + local @ rotation.T))
    pixels, masks = [], []
    for name, (center, frame, fovy) in zip(CAMERAS, actual, strict=True):
        size = np.asarray(frame_size(name))
        uv, depth, _ = engine_projection(points, center, frame, fovy, size)
        uv = uv / size
        pixels.append(uv)
        masks.append((depth > 0.01) & ((0 <= uv) & (uv < 1)).all(axis=1))
    pixels, masks = np.asarray(pixels), np.asarray(masks)
    reconstructed = []
    for i in range(len(points)):
        use = masks[:, i]
        point = triangulate(pixels[use, i], nominal[use], np.ones(use.sum()))
        if point is None:
            raise ValueError(f"Could not triangulate tripod probe {points[i]} with views {use}")
        reconstructed.append(point + BASE)
    reconstructed = np.stack(reconstructed)
    # Fit world-Z yaw from the projected body-axis pairs, including for vertical/symmetric parts.
    reference = (points[1:4] - points[4:7])[:, :2]
    observed = (reconstructed[1:4] - reconstructed[4:7])[:, :2]
    cross = reference[:, 0] @ observed[:, 1] - reference[:, 1] @ observed[:, 0]
    angle = np.arctan2(cross, np.sum(reference * observed))
    return Bias(reconstructed[0] - origin, float(angle))


def tripod_biases(env):
    home = env._goal_data
    nominal = camera_rig(ROBOT_HOME_Q)
    actual = [(home.cam_xpos[env.model.camera(cam).id],
               home.cam_xmat[env.model.camera(cam).id].reshape(3, 3),
               float(env.model.camera(cam).fovy[0])) for cam in CAMERAS]
    result = {}
    for part in env.task.parts:
        position, rotation = env.part_pose(part.name)
        distance = part.part.length / 2 if part.part.shape == "bolt" else 0.035
        result[part.name] = fit_tripod_bias(position, rotation, distance, actual, nominal)
    result["fixture"] = fit_tripod_bias(env.data.mocap_pos[env.fixture_mocap],
                                      yaw(env.fixture_pose.yaw), 0.1, actual, nominal)
    return result


class PerceivedEnv:
    """Only the expert sees these pose reads; delegated physics and scoring stay ground truth."""

    def __init__(self, env, task, level):
        self.env = env
        self.task_id = task
        self.level = level

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed, options):
        raw = self.env.reset(seed, options)
        self.last_result = None
        names = [part.name for part in self.env.task.parts] + ["fixture"]
        self.biases = (tripod_biases(self.env) if self.level == TRIPOD else
                       gaussian_biases(self.task_id, seed, names, *self.level))
        return raw

    def step(self, action):
        self.last_result = self.env.step(action)
        return self.last_result

    def part_pose(self, name, data=None):
        position, rotation = self.env.part_pose(name, data)
        if self.level == (0, 0) or name in self.env.active_clutter:
            return position, rotation
        return self.biases[name].apply(position, rotation)

    def bolt_points(self, name, data=None):
        return type(self.env).bolt_points(self, name, data)

    @property
    def seats(self):
        if self.level == (0, 0):
            return self.env.seats
        bias = self.biases["fixture"]
        pivot = self.env.data.mocap_pos[self.env.fixture_mocap]
        perceived = {}
        for name, seat in self.env.seats.items():
            point, _ = bias.apply(np.r_[seat.xy, seat.top_z], np.eye(3), pivot)
            perceived[name] = replace(seat, xy=tuple(point[:2]), top_z=point[2],
                                      floor_z=seat.floor_z + bias.translation[2])
        return perceived

    def seated_pose(self, goal, slot=0, slots=1, data=None):
        if not goal.seat:
            # The base of this goal is a live part, not a seat on the fixture.
            return type(self.env).seated_pose(self, goal, slot, slots, data)
        position, quat = self.env.seated_pose(goal, slot, slots, data)
        if self.level == (0, 0):
            return position, quat
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        pivot = self.env.data.mocap_pos[self.env.fixture_mocap]
        position, rotation = self.biases["fixture"].apply(position, rotation.reshape(3, 3), pivot)
        perceived_quat = np.empty(4)
        mujoco.mju_mat2Quat(perceived_quat, rotation.ravel())
        return position, perceived_quat


def outcome(result, evaluation):
    if result.success:
        return "success", ""
    stop = result.limits.get("protective_stop")
    if stop is not None:
        return "protective_stop", stop["limit"]
    if not evaluation.decoys_clear:
        failure = "decoy_violation"
    elif not evaluation.order_ok:
        failure = "order_violation"
    elif any(g.wrong_seat for g in evaluation.goals):
        failure = "wrong_seat"
    elif any(not g.pose_ok for g in evaluation.goals):
        failure = "goal_not_seated"
    elif any(not g.released for g in evaluation.goals):
        failure = "goal_not_released"
    elif any(not g.at_rest for g in evaluation.goals):
        failure = "goal_not_at_rest"
    else:
        failure = "hold_incomplete"
    return "step_limit" if result.done else "expert_finished", failure


def sweep_shard(task, level, seeds):
    catalog = builtin_catalog()
    if task in MOCK:
        load_packs(PACK, catalog)
    expert = Expert(task, 0, record=False, debug=False, catalog=catalog, headless=True,
                    max_steps=MAX_STEPS, safe_motion=True)
    env = PerceivedEnv(expert.env, task, level)
    expert.env = env
    rows = []
    try:
        for seed in seeds:
            expert.run(seed)
            result, evaluation = env.last_result, env.last_eval
            end, detail = outcome(result, evaluation)
            rows.append(dict(task=task, pos_mm=level[0], yaw_deg=level[1], seed=seed, success=result.success,
                             score=result.score, steps=env.step_count, end=end, detail=detail,
                             goal_states=[dict(part=g.goal.part, pose_ok=g.pose_ok, released=g.released,
                                               at_rest=g.at_rest, wrong_seat=g.wrong_seat, distance_m=g.distance,
                                               met=g.met, doneness=g.doneness) for g in evaluation.goals],
                             violations=evaluation.violations, limits=result.limits,
                             biases_mm_deg={name: value.describe() for name, value in env.biases.items()}))
    finally:
        env.close()
    return rows


def label(level):
    return "tripod jitter only" if level == TRIPOD else f"{level[0]} mm, {level[1]}°"


def key(row):
    return row["task"], row["pos_mm"], row["yaw_deg"], row["seed"]


def budget_config_hash(expert_commit):
    source = Path(__file__).resolve()
    skills_source = Path(skills.__file__).resolve()
    config = {
        "expert_commit": expert_commit,
        "expert_source": sha256(skills_source.read_bytes()).hexdigest(),
        "noise_source": sha256(source.read_bytes()).hexdigest(),
        "levels": (*LEVELS, TRIPOD),
        "max_steps": MAX_STEPS,
        "safety_mode": SAFETY_MODE,
    }
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def read_journal(journal, config_hash):
    known = {}
    if journal.exists():
        with journal.open() as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                if row.get("config_hash") != config_hash:
                    raise ValueError(f"{journal}:{number}: incompatible or unversioned budget configuration; "
                                     "use a fresh --output directory")
                known[key(row)] = row
    return known


def write_report(output, rows, levels, tasks, seeds):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], (row["pos_mm"], row["yaw_deg"])].append(row)
    headers = (
        "# a4979fc safe-expert pose-error budget",
        "",
        f"Seeds {seeds[0]}–{seeds[-1]}, {len(seeds)} per cell; a4979fc public variation, protective stop on.",
        "The always-on box, joint, and tool-speed stops apply; force, momentum, and power are telemetry only.",
        "Gaussian position σ applies independently to x/y/z; yaw σ is about world Z. A bias is sampled",
        "once per task/seed/level/object and applied to subsequent live pose reads. Fixture and its seats",
        "share a single rigid-pose bias; a goal on a freestanding part uses that part's perceived pose.",
        "Tripod row: exact synthetic landmarks, including ± local x/y/z probes for yaw, projected using",
        "true jittered side cameras and the HOME wrist; nominal-rig triangulation with all in-frame",
        "views. Yaw is the planar least-squares rigid alignment of the reconstructed axis pairs.",
        "No detector errors or simulated occlusion in that row.",
        "Clutter poses are left exact; the perturbations apply to task parts and the fixture.",
        "",
        "Engine endings: success, protective stop (named limit), or step limit. 'expert_finished' means",
        "the expert stopped issuing actions before an engine terminal result. Non-success diagnostics",
        "come from engine goal/violation flags; the engine does not expose an independent drop end reason.",
        "",
        "| Task/family | Pose-error level | Success | Mean points | Termination (final diagnostic): count |",
        "|---|---|---:|---:|---|",
    )
    report = list(headers)
    for task in tasks:
        for level in levels:
            cell = groups[task, level]
            if not cell:
                report.append(f"| {task} | {label(level)} | — | — | not run |")
                continue
            ends = Counter((r["end"], r["detail"]) for r in cell)
            hist = "; ".join(f"{end} ({detail}): {count}" if detail else f"{end}: {count}"
                             for (end, detail), count in sorted(ends.items()))
            report.append(f"| {task} | {label(level)} | {sum(r['success'] for r in cell)}/{len(cell)} | "
                          f"{statistics.mean(r['score'] for r in cell):.2f} | {hist} |")
    report.extend(("", "## Budgets", "",
                   "Pass = success rate no more than 10 percentage points below the paired (0 mm, 0°)",
                   "baseline, i.e. at most one fewer success with 16 reps. Axis-only cells show the",
                   "largest passing level; the conservative limit is noted if lower levels did not all pass.",
                   "The last column lists all passing combined cells. A low baseline makes this relative",
                   "threshold weak; this is not a reliability guarantee.",
                   "",
                   "| Task | Baseline | Position-only σ | Yaw-only σ | Passing combined σ (mm, degrees) |",
                   "|---|---:|---:|---:|---|"))
    for task in tasks:
        baseline = groups[task, (0, 0)]
        if len(baseline) != len(seeds):
            continue
        reference = sum(r["success"] for r in baseline)

        def passes(level):
            cell = groups[task, level]
            return len(cell) == len(seeds) and 10 * (reference - sum(r["success"] for r in cell)) <= len(seeds)

        def axis(values, index, unit):
            prefix = highest = 0
            uninterrupted = True
            for value in values:
                level = (value, 0) if index == 0 else (0, value)
                if passes(level):
                    highest = value
                    if uninterrupted:
                        prefix = value
                else:
                    uninterrupted = False
            return f"{highest}{unit}" + (f" (conservative: {prefix}{unit})" if prefix != highest else "")

        combined = ", ".join(f"({p}, {y}°)" for p, y in LEVELS if p and y and passes((p, y)))
        report.append(f"| {task} | {reference}/{len(seeds)} | {axis(POSITION, 0, ' mm')} | "
                      f"{axis(YAW, 1, '°')} | {combined or 'none'} |")
    (output / "budget.md").write_text("\n".join(report) + "\n")
    if rows:
        with (output / "repetitions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})


def cloud(engine, jobs):
    import modal

    from infra.pose_noise_budget import sweep_shard as remote_target

    revision = (engine.parent / "PUBLISHED_FROM").read_text().strip()
    if revision != "a4979fcf6edbb147c6e76ac9f7c1f22112e00589":
        raise ValueError(f"Expected attached a4979fc engine, got {revision}")
    image = modal.Image.from_dockerfile(engine / "Dockerfile", context_dir=engine,
                                        build_args={"RC_ENGINE_REVISION": "a4979fc"})
    image = image.entrypoint([]).env({"PYTHONPATH": "/app:/submission", "OPENBLAS_NUM_THREADS": "1",
                                     "RC_SAFETY_STOP": SAFETY_MODE})
    root = PACK.parents[1]
    for dirname in ("infra", "policy", "tools"):
        image = image.add_local_dir(root / dirname, "/submission/" + dirname, ignore=["**/__pycache__"])
    app = modal.App("zeroshot-pose-budget")
    remote_shard = app.function(image=image, cpu=1, memory=2048, timeout=1800, max_containers=64,
                                include_source=False)(remote_target)
    with modal.enable_output(), app.run():
        yield from remote_shard.starmap(jobs, order_outputs=False)


def local(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from (future.result() for future in as_completed(
            [pool.submit(sweep_shard, *job) for job in jobs]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first", type=int, default=FIRST_SEED)
    parser.add_argument("--count", type=int, default=REPS)
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--level", choices=[f"{p},{y}" for p, y in LEVELS] + ["tripod"], action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--modal-engine", type=Path)
    parser.add_argument("--shard-size", type=int, default=4)
    parser.add_argument("--expert-commit", help="expert commit SHA (required outside a Git checkout)")
    args = parser.parse_args()
    if (args.count < 1 or not 50000 <= args.first <= args.first + args.count - 1 <= 59999
            or min(args.workers, args.shard_size) < 1):
        parser.error("use positive counts and seeds in 50000–59999")

    expert_commit = args.expert_commit
    if expert_commit is None:
        try:
            expert_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=PACK.parents[1], text=True,
                stderr=subprocess.DEVNULL).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            parser.error("set --expert-commit when running from an exported checkout")
    if len(expert_commit) != 40 or any(c not in "0123456789abcdef" for c in expert_commit):
        parser.error("--expert-commit must be a full, lowercase Git commit SHA")
    config_hash = budget_config_hash(expert_commit)
    os.environ["RC_SAFETY_STOP"] = SAFETY_MODE
    seeds = tuple(range(args.first, args.first + args.count))
    tasks = tuple(args.task or TASKS)
    levels = (tuple(TRIPOD if x == "tripod" else tuple(map(int, x.split(","))) for x in args.level)
              if args.level else (*LEVELS, TRIPOD))
    args.output.mkdir(parents=True, exist_ok=True)
    journal = args.output / "repetitions.jsonl"
    try:
        known = read_journal(journal, config_hash)
    except ValueError as exc:
        parser.error(str(exc))
    jobs = []
    for task, level in product(tasks, levels):
        missing = [seed for seed in seeds if (task, *level, seed) not in known]
        jobs.extend((task, level, missing[i:i + args.shard_size]) for i in range(0, len(missing), args.shard_size))
    print(f"{len(jobs)} shards, {sum(len(job[2]) for job in jobs)} new repetitions", flush=True)
    if jobs:
        with journal.open("a") as stream:
            run = cloud(args.modal_engine, jobs) if args.modal_engine else local(jobs, args.workers)
            for batch in run:
                for row in batch:
                    row["config_hash"] = config_hash
                    known[key(row)] = row
                    stream.write(json.dumps(row) + "\n")
                stream.flush()
                row = batch[0]
                print(f"{row['task']} {label((row['pos_mm'], row['yaw_deg']))}: "
                      f"{len(batch)} rows, {sum(r['success'] for r in batch)} successes", flush=True)
    rows = [known[(task, *level, seed)] for task, level, seed in product(tasks, levels, seeds)
            if (task, *level, seed) in known]
    write_report(args.output, rows, levels, tasks, seeds)
    print(f"Wrote {len(rows)} repetitions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
