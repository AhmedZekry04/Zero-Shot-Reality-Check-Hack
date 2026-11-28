"""Profile the privileged expert on the judged gate."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import subprocess

from .suite import MOCK, PACK, PUBLIC, ROOT

SEED_SETS = {"0–15": range(16), "100–115": range(100, 116), "9000–9031": range(9000, 9032)}


def engine_commit(module_file, exported_revision=None):
    for parent in Path(module_file).resolve().parents:
        marker = parent / "PUBLISHED_FROM"
        if marker.is_file():
            commit = marker.read_text().strip()
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError(f"Invalid engine commit in {marker}")
            if exported_revision and exported_revision != commit:
                raise ValueError("--engine-commit does not match PUBLISHED_FROM")
            return commit
    if exported_revision and not re.fullmatch(r"(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})", exported_revision):
        raise ValueError("--engine-commit must be a full Git SHA or sha256 image digest")
    return exported_revision or "unknown"


def expert_commit(exported_commit):
    commit = None
    try:
        top, head = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
        if Path(top).resolve() == ROOT.resolve():
            commit = head
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    if commit is None:
        commit = exported_commit
    if not commit or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Git HEAD is unavailable; pass --expert-commit from the source checkout")
    if exported_commit and exported_commit != commit:
        raise ValueError("--expert-commit does not match Git HEAD")
    return commit


def input_digest():
    digest = sha256()
    paths = [Path(__file__).resolve(), *(ROOT / "policy").rglob("*.py"), *PACK.rglob("*.json")]
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def matching_rows(lines, jobs, revisions):
    if revisions["engine_commit"] == "unknown":
        return [], set()
    rows = [row for row in map(json.loads, lines)
            if all(row.get(key) == value for key, value in revisions.items())]
    seen = {(r["task"], r["seed"]) for r in rows}
    if len(seen) != len(rows) or not seen <= set(jobs):
        raise ValueError("Resume data does not match the requested task/seed pairs")
    return rows, seen


def run(job):
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    from policy.skills import Expert

    task, seed = job
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    phases = Counter()

    def profile(expert, _delta, _grip):
        phases[expert.phase] += 1

    expert = Expert(task, 0, False, False, catalog=catalog, max_steps=1200, headless=True)
    expert.record_command = profile
    try:
        if expert.env.enforce_safety_stop:
            raise RuntimeError("The judged gate requires RC_SAFETY_STOP=measure (the default)")
        reason = expert.run(seed)
        if sum(phases.values()) != expert.steps:
            raise RuntimeError(f"Missing phase steps: {task}/{seed}")
        if reason == "fail":
            reason = "step_limit" if expert.steps >= expert.max_steps else "expert_finished"
        return dict(task=task, seed=seed, success=expert.success, score=expert.score, steps=expert.steps,
                    quality=float(expert.env.hold_quality) if expert.success else None,
                    quality_limit=expert.env.hold_quality_limit if expert.success else None,
                    stop=expert.protective_stop or expert.env.protective_stop, end_reason=reason, phases=phases)
    finally:
        expert.env.close()


def aggregate(rows):
    completed = [row for row in rows if row["success"]]
    phase_steps = Counter()
    for row in rows:
        phase_steps.update(row["phases"])
    return dict(repetitions=len(rows), completed=len(completed), mean_points=mean(row["score"] for row in rows),
                mean_success_steps=mean(row["steps"] for row in completed) if completed else None,
                mean_quality=mean(row["quality"] for row in completed) if completed else None,
                quality_limit=dict(Counter(row["quality_limit"] or "ideal" for row in completed)),
                stops=sum(row["stop"] is not None for row in rows),
                mean_phase_steps={phase: steps / len(rows) for phase, steps in phase_steps.most_common()})


def report(rows, jobs, revisions):
    if len(rows) != len(jobs) or {(r["task"], r["seed"]) for r in rows} != set(jobs):
        raise ValueError("The gate rows do not match the requested task/seed pairs")
    tasks, breakdown = {}, {}
    for task in dict.fromkeys(task for task, _ in jobs):
        episodes = [row for row in rows if row["task"] == task]
        tasks[task] = aggregate(episodes)
        if task in PUBLIC:
            breakdown[task] = {label: aggregate(selected) for label, seeds in SEED_SETS.items()
                               if (selected := [r for r in episodes if r["seed"] in seeds])}
    return dict(**revisions, safety_stop_mode="measure", tasks=tasks, public_seed_sets=breakdown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--task", choices=PUBLIC + MOCK)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--engine-commit", help="Engine SHA or sha256 image digest if PUBLISHED_FROM is absent")
    parser.add_argument("--expert-commit", help="Source checkout SHA when running without Git metadata")
    args = parser.parse_args()
    public = (*SEED_SETS["0–15"], *SEED_SETS["100–115"])
    jobs = [(task, seed) for task in PUBLIC + MOCK if args.task is None or args.task == task
            for seed in (public if task in PUBLIC else SEED_SETS["9000–9031"])
            if args.seed is None or seed == args.seed]
    if not jobs:
        parser.error("No gate repetitions match the selection")
    import rc_engine

    try:
        revisions = dict(engine_commit=engine_commit(rc_engine.__file__, args.engine_commit),
                         expert_commit=expert_commit(args.expert_commit), input_digest=input_digest())
        lines = args.resume.read_text().splitlines() if args.resume else []
        rows, seen = matching_rows(lines, jobs, revisions)
    except ValueError as exc:
        parser.error(str(exc))
    for row in rows:
        print(json.dumps(row), flush=True)
    pending = [job for job in jobs if job not in seen]
    batch_size = args.workers * 3
    for start in range(0, len(pending), batch_size):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(run, pending[start:start + batch_size], chunksize=3):
                row.update(revisions)
                rows.append(row)
                print(json.dumps(row), flush=True)
    args.summary.write_text(json.dumps(report(rows, jobs, revisions), indent=2) + "\n")


if __name__ == "__main__":
    main()
