"""Enforced-stop practice, privileged expert benchmark, and nominal DART-label replay."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import modal

from infra.modal_dagger import save_benchmark
from infra.modal_eval import (BUNDLE, GPU, POLICY_IMAGE, app, artifacts, freeze_collection,
                              record_shard, run_harness, setup, train_h100)
from infra.suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, suite_mean, summarize
from infra.training_pack import FIRST_SEED, LAST_SEED

ROOT = Path("/eval-data")
BASELINE = "v13-transit-dart-r3-full1000"
ENGINE_REVISION = "8eda78fe605407ff01de3f8d2ab461b2601a3c72"
COLLECTION_SETTINGS = dict(engine_revision=ENGINE_REVISION, policy_image=POLICY_IMAGE, safety_stop="enforce",
                           safe_motion_version=2)
ARCHES = ("bc", "goal-cnn", "goal-attention")


@app.function(cpu=1, memory=1024, volumes={"/eval-data": artifacts})
def dataset_files() -> dict:
    manifest = json.loads((ROOT / BASELINE / "dataset.json").read_text())
    if (manifest["episodes"], manifest["frames"]) != (1035, 290030):
        raise ValueError("Expected the frozen matched baseline")
    return manifest


def catalog_for(task):
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    from infra.training_pack import write_pack

    catalog = builtin_catalog()
    load_packs(PACK if task in MOCK else write_pack(Path("/scratch/training-pack")), catalog)
    return catalog


@app.function(cpu=2, memory=4096, timeout=1800, max_containers=64, volumes={"/eval-data": artifacts})
def replay_shards(data_tag: str, task: str, names: list[str]) -> list[dict]:
    import numpy as np

    from rc_engine.schema import JointDelta

    setup()
    os.environ["RC_SAFETY_STOP"] = "enforce"
    env = catalog_for(task).make(task)
    env.configure_episode("three_view", 1200, None)
    env.render = False
    rows = []
    try:
        for name in names:
            with np.load(ROOT / data_tag / "demos" / name) as demo:
                acts, eps = demo["acts"], demo["eps"]
            for seed in np.unique(eps):
                env.reset(int(seed), {"profile": "public"})
                for action in acts[eps == seed]:
                    result = env.step(JointDelta(tuple(float(v) for v in action[:6]), float(action[6])))
                    if result.done:
                        break
                rows.append(dict(task=task, seed=int(seed), source=name, success=bool(result.success),
                                 stop=result.limits.get("protective_stop")))
    finally:
        env.close()
    return rows


@app.function(cpu=2, memory=4096, timeout=1800)
def expert_task(task: str, safe_motion: bool) -> list[dict]:
    from tools.expert import Expert

    setup()
    os.environ["RC_SAFETY_STOP"] = "enforce"
    expert = Expert(task, 0, record=False, debug=False, catalog=catalog_for(task),
                    headless=True, max_steps=1200, safe_motion=safe_motion)
    try:
        rows = []
        for seed in range(9000, 9004):
            expert.run(seed)
            rows.append(dict(task=task, seed=seed, score=expert.score, success=expert.success,
                             steps=expert.steps, stop=expert.protective_stop))
        return rows
    finally:
        expert.env.close()


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=1800, block_network=True,
              volumes={"/eval-data": artifacts})
def practice_task(task: str, limited: bool) -> dict:
    import shutil
    import tempfile

    setup()
    os.environ["RC_SAFETY_STOP"] = "enforce"
    with tempfile.TemporaryDirectory(dir="/scratch") as tmp:
        repo = Path(tmp)
        source = Path("/submission")
        shutil.copytree(source / "policy", repo / "policy", ignore=shutil.ignore_patterns("__pycache__"))
        manifest = json.loads((source / "manifest.json").read_text())
        if limited:
            manifest["entry_point"] = "policy.bc:LimitedBCPolicy"
        (repo / "manifest.json").write_text(json.dumps(manifest))
        result = run_harness(repo, ROOT / BASELINE / "bc/weights", task, "0-3", None, repo / "logs")
        if result["engine"].get("safety_stop") != "enforce":
            raise ValueError("Practice engine did not enforce protective stops")
        return result


@app.function(cpu=2, memory=4096, timeout=1800, max_containers=96, volumes={"/eval-data": artifacts})
def recollect_shard(tag: str, task: str, first: int, last: int) -> dict:
    return record_shard(tag, task, first, last, "osmesa", safety_settings=COLLECTION_SETTINGS)


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=1800, block_network=True,
              volumes={"/eval-data": artifacts})
def benchmark_retrain(tag: str, arch: str, task: str) -> dict:
    setup()
    os.environ["RC_SAFETY_STOP"] = "enforce"
    root = ROOT / tag / arch
    result = run_harness(Path("/submission"), root / "weights", task, DEFAULT_SEEDS, None,
                         root / "evaluations" / task, timing_samples=True)
    if result["engine"].get("safety_stop") != "enforce":
        raise ValueError("Benchmark engine did not enforce protective stops")
    return result


@app.local_entrypoint()
def safety(mode: str, output: str, tag: str = "v13-enforced-safe-motion-r2", train_seeds: str = "25300-25555",
           minimum: int = 1035, steps: int = 15000, batch: int = 256):
    engine_revision = subprocess.check_output(["git", "-C", str(BUNDLE), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(BUNDLE), "status", "--porcelain",
                                     "--", "engine", "runner", "runtime/release.json"], text=True)
    if engine_revision != ENGINE_REVISION or dirty:
        raise ValueError(f"Use the clean participant bundle at {ENGINE_REVISION} for this comparison")
    provenance = dict(engine_revision=engine_revision, policy_image=POLICY_IMAGE, safety_stop="enforce")
    if mode == "replay":
        frozen = dataset_files.remote()
        groups = {task: [name for name in frozen["files"] if name.startswith(f"{task}_")]
                  for task in PUBLIC + MOCK}
        rows = [row for shard in replay_shards.starmap(
            (frozen["data_tag"], task, names[start:start + 4])
            for task, names in groups.items() for start in range(0, len(names), 4)
        ) for row in shard]
        if len(rows) != frozen["episodes"] or len({(r["source"], r["seed"]) for r in rows}) != len(rows):
            raise ValueError("Replay did not cover the frozen dataset exactly once")
        result = dict(mode="nominal_labels_not_dart_execution", episodes=len(rows),
                      stopped=sum(bool(r["stop"]) for r in rows), rows=rows)
    elif mode in ("expert", "practice"):
        tasks = PUBLIC + MOCK if mode == "expert" else PUBLIC
        seeds = range(9000, 9004) if mode == "expert" else range(4)
        requests = [(task, limited) for limited in (False, True) for task in tasks]
        worker = expert_task if mode == "expert" else practice_task
        by_condition = {False: [], True: []}
        for (_, limited), run in zip(requests, worker.starmap(requests), strict=True):
            if mode == "practice":
                if run["failures"] or any(r["failure_code"] or r["score"] is None for r in run["episodes"]):
                    raise ValueError("Expected all practice repetitions to score")
                run = [{**r, "stop": r["end_reason"] == "protective_stop"} for r in run["episodes"]]
            by_condition[limited].extend(run)
        result = {}
        for limited, rows in by_condition.items():
            if len(rows) != len(tasks) * len(seeds) or {(r["task"], r["seed"]) for r in rows} != {
                (task, seed) for task in tasks for seed in seeds
            }:
                raise ValueError("Expected every task and seed exactly once")
            scores = summarize(rows)
            result["limited" if limited else "original"] = dict(
                public_points=suite_mean(scores, PUBLIC), mock_points=suite_mean(scores, MOCK),
                tasks=scores, stopped=sum(bool(r["stop"]) for r in rows),
                completed=sum(r["success"] for r in rows), rows=rows)
    elif mode == "recollect":
        first, last = map(int, train_seeds.split("-"))
        if not FIRST_SEED <= first <= last <= LAST_SEED or Path(tag).name != tag or tag in {"", ".", ".."}:
            raise ValueError("Use a fresh tag and a training-only seed range")
        tasks = PUBLIC + MOCK
        shards = list(recollect_shard.starmap((tag, task, lo, min(lo + 7, last))
                                             for task in tasks for lo in range(first, last + 1, 8)))
        result = {task: {field: sum(s[field] for s in shards if s["task"] == task)
                         for field in ("attempted", "episodes", "frames")} for task in tasks}
        print(f"Committed collection: {json.dumps(result)}", flush=True)
    elif mode == "retrain":
        if Path(tag).name != tag or tag in {"", ".", ".."} or minimum < 2 or min(steps, batch) < 1:
            raise ValueError("Use a valid collection tag and training limits")
        trained = f"{tag}-full{minimum}"
        data = freeze_collection.remote(trained, tag, minimum, COLLECTION_SETTINGS)
        training = dict(zip(ARCHES, train_h100.starmap((trained, arch, steps, batch, tag) for arch in ARCHES),
                            strict=True))
        tasks = PUBLIC + MOCK
        requests = [(trained, arch, task) for arch in ARCHES for task in tasks]
        results = list(benchmark_retrain.starmap(requests))
        evaluations = {arch: save_benchmark.remote(trained, [r for (_, name, _), r in zip(requests, results, strict=True)
                                                            if name == arch], arch)
                       for arch in ARCHES}
        if any(v["failures"] or any(r["score"] is None or r["failure_code"] for r in v["episodes"])
               for v in evaluations.values()):
            raise ValueError("Invalid repetitions in enforced-stop retrain benchmark")
        result = dict(tag=trained, data=data, training=training, evaluations=evaluations)
    else:
        raise ValueError("Use replay, expert, practice, recollect, or retrain")
    Path(output).write_text(json.dumps({**provenance, **result}, indent=2))
    if mode in {"replay", "expert", "practice"}:
        print(json.dumps({k: ({a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v)
                          for k, v in result.items() if k != "rows"}))
