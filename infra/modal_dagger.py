"""Collect, aggregate, retrain and benchmark successive BC DAgger iterations."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from infra.modal_eval import GPU, POLICY_IMAGE, app, artifacts, py, run_harness, setup, train_h100
from infra.suite import DEFAULT_SEEDS, MOCK, PUBLIC, suite_mean, summarize
from infra.training_pack import FIRST_SEED, LAST_SEED

ROOT = Path("/eval-data")
BASELINE = "v13-transit-dart-r3-full1000"


@app.function(cpu=2, memory=4096, timeout=1800, max_containers=96, volumes={"/eval-data": artifacts})
def relabel_shard(tag: str, learner: str, task: str, first: int, last: int, beta: float, max_steps: int) -> dict:
    if not FIRST_SEED <= first <= last <= LAST_SEED:
        raise ValueError("DAgger rollout seed outside the training-only range")
    setup()
    root = ROOT / tag / "corrections"
    root.mkdir(parents=True, exist_ok=True)
    prefix = root / f"{task}_{first}-{last}"
    receipt = prefix.with_suffix(".json")
    settings = {"learner": learner, "task": task, "first": first, "last": last, "beta": beta, "max_steps": max_steps}
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result["settings"] != settings or not all(Path(p).is_file() for p in result["files"]):
            raise ValueError(f"Incompatible or incomplete DAgger receipt: {receipt}")
        return result
    env = {**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "LP_NUM_THREADS": "2",
           "CUDA_VISIBLE_DEVICES": ""}
    py("-m", "tools.dagger", "--task", task, "--seeds", f"{first}-{last}", "--weights",
       str(ROOT / learner / "bc/weights"), "--out", str(prefix), "--beta", str(beta),
       "--max-steps", str(max_steps), env=env)
    rows = json.loads(prefix.with_suffix(".rows").read_text())
    files = [str(prefix.with_name(f"{prefix.name}_part{seed}.npz")) for seed in range(first, last + 1)]
    if [row["seed"] for row in rows] != list(range(first, last + 1)) or not all(Path(p).is_file() for p in files):
        raise ValueError(f"Incomplete DAgger shard: {prefix}")
    result = {"settings": settings, "rows": rows, "files": files}
    receipt.write_text(json.dumps(result))
    prefix.with_suffix(".rows").unlink()
    artifacts.commit()
    return result


@app.function(cpu=1, memory=1024, timeout=120, volumes={"/eval-data": artifacts})
def freeze_dagger(tag: str, shards: list[dict]) -> dict:
    root = ROOT / tag
    baseline = json.loads((ROOT / BASELINE / "dataset.json").read_text())
    if baseline["episodes"] != 1035 or baseline["frames"] != 290030:
        raise ValueError("Expected the matched 1,035-demo baseline manifest")
    files = [p for shard in shards for p in shard["files"]]
    if len(files) != len(set(files)) or not all(Path(p).is_file() for p in files):
        raise ValueError("DAgger shards must be distinct and committed")
    keys = ("frames", "learner_steps", "expert_steps", "recoveries", "pickup_attempts", "pickups", "drops")
    counts = {}
    for task in PUBLIC + MOCK:
        rows = [row for shard in shards if shard["settings"]["task"] == task for row in shard["rows"]]
        if not rows or sum(row["learner_steps"] for row in rows) == 0:
            raise ValueError(f"No learner-visited training states for {task}")
        counts[task] = {"episodes": len(rows), "successes": sum(row["success"] for row in rows),
                        **{k: sum(row[k] for row in rows) for k in keys}}
    data = {"files": files, "counts": counts, "baseline_tag": BASELINE, "data_tag": baseline["data_tag"]}
    for name, content in (("dataset.json", baseline), ("dagger.json", data)):
        path = root / name
        if path.exists() and json.loads(path.read_text()) != content:
            raise ValueError(f"Refusing to replace frozen manifest: {path}")
        path.write_text(json.dumps(content, indent=2))
    artifacts.commit()
    return {k: v for k, v in data.items() if k != "files"}


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=1800, block_network=True, volumes={"/eval-data": artifacts})
def benchmark_task(tag: str, task: str) -> dict:
    setup()
    root = ROOT / tag / "bc"
    return run_harness(Path("/submission"), root / "weights", task, DEFAULT_SEEDS, None,
                       root / "evaluations" / task, timing_samples=True)


@app.function(cpu=1, memory=1024, timeout=120, volumes={"/eval-data": artifacts})
def save_benchmark(tag: str, results: list[dict], arch: str = "bc") -> dict:
    from rc_runner.practice import act_timing

    rows = [row for result in results for row in result["episodes"]]
    expected = {(task, seed) for task in PUBLIC + MOCK for seed in range(9000, 9004)}
    if len(rows) != len(expected) or {(r["task"], r["seed"]) for r in rows} != expected:
        raise ValueError("DAgger benchmark did not run every held-out repetition exactly once")
    tasks = summarize(rows)
    result = dict(episodes=rows, tasks=tasks, public_mean_points=suite_mean(tasks, PUBLIC),
                  mock_mean_points=suite_mean(tasks, MOCK), policy_image=POLICY_IMAGE,
                  completion_rate=sum(row["success"] for row in rows) / len(rows),
                  act=act_timing([ms for r in results for ms in r["act_samples_ms"]]),
                  startup={k: v for r in results for k, v in r["startup"].items()},
                  failures={k: v for r in results for k, v in r["failures"].items()},
                  gpu=sorted({gpu for r in results for gpu in r["gpu"]}),
                  sandbox_peak_gpu_mib=max((r["sandbox_peak_gpu_mib"] or 0 for r in results), default=0))
    (ROOT / tag / arch / "evaluations/result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.local_entrypoint()
def dagger(tag: str, train_seeds: str = "25000-25011", iterations: int = 2, shard_size: int = 2,
           max_steps: int = 650, steps: int = 15000, batch: int = 256, output: str = ""):
    first, last = map(int, train_seeds.split("-"))
    size = last - first + 1
    if (Path(tag).name != tag or tag in {"", ".", ".."} or not 1 <= iterations <= 3
            or not FIRST_SEED <= first <= last <= LAST_SEED or last + (iterations - 1) * size > LAST_SEED
            or not 1 <= shard_size <= 10 or not 1 <= max_steps <= 1200 or steps < 1 or batch < 1):
        raise ValueError("Use a fresh tag, disjoint training-only seed windows and valid collection/training limits")
    history, tags = [], []
    learner = BASELINE
    for iteration in range(iterations):
        target = f"{tag}-i{iteration + 1}"
        beta = (0.65, 0.4, 0.25)[iteration]
        start, end = first + iteration * size, last + iteration * size
        shards = list(relabel_shard.starmap((target, learner, task, lo, min(lo + shard_size - 1, end), beta, max_steps)
                                           for task in PUBLIC + MOCK for lo in range(start, end + 1, shard_size)))
        data = freeze_dagger.remote(target, shards)
        print(f"DAgger iteration {iteration + 1} collection: {json.dumps(data)}", flush=True)
        tags.append(target)
        training = train_h100.remote(target, "bc", steps, batch, data["data_tag"], tuple(tags))
        evaluation = save_benchmark.remote(target, list(benchmark_task.starmap((target, task) for task in PUBLIC + MOCK)))
        result = dict(tag=target, beta=beta, data=data, training=training, evaluation=evaluation)
        history.append(result)
        if output:
            Path(output).write_text(json.dumps(history, indent=2))
        print(json.dumps({**result, "evaluation": {k: v for k, v in evaluation.items() if k != "episodes"}}), flush=True)
        if evaluation["failures"] or any(r["score"] is None or r["failure_code"] for r in evaluation["episodes"]):
            raise RuntimeError(f"DAgger benchmark had invalid repetitions; inspect {target} before continuing")
        learner = target
