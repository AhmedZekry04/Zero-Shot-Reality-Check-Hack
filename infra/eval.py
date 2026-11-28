"""Run a policy in the pinned image against a public engine with the mock pack mounted."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from rc_runner.engine_client import EngineClient
from rc_runner.episode import EpisodeSettings, run_episode
from rc_runner.launch import POLICY_ENV
from rc_runner.policy_client import PolicyClient
from rc_runner.practice import act_timing, episode_rows, parse_seeds, startup_and_warmup, wait_for_engine
from rc_runner.scoring import aggregate, require_engine_scorer

from .suite import DEFAULT_SEEDS, MOCK, PUBLIC, ROOT, suite_mean, summarize


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def policy_env(repo: Path, weights: Path, scratch: Path | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LD_LIBRARY_PATH", "LANG", "TZ", "MUJOCO_GL",
                                                        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"}
           or k.startswith(("NVIDIA_", "CUDA_"))}
    defaults = dict(POLICY_ENV)
    if scratch is not None:
        for name, value in defaults.items():
            if value == "/scratch" or value.startswith("/scratch/"):
                defaults[name] = str(scratch.resolve()) + value[len("/scratch"):]
    env.update(defaults, RC_SUBMISSION_DIR=str(repo.resolve()), RC_WEIGHTS_DIR=str(weights.resolve()))
    for name in (env["HOME"], env["TMPDIR"]):
        Path(name).mkdir(parents=True, exist_ok=True)
    return env


def process_peak_rss(pid: int) -> int | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return None
    return next((int(line.split()[1]) * 1024 for line in status.splitlines()
                 if line.startswith("VmHWM:")), None)


def example_policy(work: Path) -> tuple[Path, Path]:
    repo, weights = work / "example-repo", work / "example-weights"
    repo.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "policy", repo / "policy", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3,
                                                   "entry_point": "policy.example:ExamplePolicy"}))
    subprocess.run([sys.executable, str(ROOT / "scripts/make_example_weights.py"), str(weights)],
                   stdout=sys.stderr, check=True)
    return repo, weights


def evaluate(engine_url: str, repo: Path, weights: Path, tasks: list[str], seeds: list[int],
             log_dir: Path, max_steps: int | None = None, *, timing_samples: bool = False,
             engine_factory=None, policy_command: list[str] | None = None, policy_factory=None,
             policy_port: int = 8080) -> dict:
    if not weights.is_dir():
        raise ValueError(f"weights directory not found: {weights}")
    if len(tasks) != len(set(tasks)) or not set(tasks).issubset(PUBLIC + MOCK):
        raise ValueError(f"select distinct tasks from: {','.join(PUBLIC + MOCK)}")
    log_dir.mkdir(parents=True, exist_ok=True)
    engine = (engine_factory or EngineClient)(engine_url)
    wait_for_engine(engine, 180, engine_url)
    require_engine_scorer(engine.readyz())
    schema_version, engine_tasks = engine.tasks()
    by_id = {task["task_id"]: task for task in engine_tasks}
    if missing := set(tasks) - by_id.keys():
        raise ValueError(f"engine does not serve: {', '.join(sorted(missing))}")
    step_cap = max_steps if max_steps is not None else 1200
    settings = EpisodeSettings(judged=True, episode_timeout=90, max_steps=max_steps, final_hold=0)
    startup, rows, act_ms, failures = {}, [], [], {}
    env = policy_env(repo, weights, log_dir / "scratch" if policy_command is not None else None)
    for task in tasks:
        log_path = log_dir / f"{task}.policy.log"
        print(f"policy start for {task}: {log_path}", file=sys.stderr, flush=True)
        with log_path.open("w") as log:
            policy, process = None, None
            results = []
            try:
                for ordinal, seed in enumerate(seeds, 1):
                    if process is None:
                        started = time.monotonic()
                        policy = (policy_factory or PolicyClient)(f"http://127.0.0.1:{policy_port}", act_timeout=90,
                                                                 connect_timeout=5, retries=0)
                        command = policy_command or [sys.executable, "-I", "-m", "rc_runtime"]
                        process = subprocess.Popen([*command, "--port", str(policy_port)],
                                                   cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
                        launch = startup_and_warmup(engine, policy, task_id=task, seed=seed,
                                                    alive=lambda: process.poll() is None, started=started)
                        if task in startup:
                            startup[task].setdefault("restarts", []).append(launch)
                        else:
                            startup[task] = launch
                    result = run_episode(engine=engine, policy=policy, task=by_id[task], label=task,
                                         seed=seed, ordinal=ordinal, settings=settings,
                                         schema_version=schema_version, episode_options={"profile": "public"})
                    results.append(result)
                    print(f"{task} seed={seed} success={result.success} steps={result.steps} score={result.score}",
                          file=sys.stderr, flush=True)
                    if result.policy_pending or result.failure_code == "policy_timeout":
                        record_peak_rss(startup[task], process)
                        stop(process)
                        policy.close()
                        process = policy = None
                for row in episode_rows(results):
                    if not (row["success"] or row["failure_code"] or row["end_reason"]) and row["steps"] == step_cap:
                        row["end_reason"] = "step_limit"
                    rows.append(row)
                act_ms.extend(ms for result in results for ms in result.act_ms)
                score = aggregate(results, [task])
                if score.failure_code:
                    failures[task] = score.failure_message
            finally:
                if process is not None:
                    if task in startup:
                        record_peak_rss(startup[task], process)
                    stop(process)
                if policy is not None:
                    policy.close()
    summary = summarize(rows)
    engine_build = engine.readyz().get("build")
    engine.close()
    return {
        "engine": engine_build,
        "profile": "public",
        "seeds": seeds,
        "max_steps": step_cap,
        "act_budget_s": 90,
        "tasks": summary,
        "public_mean_points": suite_mean(summary, PUBLIC),
        "mock_mean_points": suite_mean(summary, MOCK),
        "act": act_timing(act_ms),
        "startup": startup,
        "episodes": rows,
        "failures": failures,
        **({"act_samples_ms": act_ms} if timing_samples else {}),
    }


def record_peak_rss(startup: dict, process: subprocess.Popen) -> None:
    previous = startup.get("policy_peak_rss_bytes")
    current = process_peak_rss(process.pid)
    startup["policy_peak_rss_bytes"] = max((v for v in (previous, current) if v is not None), default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--tasks", default=",".join(PUBLIC + MOCK))
    parser.add_argument("--logs", type=Path, default=Path("/scratch/eval-logs"))
    parser.add_argument("--max-steps", type=int, choices=range(1, 1201), metavar="1..1200",
                        help="short smoke cap; omit for scored comparisons")
    args = parser.parse_args()
    result = evaluate(args.engine, args.repo, args.weights, args.tasks.split(","), parse_seeds(args.seeds),
                      args.logs, args.max_steps)
    print(json.dumps(result, indent=2))
    if result["failures"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
