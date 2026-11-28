"""Modal entry point for eval, demo generation, and matched-data training."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_BUNDLE", REPO.parent / "reality-check-contestants"))
release_path = BUNDLE / "runtime/release.json" if modal.is_local() else Path("/opt/rc-eval/release.json")
release = json.loads(release_path.read_text())["image"]
POLICY_IMAGE = f"{release['repository']}@{release['platform_digests']['linux/amd64']}"
image = None
if modal.is_local():
    image = (
        modal.Image.from_registry(POLICY_IMAGE)
        .dockerfile_commands("ENTRYPOINT []")
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl",
              "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2",
              "PYTHONPATH": "/submission:/opt/rc-eval"})
        .add_local_file(release_path, "/opt/rc-eval/release.json")
        .add_local_file(REPO / "manifest.json", "/submission/manifest.json")
        .add_local_file(REPO / "manifest.perceive_expert.json", "/submission/manifest.perceive_expert.json")
        .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "perception", "/submission/perception", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "scripts", "/submission/scripts", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "tools", "/submission/tools", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "weights_stage", "/weights", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "engine/rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "runner/rc_runner", "/opt/rc-eval/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "checks/rc_checks/rc_checks", "/opt/rc-eval/rc_checks", ignore=["**/__pycache__"])
    )
app = modal.App("zeroshot-perception-expert-milestone2", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts", create_if_missing=True)
GPU = ["L4", "A10G"]


def py(*args, **kwargs):
    import subprocess
    import sys

    return subprocess.run([sys.executable, *args], cwd="/submission", check=True, **kwargs)


def setup():
    for path in ("/scratch/home", "/scratch/tmp"):
        Path(path).mkdir(parents=True, exist_ok=True)


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=3600, volumes={"/eval-data": artifacts})
def demos(tag: str, train_seeds: str) -> dict:
    from infra.suite import PUBLIC
    from tools.expert import parse_range

    setup()
    seeds = parse_range(train_seeds)
    if not seeds or not 0 <= seeds.start < seeds.stop <= 9000:
        raise ValueError("demo seeds must be an increasing range below 9000")
    data = Path("/eval-data") / tag / "demos"
    data.mkdir(parents=True, exist_ok=False)
    for task in PUBLIC:
        py("-m", "tools.expert", "--task", task, "--seeds", train_seeds, "--out", str(data / task),
           "--noise", "0.03", "--keep", "all", "--goal-views")
    artifacts.commit()
    return {"tag": tag, "train_seeds": train_seeds, "files": sorted(p.name for p in data.glob("*.npz"))}


@app.function(cpu=2, memory=4096, timeout=1800, max_containers=128, volumes={"/eval-data": artifacts})
def collect_shard(tag: str, task: str, first: int, last: int) -> dict:
    return record_shard(tag, task, first, last, "osmesa")


@app.function(gpu="L4", cpu=2, memory=4096, timeout=1800, max_containers=16, volumes={"/eval-data": artifacts})
def collect_shard_l4(tag: str, task: str, first: int, last: int) -> dict:
    return record_shard(tag, task, first, last, "egl")


def record_shard(tag: str, task: str, first: int, last: int, backend: str) -> dict:
    import numpy as np

    from infra.suite import MOCK, PACK
    from infra.training_pack import FIRST_SEED, LAST_SEED, write_pack

    if not FIRST_SEED <= first <= last <= LAST_SEED:
        raise ValueError("synthetic demo seeds must stay in the training-only range")
    setup()
    data = Path("/eval-data") / tag / "demos"
    data.mkdir(parents=True, exist_ok=True)
    prefix = f"{task}_{first}-{last}"
    receipt = data / f"{prefix}.json"
    if receipt.exists():
        result = json.loads(receipt.read_text())
        previous = result.get("render_backend", "unknown")
        if previous != backend:
            raise ValueError(f"{receipt} used {previous}, not {backend}; use a fresh tag or disjoint seeds")
        return result
    task_packs = PACK if task in MOCK else write_pack(Path("/scratch/training-pack"))
    env = {**os.environ, "MUJOCO_GL": backend, "LP_NUM_THREADS": "2"}
    py("-m", "tools.expert", "--task", task, "--seeds", f"{first}-{last}",
       "--task-packs", str(task_packs), "--out", str(data / prefix), "--noise", "0.03",
       "--keep", "success", "--goal-views", "--render-width", "192", "--max-steps", "1200", env=env)
    episodes, frames = 0, 0
    for path in sorted(data.glob(f"{prefix}_part*.npz")):
        with np.load(path) as demo:
            episodes += len(np.unique(demo["eps"]))
            frames += len(demo["eps"])
    result = {"task": task, "first": first, "last": last, "attempted": last - first + 1,
              "episodes": episodes, "frames": frames, "render_backend": backend}
    receipt.write_text(json.dumps(result))
    artifacts.commit()
    return result


def collect(tag: str, train_seeds: str, shard_size: int, task_arg: str = "", gpu: bool = False) -> dict:
    from hashlib import sha256

    from infra.suite import MOCK, PUBLIC
    from infra.training_pack import FIRST_SEED, LAST_SEED, pack

    first, last = map(int, train_seeds.split("-"))
    if not FIRST_SEED <= first <= last <= LAST_SEED or not 1 <= shard_size <= 25:
        raise ValueError("train-seeds must be in 20000–29999 and shard-size must be 1–25")
    defaults = [task["task_id"] for task in pack()["tasks"]] + list(PUBLIC)
    tasks = task_arg.split(",") if task_arg else defaults
    if len(tasks) != len(set(tasks)) or not set(tasks).issubset(defaults + list(MOCK)):
        raise ValueError("collection requires distinct known task IDs")
    args = [(tag, task, start, min(start + shard_size - 1, last))
            for start in range(first, last + 1, shard_size) for task in tasks]
    worker = collect_shard_l4 if gpu else collect_shard
    shards = list(worker.starmap(args))
    result = {"tag": tag, **{k: sum(row[k] for row in shards) for k in ("attempted", "episodes", "frames")},
              "shards": shards}
    task_key = sha256(",".join(sorted(tasks)).encode()).hexdigest()[:12]
    save_collection.remote(tag, f"collection-{first}-{last}-{task_key}.json", result)
    return result


@app.function(cpu=1, memory=1024, timeout=120, volumes={"/eval-data": artifacts})
def save_collection(tag: str, receipt: str, result: dict) -> None:
    from infra.training_pack import write_pack

    root = Path("/eval-data") / tag
    write_pack(root / "training-pack")
    (root / receipt).write_text(json.dumps(result, indent=2))
    artifacts.commit()


@app.function(cpu=1, memory=1024, timeout=7200, volumes={"/eval-data": artifacts})
def freeze_collection(tag: str, data_tag: str, minimum: int) -> dict:
    import time

    from infra.collection import committed_dataset

    root = Path("/eval-data")
    manifest = root / tag / "dataset.json"
    previous = None
    while True:
        artifacts.reload()
        if manifest.exists():
            raise FileExistsError(f"{manifest} already exists; use a fresh output tag")
        data = committed_dataset(root / data_tag / "demos")
        counts = {k: v for k, v in data.items() if k != "files"}
        if counts != previous:
            print(f"Committed {json.dumps(counts, sort_keys=True)}", flush=True)
            previous = counts
        if data["episodes"] >= minimum:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({"data_tag": data_tag, **data}, indent=2))
            artifacts.commit()
            return counts
        time.sleep(20)


def run_harness(repo: Path, weights: Path, task_arg: str, seed_arg: str, max_steps: int | None,
                log_dir: Path, *, debug_oracle: bool = False,
                debug_ablation: str = "oracle") -> dict:
    import os
    import subprocess
    import sys
    from threading import Event, Thread

    from infra.eval import evaluate, stop
    from infra.eval_diagnostics import episode_diagnostics, read_diagnostics
    from infra.suite import MOCK, PACK, PUBLIC
    from rc_runner.practice import parse_seeds

    tasks = task_arg.split(",") if task_arg else list(PUBLIC + MOCK)
    log_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_path = log_dir / "diagnostics.jsonl"
    diagnostic_read_fd, diagnostic_write_fd = os.pipe()
    diagnostic_errors = []
    gpu_samples = []
    gpu_names = set()
    done = Event()

    def sample_gpu():
        while not done.is_set():
            try:
                sample = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
                                        check=True, capture_output=True, text=True, timeout=2)
                devices = [line.rsplit(",", 1) for line in sample.stdout.strip().splitlines()]
                gpu_samples.append(sum(int(mib) for _, mib in devices))
                gpu_names.update(name.strip() for name, _ in devices)
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            done.wait(2)

    def drain_diagnostics():
        try:
            with os.fdopen(diagnostic_read_fd, "r") as source, diagnostic_path.open("w") as destination:
                for line in source:
                    destination.write(line)
        except Exception as exc:  # noqa: BLE001
            diagnostic_errors.append(exc)

    monitor = Thread(target=sample_gpu, daemon=True)
    reader = Thread(target=drain_diagnostics, daemon=True)
    engine = None
    monitor_started = False
    diagnostic_write_open = True
    reader.start()
    try:
        with (log_dir / "engine.log").open("w") as log:
            engine_env = {**os.environ, "RC_DIAGNOSTIC_FD": str(diagnostic_write_fd)}
            if debug_oracle:
                engine_env["RC_DEBUG_ORACLE"] = "1"
            engine = subprocess.Popen(
                [sys.executable, "-m", "infra.diagnostic_engine", "--host", "127.0.0.1",
                 "--task-packs", str(PACK), "--tasks", ",".join(tasks)],
                cwd="/submission", env=engine_env, pass_fds=(diagnostic_write_fd,),
                stdout=log, stderr=subprocess.STDOUT,
            )
            os.close(diagnostic_write_fd)
            diagnostic_write_open = False
            monitor.start()
            monitor_started = True
            try:
                result = evaluate(
                    "http://127.0.0.1:8090", repo, weights, tasks, parse_seeds(seed_arg), log_dir, max_steps,
                    debug_oracle=debug_oracle, debug_dir=log_dir / "oracle-debug",
                    debug_ablation=debug_ablation,
                )
            except BaseException:
                for path in log_dir.glob("*.log"):
                    print(f"--- {path.name} ---\n" + "\n".join(path.read_text().splitlines()[-12:]), flush=True)
                raise
    finally:
        done.set()
        if engine is not None:
            stop(engine)
        if monitor_started:
            monitor.join()
        if diagnostic_write_open:
            os.close(diagnostic_write_fd)
        reader.join()
    if diagnostic_errors:
        raise RuntimeError(f"diagnostic trace collection failed: {diagnostic_errors[0]}") from diagnostic_errors[0]
    with diagnostic_path.open() as stream:
        traces = read_diagnostics(stream)
    for row in result["episodes"]:
        row["diagnostics"] = episode_diagnostics(traces.get(row["episode_id"]), row)
    return {
        **result,
        "diagnostics_path": str(diagnostic_path),
        "gpu": sorted(gpu_names),
        "sandbox_peak_gpu_mib": max(gpu_samples, default=None),
    }


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=1200)
def smoke(tasks: str, seeds: str, max_steps: int) -> dict:
    from infra.eval import example_policy

    setup()
    repo, weights = example_policy(Path("/scratch"))
    return run_harness(repo, weights, tasks, seeds, max_steps, Path("/scratch/smoke-logs"))


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=5400, volumes={"/eval-data": artifacts})
def experiment(tag: str, arch: str, steps: int, batch: int, tasks: str, seeds: str,
               max_steps: int, train: bool) -> dict:
    import tempfile
    import time

    setup()
    root = Path("/eval-data") / tag
    target = root / arch
    data = root / "demos"
    weights = target / "weights"
    training = target / "training.json"
    if train:
        if not data.is_dir():
            raise ValueError(f"run demo generation first for {tag}")
        if training.exists():
            raise FileExistsError(f"{training} already exists; use --mode eval or a fresh tag")
        target.mkdir(exist_ok=True)
        started = time.monotonic()
        py("-m", "tools.train_bc", "--data", str(data), "--out", str(weights), "--steps", str(steps),
           "--batch", str(batch), "--arch", arch)
        train_s = time.monotonic() - started
        py("scripts/selftest.py", "--weights", str(weights))
        training.write_text(json.dumps({"train_s": train_s}))
        artifacts.commit()
    else:
        train_s = json.loads(training.read_text())["train_s"]
    log_dir = target
    if not train:
        eval_root = target / "evaluations"
        eval_root.mkdir(exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="run-", dir=eval_root))
    result = run_harness(Path("/submission"), weights, tasks, seeds, max_steps or None, log_dir)
    result.update(arch=arch, train_s=train_s, data=json.loads((weights / "config.json").read_text()),
                  policy_image=POLICY_IMAGE, artifact_dir=str(log_dir.relative_to("/eval-data")))
    (log_dir / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=3600, volumes={"/eval-data": artifacts})
def perceive_expert_evaluation(tag: str, seed_arg: str) -> dict:
    import shutil
    import time

    setup()
    repo = Path("/scratch/perceive-expert-repo")
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "manifest.json").write_text(Path("/submission/manifest.perceive_expert.json").read_text())
    for name in ("policy", "perception"):
        target = repo / name
        if not target.exists():
            target.symlink_to(Path("/submission") / name, target_is_directory=True)
    log_dir = Path("/eval-data") / tag / "perceive-expert"
    start = time.monotonic()
    result = run_harness(repo, Path("/weights"), "bolt_to_tray", seed_arg, None, log_dir)
    result.update(policy="PerceiveExpertPolicy", manifest="/submission/manifest.perceive_expert.json",
                  wall_s=time.monotonic() - start, weights="/weights")
    (log_dir / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=3600, volumes={"/eval-data": artifacts})
def privileged_expert_evaluation(tag: str, seed_arg: str) -> dict:
    import io
    import time

    from infra.eval_diagnostics import episode_diagnostics, read_diagnostics, target_samples
    from rc_engine.tasks import builtin_catalog
    from tools.expert import EpisodeDone, Expert

    setup()
    seeds = []
    for token in seed_arg.split(","):
        first, last = map(int, token.split("-"))
        seeds.extend(range(first, last + 1))
    rows = []
    started = time.monotonic()
    for seed in seeds:
        expert = Expert("bolt_to_tray", noise=0, record=False, debug=False,
                        catalog=builtin_catalog(), max_steps=1200, headless=True)
        env = expert.env
        pads = {
            env.model.geom("gripper/left_pad1").id: 1,
            env.model.geom("gripper/right_pad1").id: 2,
        }
        trace_lines = []
        start_heights = {}
        episode_id = f"privileged-bolt-to-tray-{seed}"
        original_step = expert.step

        def observed_step(dq, grip, noisy=False):
            nonlocal start_heights
            if expert.steps == 0:
                start_heights = {
                    goal.part: float(env.data.xpos[env.part_body[goal.part], 2])
                    for goal in env.task.goals
                }
                trace_lines.append(json.dumps([episode_id, 0, list(start_heights), None]))
            try:
                return original_step(dq, grip, noisy=noisy)
            finally:
                if start_heights:
                    samples = target_samples(env, pads, start_heights)
                    trace_lines.append(json.dumps(
                        [episode_id, env.step_count, samples, env.protective_stop]))

        expert.step = observed_step
        episode_start = time.monotonic()
        try:
            expert.run(seed)
        except EpisodeDone:
            pass
        episode_s = time.monotonic() - episode_start
        row = {
            "task": "bolt_to_tray", "seed": seed, "success": bool(expert.success),
            "score": float(expert.score), "steps": int(expert.steps),
            "end_reason": "step_limit" if expert.steps >= expert.max_steps and not expert.success else None,
            "failure_code": None, "protective_stop": env.protective_stop,
            "act": {"calls": 0, "total_s": None, "p50_ms": None, "p95_ms": None},
            "wall_s": episode_s,
        }
        traces = read_diagnostics(io.StringIO("\n".join(trace_lines)))
        row["diagnostics"] = episode_diagnostics(traces.get(episode_id), row)
        rows.append(row)
        env.close()
    result = {"policy": "privileged expert", "task": "bolt_to_tray", "seeds": seeds,
              "wall_s": time.monotonic() - started, "episodes": rows}
    log_dir = Path("/eval-data") / tag / "privileged-expert"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(gpu="H100", cpu=8, memory=65536, timeout=7200, volumes={"/eval-data": artifacts})
def train_h100(tag: str, arch: str, steps: int, batch: int, data_tag: str) -> dict:
    import subprocess
    import time
    from threading import Event, Thread

    setup()
    root = Path("/eval-data") / tag
    target = root / arch
    target.mkdir(parents=True, exist_ok=True)
    data = Path("/eval-data") / (data_tag or tag) / "demos"
    training = target / "training.json"
    weights = target / "weights"
    manifest = root / "dataset.json"
    shard_args = ()
    if manifest.exists():
        if json.loads(manifest.read_text())["data_tag"] != (data_tag or tag):
            raise ValueError(f"{manifest} refers to a different data tag")
        shard_args = ("--shards", str(manifest))
    if training.exists():
        raise FileExistsError(f"{training} already exists; use --mode eval or a fresh tag with --data-tag")
    done = Event()
    samples = []

    def monitor():
        while not done.is_set():
            try:
                report = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                     "--format=csv,noheader,nounits"], text=True, timeout=3)
                samples.append([float(v) for v in report.splitlines()[0].split(",")])
            except (IndexError, OSError, ValueError, subprocess.SubprocessError):
                return
            done.wait(2)

    watch = Thread(target=monitor, daemon=True)
    watch.start()
    start = time.monotonic()
    try:
        py("-m", "tools.train_bc", "--data", str(data), "--out", str(weights),
           "--steps", str(steps), "--batch", str(batch), "--arch", arch, "--device-data", "--tf32", *shard_args)
    finally:
        done.set()
        watch.join()
    train_s = time.monotonic() - start
    py("scripts/selftest.py", "--weights", str(weights))
    result = {"train_s": train_s, "data_tag": data_tag or tag, **json.loads((weights / "config.json").read_text())}
    if samples:
        util, memory, power = list(zip(*samples))
        result.update(gpu_util_pct_mean=sum(util) / len(util), gpu_peak_mib=max(memory),
                      gpu_power_w_mean=sum(power) / len(power))
    training.write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/eval-data": artifacts})
def stage_pi05() -> None:
    from urllib.request import urlretrieve

    from infra.pi05_probe import PI05_REVISION

    setup()
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import hf_hub_download

    root = Path("/eval-data/pi05") / PI05_REVISION
    root.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors"):
        hf_hub_download("lerobot/pi05_base", name, revision=PI05_REVISION, local_dir=root, token=False)
    urlretrieve("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
                root / "paligemma_tokenizer.model")
    artifacts.commit()


@app.function(gpu=GPU, cpu=4, memory=32768, timeout=1200, block_network=True,
              volumes={"/eval-data": artifacts})
def probe_pi05() -> dict:
    import shutil

    from infra.pi05_probe import PI05_REVISION

    setup()
    repo = Path("/scratch/pi05-probe")
    policy = repo / "policy"
    policy.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("/submission/infra/pi05_probe.py", policy / "pi05_probe.py")
    (repo / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3,
                                                   "entry_point": "policy.pi05_probe:PI05Probe"}))
    logs = Path("/scratch/pi05-logs")
    result = run_harness(repo, Path("/eval-data/pi05") / PI05_REVISION, "bolt_to_tray", "9000", 320, logs)
    for line in (logs / "bolt_to_tray.policy.log").read_text().splitlines():
        if line.startswith("PI05_LOAD "):
            result["pi05_load"] = json.loads(line.removeprefix("PI05_LOAD "))
    result.update(checkpoint="lerobot/pi05_base", revision=PI05_REVISION)
    return result


@app.local_entrypoint()
def main(mode: str = "smoke", tag: str = "v13-first", arch: str = "bc", train_seeds: str = "100-131",
         seeds: str = "9000-9003", tasks: str = "", max_steps: int = 0, steps: int = 1000,
         batch: int = 64, output: str = "", shard_size: int = 12, data_tag: str = "", collect_gpu: bool = False,
         minimum: int = 300) -> None:
    for name in (tag, data_tag or tag):
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("tag and data-tag must be directory names")
    if not 0 <= max_steps <= 1200:
        raise ValueError("max-steps must be 0 (full run) or 1–1200")
    if mode == "smoke":
        result = smoke.remote(tasks, seeds, max_steps or 3)
    elif mode in {"pi05", "pi05-probe"}:
        if mode == "pi05":
            stage_pi05.remote()
        result = probe_pi05.remote()
    elif mode == "demos":
        result = demos.remote(tag, train_seeds)
    elif mode == "collect":
        result = collect(tag, train_seeds, shard_size, tasks, collect_gpu)
    elif mode == "interim":
        if not data_tag or tag == data_tag or minimum < 2:
            raise ValueError("interim requires distinct --tag and --data-tag and --minimum of at least 2")
        dataset = freeze_collection.remote(tag, data_tag, minimum)
        arches = ("bc", "goal-cnn")
        training = list(train_h100.starmap((tag, name, steps, batch, data_tag) for name in arches))
        evaluations = list(experiment.starmap((tag, name, steps, batch, tasks, seeds, max_steps, False)
                                              for name in arches))
        result = {"data": dataset, "training": dict(zip(arches, training)),
                  "evaluations": dict(zip(arches, evaluations))}
    elif mode == "train-h100" and arch in {"bc", "goal-cnn", "goal-attention"}:
        result = train_h100.remote(tag, arch, steps, batch, data_tag)
    elif mode in {"experiment", "eval"} and arch in {"bc", "goal-cnn", "goal-attention"}:
        result = experiment.remote(tag, arch, steps, batch, tasks, seeds, max_steps, mode == "experiment")
    elif mode == "perceive-expert":
        policy_call = perceive_expert_evaluation.spawn(tag, seeds)
        expert_call = privileged_expert_evaluation.spawn(tag, seeds)
        result = {"policy": policy_call.get(), "expert": expert_call.get()}
    else:
        raise ValueError("use --mode smoke, demos, collect, interim, train-h100, pi05, pi05-probe, experiment, eval, "
                         "or perceive-expert with --arch bc, goal-cnn, or goal-attention for experiments")
    if output:
        Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
