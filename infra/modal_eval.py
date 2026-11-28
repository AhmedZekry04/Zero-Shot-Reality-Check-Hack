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
        .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "scripts", "/submission/scripts", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "tools", "/submission/tools", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "engine/rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "runner/rc_runner", "/opt/rc-eval/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "checks/rc_checks/rc_checks", "/opt/rc-eval/rc_checks", ignore=["**/__pycache__"])
    )
app = modal.App("zeroshot-heldout-eval", image=image)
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


def run_harness(repo: Path, weights: Path, task_arg: str, seed_arg: str, max_steps: int | None,
                log_dir: Path) -> dict:
    import subprocess
    import sys
    from threading import Event, Thread

    from infra.eval import evaluate, stop
    from infra.suite import MOCK, PACK, PUBLIC
    from rc_runner.practice import parse_seeds

    tasks = task_arg.split(",") if task_arg else list(PUBLIC + MOCK)
    log_dir.mkdir(parents=True, exist_ok=True)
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

    monitor = Thread(target=sample_gpu, daemon=True)
    with (log_dir / "engine.log").open("w") as log:
        engine = subprocess.Popen(
            [sys.executable, "-m", "rc_engine", "--host", "127.0.0.1", "--task-packs", str(PACK),
             "--tasks", ",".join(tasks)], cwd="/submission", stdout=log, stderr=subprocess.STDOUT,
        )
        monitor.start()
        try:
            result = evaluate("http://127.0.0.1:8090", repo, weights, tasks, parse_seeds(seed_arg), log_dir, max_steps)
        except BaseException:
            for path in log_dir.glob("*.log"):
                print(f"--- {path.name} ---\n" + "\n".join(path.read_text().splitlines()[-12:]), flush=True)
            raise
        finally:
            done.set()
            stop(engine)
            monitor.join()
    return {**result, "gpu": sorted(gpu_names), "sandbox_peak_gpu_mib": max(gpu_samples, default=None)}


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=1200)
def smoke(tasks: str, seeds: str, max_steps: int) -> dict:
    from infra.eval import example_policy

    setup()
    repo, weights = example_policy(Path("/scratch"))
    return run_harness(repo, weights, tasks, seeds, max_steps, Path("/scratch/smoke-logs"))


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=5400, volumes={"/eval-data": artifacts})
def experiment(tag: str, arch: str, steps: int, batch: int, tasks: str, seeds: str,
               max_steps: int, train: bool) -> dict:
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
    result = run_harness(Path("/submission"), weights, tasks, seeds, max_steps or None, target)
    result.update(arch=arch, train_s=train_s, data=json.loads((weights / "config.json").read_text()),
                  policy_image=POLICY_IMAGE)
    (target / "result.json").write_text(json.dumps(result, indent=2))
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
         batch: int = 64, output: str = "") -> None:
    if Path(tag).name != tag or tag in {"", ".", ".."}:
        raise ValueError("tag must be a directory name")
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
    elif mode in {"experiment", "eval"} and arch in {"bc", "goal-cnn", "goal-attention"}:
        result = experiment.remote(tag, arch, steps, batch, tasks, seeds, max_steps, mode == "experiment")
    else:
        raise ValueError("use --mode smoke, demos, pi05, pi05-probe, experiment, or eval "
                         "with --arch bc, goal-cnn, or goal-attention for experiments")
    if output:
        Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
