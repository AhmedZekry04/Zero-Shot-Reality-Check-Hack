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


def py(*args, cwd="/submission", **kwargs):
    import subprocess
    import sys

    return subprocess.run([sys.executable, *args], cwd=cwd, check=True, **kwargs)


def setup():
    for path in ("/scratch/home", "/scratch/tmp"):
        Path(path).mkdir(parents=True, exist_ok=True)


def bc_submission():
    import shutil
    import tempfile

    repo = Path(tempfile.mkdtemp(prefix="bc-", dir="/scratch"))
    shutil.copytree("/submission/policy", repo / "policy", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts").mkdir()
    for script in ("selftest.py", "make_example_weights.py"):
        shutil.copyfile(f"/submission/scripts/{script}", repo / "scripts" / script)
    (repo / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3,
                                                   "entry_point": "policy.bc:BCPolicy"}))
    return repo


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
def collect_shard(tag: str, task: str, first: int, last: int, square_frames: int = 0) -> dict:
    return record_shard(tag, task, first, last, "osmesa", square_frames)


@app.function(gpu="L4", cpu=2, memory=4096, timeout=1800, max_containers=16, volumes={"/eval-data": artifacts})
def collect_shard_l4(tag: str, task: str, first: int, last: int, square_frames: int = 0) -> dict:
    return record_shard(tag, task, first, last, "egl", square_frames)


def record_shard(tag: str, task: str, first: int, last: int, backend: str, square_frames: int = 0, *,
                 safety_settings: dict | None = None) -> dict:
    import numpy as np

    from infra.collection import require_receipt_settings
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
        if result.get("square_frames", 0) != square_frames:
            raise ValueError(f"{receipt} used different frame dimensions; use a fresh tag or disjoint seeds")
        if safety_settings is None:
            require_receipt_settings(receipt, result, {"safety_revision": None, "safety_stop": None})
        else:
            require_receipt_settings(receipt, result, safety_settings)
        return result
    task_packs = PACK if task in MOCK else write_pack(Path("/scratch/training-pack"))
    env = {**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend, "LP_NUM_THREADS": "2"}
    frame_args = ("--square-frames", str(square_frames)) if square_frames else ("--goal-views",)
    safety_args = ()
    if safety_settings is not None:
        env["RC_SAFETY_STOP"] = "enforce"
        safety_args = ("--safe-motion",)
    py("-m", "tools.expert", "--task", task, "--seeds", f"{first}-{last}",
       "--task-packs", str(task_packs), "--out", str(data / prefix), "--noise", "0.03",
       "--keep", "success", "--render-width", str(square_frames or 192), "--max-steps", "1200",
       *frame_args, *safety_args, env=env)
    episodes, frames = 0, 0
    for path in sorted(data.glob(f"{prefix}_part*.npz")):
        with np.load(path) as demo:
            episodes += len(np.unique(demo["eps"]))
            frames += len(demo["eps"])
    result = {"task": task, "first": first, "last": last, "attempted": last - first + 1,
              "episodes": episodes, "frames": frames, "render_backend": backend, "square_frames": square_frames}
    if safety_settings is not None:
        result.update(safety_settings)
    receipt.write_text(json.dumps(result))
    artifacts.commit()
    return result


def collect(tag: str, train_seeds: str, shard_size: int, task_arg: str = "", gpu: bool = False,
            square_frames: int = 0) -> dict:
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
    if square_frames not in {0, 224}:
        raise ValueError("square-frames must be 0 (default) or 224")
    args = [(tag, task, start, min(start + shard_size - 1, last), square_frames)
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
def freeze_collection(tag: str, data_tag: str, minimum: int, expected_receipts: dict | None = None) -> dict:
    import time

    from infra.collection import committed_dataset

    root = Path("/eval-data")
    manifest = root / tag / "dataset.json"
    previous = None
    while True:
        artifacts.reload()
        if manifest.exists():
            raise FileExistsError(f"{manifest} already exists; use a fresh output tag")
        data = committed_dataset(root / data_tag / "demos", expected_receipts)
        counts = {k: v for k, v in data.items() if k != "files"}
        if counts != previous:
            print(f"Committed {json.dumps(counts, sort_keys=True)}", flush=True)
            previous = counts
        if data["episodes"] >= minimum:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({"data_tag": data_tag, **data,
                                            **({"collection_settings": expected_receipts} if expected_receipts else {})},
                                           indent=2))
            artifacts.commit()
            return counts
        time.sleep(20)


@app.function(cpu=2, memory=4096, timeout=1800, max_containers=64, volumes={"/eval-data": artifacts})
def pose_shard(tag: str, split: str, task: str, first: int, last: int, keypoints: bool = False) -> dict:
    from zipfile import is_zipfile

    from infra.suite import PACK
    from infra.training_pack import write_pack

    setup()
    output = Path("/eval-data") / tag / ("keypoints" if keypoints else "poses") / split / f"{task}_{first}-{last}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not is_zipfile(output):
        pack = PACK if split == "heldout" else write_pack(Path("/scratch/training-pack"))
        py("-m", "tools.render_poses", "--task", task, "--pack", str(pack),
           "--first", str(first), "--last", str(last), "--output", str(output), *(("--keypoints",) if keypoints else ()),
           env={**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "LP_NUM_THREADS": "2"})
        artifacts.commit()
    return {"file": str(output.relative_to("/eval-data")), "scenes": last - first + 1}


def collect_poses(tag: str, split: str, seed_arg: str, shard_size: int, task_arg: str, keypoints: bool = False) -> dict:
    from infra.suite import MOCK, PUBLIC
    from infra.training_pack import FIRST_SEED, LAST_SEED, pack

    allowed = {"train": ([task["task_id"] for task in pack()["tasks"]], FIRST_SEED, LAST_SEED),
               "heldout": (PUBLIC + MOCK, 9000, 9999)}
    names, lower, upper = allowed[split]
    first, last = map(int, seed_arg.split("-"))
    if not lower <= first <= last <= upper or not 1 <= shard_size <= 128:
        raise ValueError(f"{split} pose seeds must be in {lower}–{upper} and shard-size must be 1–128")
    tasks = task_arg.split(",") if task_arg else names
    if len(tasks) != len(set(tasks)) or not set(tasks).issubset(names):
        raise ValueError(f"pose collection requires distinct {split} task IDs")
    shards = list(pose_shard.starmap((tag, split, task, start, min(start + shard_size - 1, last), keypoints)
                                     for start in range(first, last + 1, shard_size) for task in tasks))
    return {"tag": tag, "split": split, "scenes": sum(row["scenes"] for row in shards), "shards": shards}


@app.function(gpu=GPU, cpu=4, memory=32768, timeout=3600, volumes={"/eval-data": artifacts})
def train_poses(tag: str, data_tag: str, steps: int, batch: int, keypoints: bool = False) -> dict:
    setup()
    data = Path("/eval-data") / (data_tag or tag) / ("keypoints" if keypoints else "poses")
    out = Path("/eval-data") / tag / "pose-model"
    report = out / "pose.json"
    if report.exists():
        raise FileExistsError(f"{report} already exists; use a new tag")
    py("-m", "tools.train_keypoints" if keypoints else "tools.train_pose",
       "--train", str(data / "train"), "--heldout", str(data / "heldout"),
       "--out", str(out), "--steps", str(steps), "--batch", str(batch))
    artifacts.commit()
    return json.loads(report.read_text())


def run_harness(repo: Path, weights: Path, task_arg: str, seed_arg: str, max_steps: int | None,
                log_dir: Path, *, timing_samples: bool = False) -> dict:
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
            result = evaluate("http://127.0.0.1:8090", repo, weights, tasks, parse_seeds(seed_arg), log_dir, max_steps,
                              timing_samples=timing_samples)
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


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=5400, block_network=True,
              volumes={"/eval-data": artifacts})
def evaluate_camera(tag: str, tasks: str, seeds: str, max_steps: int) -> dict:
    import shutil
    import tempfile

    setup()
    root = Path("/eval-data") / tag / "pose-model"
    repo = Path("/scratch/camera-repo")
    repo.mkdir()
    shutil.copytree("/submission/policy", repo / "policy", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3,
                                                   "entry_point": "policy.camera:CameraPolicy"}))
    eval_root = root / "evaluations"
    eval_root.mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="run-", dir=eval_root))
    result = run_harness(repo, root, tasks, seeds, max_steps or None, logs)
    result.update(policy_image=POLICY_IMAGE, artifact_dir=str(logs.relative_to("/eval-data")))
    (logs / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=5400, volumes={"/eval-data": artifacts})
def experiment(tag: str, arch: str, steps: int, batch: int, tasks: str, seeds: str,
               max_steps: int, train: bool) -> dict:
    import tempfile
    import time

    setup()
    repo = bc_submission()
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
        py("scripts/selftest.py", "--weights", str(weights), cwd=repo)
        training.write_text(json.dumps({"train_s": train_s}))
        artifacts.commit()
    else:
        train_s = json.loads(training.read_text())["train_s"]
    log_dir = target
    if not train:
        eval_root = target / "evaluations"
        eval_root.mkdir(exist_ok=True)
        log_dir = Path(tempfile.mkdtemp(prefix="run-", dir=eval_root))
    result = run_harness(repo, weights, tasks, seeds, max_steps or None, log_dir)
    result.update(arch=arch, train_s=train_s, data=json.loads((weights / "config.json").read_text()),
                  policy_image=POLICY_IMAGE, artifact_dir=str(log_dir.relative_to("/eval-data")))
    (log_dir / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(gpu="H100", cpu=8, memory=65536, timeout=7200, volumes={"/eval-data": artifacts})
def train_h100(tag: str, arch: str, steps: int, batch: int, data_tag: str,
               dagger_tags: tuple[str, ...] = ()) -> dict:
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
    dagger_args = tuple(arg for name in dagger_tags for arg in ("--dagger", str(root.parent / name / "dagger.json")))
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
           "--steps", str(steps), "--batch", str(batch), "--arch", arch, "--device-data", "--tf32",
           *shard_args, *dagger_args)
    finally:
        done.set()
        watch.join()
    train_s = time.monotonic() - start
    py("scripts/selftest.py", "--weights", str(weights), cwd=bc_submission())
    result = {"train_s": train_s, "data_tag": data_tag or tag, **json.loads((weights / "config.json").read_text())}
    if dagger_tags:
        result["dagger_tags"] = dagger_tags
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

    from infra.pi05_artifacts import stage_tokenizer
    from infra.pi05_probe import PI05_REVISION

    setup()
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import hf_hub_download

    root = Path("/eval-data/pi05") / PI05_REVISION
    root.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors"):
        if not (root / name).is_file():
            hf_hub_download("lerobot/pi05_base", name, revision=PI05_REVISION, local_dir=root, token=False)
    stage_tokenizer(root / "paligemma_tokenizer.model")
    if not (root / "GEMMA_TERMS.html").is_file():
        urlretrieve("https://ai.google.dev/gemma/terms", root / "GEMMA_TERMS.html")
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


@app.function(gpu="H100", cpu=8, memory=65536, timeout=3600, block_network=True,
              volumes={"/eval-data": artifacts})
def train_pi05_pilot(tag: str, data_tag: str, steps: int, batch: int) -> dict:
    import shutil

    from infra.pi05_probe import PI05_REVISION

    setup()
    root = Path("/eval-data")
    out = root / tag / "pi05-pilot"
    base = root / "pi05" / PI05_REVISION
    manifest = root / tag / "dataset.json"
    training = out / "training.json"
    data = json.loads(manifest.read_text())
    if data["data_tag"] != data_tag:
        raise ValueError(f"{manifest} refers to a different dataset")
    if training.exists():
        raise FileExistsError(f"{training} already exists")
    py("-m", "tools.train_pi05", "--base", str(base), "--data", str(root / data_tag / "demos"),
       "--manifest", str(manifest), "--out", str(out), "--steps", str(steps), "--batch", str(batch))
    shutil.copyfile(base / "GEMMA_TERMS.html", out / "GEMMA_TERMS.html")
    (out / "Notice").write_text(
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms.\n"
        "The adapter was generated by LoRA fine-tuning LeRobot pi05_base for the Reality Check UR12e.\n"
        "Confirm redistribution eligibility before publishing any model or adapter.\n"
    )
    artifacts.commit()
    return json.loads(training.read_text())


@app.function(gpu="RTX-PRO-6000", cpu=4, memory=49152, timeout=5400, block_network=True,
              volumes={"/eval-data": artifacts})
def evaluate_pi05_pilot(tag: str, tasks: str, seeds: str, max_steps: int) -> dict:
    import shutil
    import tempfile

    from infra.pi05_probe import PI05_REVISION

    setup()
    root = Path("/eval-data")
    pilot = root / tag / "pi05-pilot"
    repo, weights = Path("/scratch/pi05-pilot-repo"), Path("/scratch/pi05-pilot-weights")
    repo.mkdir()
    weights.mkdir()
    shutil.copytree("/submission/policy", repo / "policy", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "manifest.json").write_text(json.dumps({"contract": "v0", "schema_version": 3,
                                                   "entry_point": "policy.pi05:PI05PolicyUR12e"}))
    (weights / "base").symlink_to(root / "pi05" / PI05_REVISION, target_is_directory=True)
    for name in ("adapter", "ur12e.json", "GEMMA_TERMS.html", "Notice"):
        (weights / name).symlink_to(pilot / name)
    evaluations = pilot / "evaluations"
    evaluations.mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="run-", dir=evaluations))
    result = run_harness(repo, weights, tasks, seeds, max_steps or None, logs)
    result.update(training=json.loads((pilot / "training.json").read_text()),
                  policy_image=POLICY_IMAGE, artifact_dir=str(logs.relative_to("/eval-data")))
    (logs / "result.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.local_entrypoint()
def main(mode: str = "smoke", tag: str = "v13-first", arch: str = "bc", train_seeds: str = "100-131",
         seeds: str = "9000-9003", tasks: str = "", max_steps: int = 0, steps: int = 1000,
         batch: int = 64, output: str = "", shard_size: int = 12, data_tag: str = "", collect_gpu: bool = False,
         minimum: int = 300, square_frames: int = 0) -> None:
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
    elif mode == "pi05-pilot":
        if not data_tag or tag == data_tag or minimum < 2:
            raise ValueError("pi05-pilot requires distinct --tag and --data-tag and --minimum of at least 2")
        dataset = freeze_collection.remote(tag, data_tag, minimum)
        stage_pi05.remote()
        training = train_pi05_pilot.remote(tag, data_tag, steps, batch)
        evaluation = evaluate_pi05_pilot.remote(tag, tasks, seeds, max_steps)
        result = {"data": dataset, "training": training, "evaluation": evaluation}
    elif mode == "pi05-pilot-eval":
        result = evaluate_pi05_pilot.remote(tag, tasks, seeds, max_steps)
    elif mode == "demos":
        result = demos.remote(tag, train_seeds)
    elif mode == "collect":
        result = collect(tag, train_seeds, shard_size, tasks, collect_gpu, square_frames)
    elif mode in {"pose-data", "keypoint-data"}:
        result = collect_poses(tag, "train", train_seeds, shard_size, tasks, mode == "keypoint-data")
    elif mode in {"pose-heldout", "keypoint-heldout"}:
        result = collect_poses(tag, "heldout", seeds, shard_size, tasks, mode == "keypoint-heldout")
    elif mode in {"pose-train", "keypoint-train"}:
        result = train_poses.remote(tag, data_tag, steps, batch, mode == "keypoint-train")
    elif mode == "camera-eval":
        result = evaluate_camera.remote(tag, tasks, seeds, max_steps)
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
    else:
        raise ValueError("use --mode smoke, demos, collect, pose-data, pose-heldout, pose-train, keypoint-data, "
                         "keypoint-heldout, keypoint-train, camera-eval, interim, "
                         "train-h100, pi05, pi05-probe, pi05-pilot, pi05-pilot-eval, experiment, or eval "
                         "with --arch bc, goal-cnn, or goal-attention for experiments")
    if output:
        Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
