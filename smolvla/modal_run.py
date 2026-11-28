"""Modal entry points for the SmolVLA baseline."""

import asyncio
import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from unittest.mock import patch

import modal

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_BUNDLE", ROOT.parent / "rc-pack-attached/reality-check-practice"))
REFERENCE = Path(os.environ.get("RC_REFERENCE", ROOT.parent / "Zero-Shot-SmolVLA-reference"))
REFERENCE_REVISION = "46885d9"
PACK_REVISION = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
BASE_ID = "lerobot/smolvla_base"
BASE_REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
ARTIFACTS = Path("/smolvla-data")
SOURCE = Path("/source")
image = None
if modal.is_local():
    if (BUNDLE / "PUBLISHED_FROM").read_text().strip() != PACK_REVISION:
        raise ValueError(f"RC_BUNDLE must be the attached contestant pack {PACK_REVISION}")
    revision = subprocess.check_output(
        ["git", "-C", str(REFERENCE), "rev-parse", "--short=7", "HEAD"], text=True
    ).strip()
    if revision != REFERENCE_REVISION:
        raise ValueError(f"RC_REFERENCE must be pinned to {REFERENCE_REVISION}, got {revision}")
    refs = ("infra/training_pack.py", "infra/eval.py", "infra/suite.py", "infra/modal_eval.py",
            "infra/mock_tasks/suite.json", "tools/expert.py", "policy/skills.py")
    for path in refs:
        if (REFERENCE / path).read_bytes() != subprocess.check_output(
            ["git", "-C", str(REFERENCE), "show", f"{REFERENCE_REVISION}:{path}"]
        ):
            raise ValueError(f"modified pinned harness file: {path}")
    release = json.loads((BUNDLE / "runtime/release.json").read_text())["image"]
    pinned_image = f"{release['repository']}@{release['platform_digests']['linux/amd64']}"
    image = (
        modal.Image.from_registry(pinned_image)
        .dockerfile_commands("ENTRYPOINT []")
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "OPENBLAS_NUM_THREADS": "1",
              "OMP_NUM_THREADS": "2", "PYTHONPATH": "/source:/reference:/bundle",
              "HF_HOME": "/scratch/hf", "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_TELEMETRY": "1",
              "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(BUNDLE / "engine/rc_engine", "/bundle/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "runner/rc_runner", "/bundle/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "checks/rc_checks/rc_checks", "/bundle/rc_checks", ignore=["**/__pycache__"])
        .add_local_dir(ROOT / "smolvla", "/source/smolvla", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "starter/scripts", "/source/scripts", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "starter/rc_sdk", "/source/rc_sdk", ignore=["**/__pycache__"])
        .add_local_file(BUNDLE / "starter/examples/smolvla/smolvla.py", "/source/base_example.py")
        .add_local_file(BUNDLE / "runtime/release.json", "/opt/rc-eval/release.json")
    )
    for path in refs:
        image = image.add_local_file(REFERENCE / path, f"/reference/{path}")

app = modal.App("smolvla-ur12e-1795877809", image=image)
data_volume = modal.Volume.from_name("smolvla-ur12e-data-1795877809", create_if_missing=True)
model_volume = modal.Volume.from_name("smolvla-ur12e-models-1795877809", create_if_missing=True)
pilot_volume = modal.Volume.from_name("smolvla-independent-pilot-1795877809", create_if_missing=True)
PILOT = Path("/smolvla-pilot")


def run_python(*args: str, env: dict | None = None) -> None:
    subprocess.run([sys.executable, *args], cwd=SOURCE, env=env, check=True)


def valid_tag(tag: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", tag):
        raise ValueError(f"invalid tag: {tag!r}")
    return tag


@app.function(cpu=2, memory=6144, timeout=2400, max_containers=18,
              volumes={str(ARTIFACTS): data_volume})
def collect_shard(tag: str, task: str, first: int, last: int) -> dict:
    import time

    import numpy as np
    from infra.training_pack import FIRST_SEED, LAST_SEED, pack, write_pack

    if not FIRST_SEED <= first <= last <= LAST_SEED or task not in {
        spec["task_id"] for spec in pack()["tasks"]
    }:
        raise ValueError("only training-only compositions and seeds are allowed")
    started = time.monotonic()
    root = ARTIFACTS / valid_tag(tag) / "demos"
    root.mkdir(parents=True, exist_ok=True)
    stem = root / f"{task}_{first}-{last}"
    receipt = stem.with_suffix(".json")
    if receipt.is_file():
        result = json.loads(receipt.read_text())
        if result.get("contestant_pack") != PACK_REVISION:
            raise ValueError(f"stale demonstration receipt: {receipt}; use a new tag")
        return result
    pack_dir = write_pack(Path("/scratch/smolvla-training-pack"))
    env = {**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "LP_NUM_THREADS": "2"}
    run_python("-m", "smolvla.expert", "--task", task, "--seeds", f"{first}-{last}",
               "--task-packs", str(pack_dir), "--out", str(stem), "--noise", "0",
               "--keep", "success", "--goal-views", "--render-width", "224", "--square-frames", "224", env=env)
    frames, episodes = 0, 0
    for shard in root.glob(f"{stem.name}_part*.npz"):
        with np.load(shard) as data:
            frames += len(data["eps"])
            episodes += len(np.unique(data["eps"]))
    result = {"task": task, "first": first, "last": last, "frames": frames, "episodes": episodes,
              "noise": 0, "reference_revision": REFERENCE_REVISION,
              "contestant_pack": PACK_REVISION, "seconds": time.monotonic() - started}
    receipt.write_text(json.dumps(result))
    data_volume.commit()
    return result


def collect_all(tag: str, first: int, last: int, tasks: str, shard_size: int) -> None:
    sys.path.insert(0, str(REFERENCE))
    from infra.training_pack import FIRST_SEED, LAST_SEED, pack

    available = [spec["task_id"] for spec in pack()["tasks"]]
    chosen = tasks.split(",") if tasks else available
    if not set(chosen) <= set(available) or len(set(chosen)) != len(chosen):
        raise ValueError("unknown or repeated training task")
    if shard_size < 1 or not FIRST_SEED <= first <= last <= LAST_SEED:
        raise ValueError("invalid training seed range or shard size")
    work = [(tag, task, start, min(last, start + shard_size - 1))
            for task in chosen for start in range(first, last + 1, shard_size)]
    episodes = frames = 0
    for result in collect_shard.starmap(work, order_outputs=False):
        print(json.dumps(result), flush=True)
        episodes += result["episodes"]
        frames += result["frames"]
    print(f"{tag}: {episodes} successful episodes, {frames} frames", flush=True)


@app.function(gpu=["H100", "A100", "A10G"], cpu=16, memory=32768, timeout=7200, max_containers=1,
              volumes={str(PILOT): pilot_volume})
def pilot_render(tag: str, jobs: list, revised: bool = False) -> dict:
    import resource
    from threading import Event, Thread

    start = time.monotonic()
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    samples, finished = [], Event()

    def sample_gpu():
        while not finished.is_set():
            output = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                              "--format=csv,noheader,nounits"], text=True)
            samples.extend(int(n) for n in output.splitlines())
            finished.wait(2)

    probe = Thread(target=sample_gpu, daemon=True)
    probe.start()
    try:
        with TemporaryDirectory(prefix="smolvla-pilot-", dir="/scratch") as work:
            scratch = Path(work)
            env = {**os.environ, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                   "RC_SAFETY_STOP": "enforce", "OMP_NUM_THREADS": "1"}
            children = [
                subprocess.Popen([sys.executable, "-m", "smolvla.independent_data", task, str(first), str(last),
                                  str(limit), str(scratch / f"{task}-{first}"),
                                  "--mock-suite", "/reference/infra/mock_tasks/suite.json",
                                  *(("--revised",) if revised else ())], cwd=SOURCE, env=env)
                for task, first, last, limit in jobs
            ]
            failures = [child.wait() for child in children]
            if any(failures):
                raise RuntimeError(f"pilot workers failed: {failures}")
            target = PILOT / valid_tag(tag) / "raw"
            shutil.copytree(scratch, target)
            receipts = {p.parent.name: json.loads(p.read_text()) for p in target.glob("*/receipt.json")}
            successes = sum(row.get("success", 0) for row in receipts.values())
            attempts = sum(sum(row.values()) for row in receipts.values())
            elapsed = time.monotonic() - start
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            result = {"gpu": gpu, "seconds": elapsed, "mean_gpu_util_pct": sum(samples) / len(samples) if samples else None,
                      "mean_used_child_cpu_cores": (usage.ru_utime + usage.ru_stime) / elapsed,
                      "successes": successes, "successes_per_minute": successes * 60 / elapsed, "workers": len(jobs),
                      "attempts": attempts, "success_rate": successes / attempts, "receipts": receipts}
            (target.parent / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
            pilot_volume.commit()
            return result
    finally:
        finished.set()
        probe.join(timeout=20)


@app.function(cpu=12, memory=32768, timeout=7200, block_network=True, volumes={str(PILOT): pilot_volume})
def pilot_export(tag: str, minimum: int, revised: bool = False, quotas: dict | None = None) -> dict:
    from smolvla.independent_data import QUOTAS, export
    from smolvla.revised_pilot import QUOTAS as REVISED_QUOTAS

    root = PILOT / valid_tag(tag)
    paths = sorted((root / "raw").glob("*/*.npz"))
    required_tasks = (REVISED_QUOTAS if revised else QUOTAS) if quotas is None else quotas
    if len(paths) < minimum or len(paths) > 200 or not all(
            any(p.parent.name.startswith(task + "-") for p in paths) for task in required_tasks):
        raise ValueError(f"need {minimum}–200 successes covering all {len(required_tasks)} tasks, collected {len(paths)}")
    uri = f"smolvla-independent-pilot-1795877809:/{tag}/lerobot"
    mocks = json.loads(Path("/reference/infra/mock_tasks/suite.json").read_text())["tasks"]
    with TemporaryDirectory(prefix="smolvla-pilot-export-", dir="/scratch") as work:
        output = Path(work) / "lerobot"
        report = export(paths, output, uri, mocks, revised=revised)
        if quotas is not None and report["task_counts"] != quotas:
            raise ValueError("exported shard does not meet its task quotas")
        started = time.monotonic()
        shutil.copytree(output, root / "lerobot")
        report["phase_seconds"]["stage"] = time.monotonic() - started
    (root / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    pilot_volume.commit()
    return report


@app.function(cpu=12, memory=32768, timeout=7200, block_network=True, volumes={str(PILOT): pilot_volume})
def pilot_merge(tag: str, shards: list) -> dict:
    from smolvla.independent_data import merge_exports

    root = PILOT / valid_tag(tag)
    root.mkdir(exist_ok=False)
    mocks = json.loads(Path("/reference/infra/mock_tasks/suite.json").read_text())["tasks"]
    uri = f"smolvla-independent-pilot-1795877809:/{tag}/lerobot"
    with TemporaryDirectory(prefix="smolvla-pilot-merge-", dir="/scratch") as work:
        output = Path(work) / "lerobot"
        report = merge_exports([(PILOT / valid_tag(name) / "lerobot", receipt) for name, receipt in shards],
                               output, uri, mocks)
        started = time.monotonic()
        shutil.copytree(output, root / "lerobot")
        report["phase_seconds"]["stage"] = time.monotonic() - started
    (root / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    pilot_volume.commit()
    return report


async def convert_revised_shards(tag, jobs, count):
    generation = pilot_render.with_options(cpu=12, max_containers=1)
    conversion = pilot_export.with_options(max_containers=2)

    async def convert(i, work):
        shard = f"{tag}-shard-{i}"
        quotas = Counter()
        for task, _, _, quota in work:
            quotas[task] += quota
        print(json.dumps({shard: await generation.remote.aio(shard, work, True)}, indent=2), flush=True)
        receipt = await conversion.remote.aio(shard, sum(quotas.values()), True, dict(quotas))
        print(json.dumps({shard: receipt}, indent=2), flush=True)
        return shard, receipt

    shards = await asyncio.gather(*(convert(i, jobs[i::count]) for i in range(count)))
    print(json.dumps(await pilot_merge.remote.aio(tag, shards), indent=2), flush=True)


@app.local_entrypoint()
def independent_pilot(tag: str, smoke: bool = False, revised: bool = False, only: str = "",
                      sharded: bool = False) -> None:
    from smolvla.independent_data import FIRST_SEED, QUOTAS
    from smolvla import revised_pilot

    valid_tag(tag)
    if only and not (revised and smoke):
        raise ValueError("task selection is available only for the revised smoke")
    if sharded and (not revised or smoke):
        raise ValueError("sharded conversion requires the full revised pilot")
    jobs = []
    if revised:
        workers = revised_pilot.WORKERS_PER_TASK
        chosen = set(only.split(",")) if only else set(revised_pilot.QUOTAS)
        if not chosen <= revised_pilot.QUOTAS.keys():
            raise ValueError(f"unknown smoke tasks: {chosen - revised_pilot.QUOTAS.keys()}")
        for i, (task, quota) in enumerate(revised_pilot.QUOTAS.items()):
            if task not in chosen:
                continue
            for j in range(1 if smoke else workers):
                first = revised_pilot.FIRST_SEED + (i * workers + j) * revised_pilot.STRIPE
                jobs.append((task, first, first + (19 if smoke else revised_pilot.STRIPE - 1),
                             1 if smoke else quota // workers + (j < quota % workers)))
        if sharded:
            asyncio.run(convert_revised_shards(tag, jobs, workers))
            return
        print(json.dumps(pilot_render.with_options(cpu=24).remote(tag, jobs, True), indent=2), flush=True)
        if not smoke:
            print(json.dumps(pilot_export.remote(tag, 200, True), indent=2), flush=True)
        return
    for i, (task, quota) in enumerate(QUOTAS.items()):
        start = FIRST_SEED + 250 * i
        if smoke:
            jobs.append((task, start, start + 19, 1))
        else:
            for j in range(4):
                first = start + 60 * j
                jobs.append((task, first, first + 59, quota // 4 + (j < quota % 4)))
    print(json.dumps(pilot_render.remote(tag, jobs), indent=2), flush=True)
    print(json.dumps(pilot_export.remote(tag, 4 if smoke else 100), indent=2), flush=True)


@app.function(cpu=2, memory=4096, timeout=1800, volumes={str(ARTIFACTS): model_volume})
def stage_models() -> None:
    from huggingface_hub import snapshot_download

    base = ARTIFACTS / "base"
    snapshot_download(BASE_ID, revision=BASE_REV, local_dir=base, token=False,
                      allow_patterns=["config.json", "model.safetensors", "policy_*processor*"])
    snapshot_download(VLM_ID, revision=VLM_REV, local_dir=base / "vlm", token=False,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"])
    model_volume.commit()
    print(f"Staged {BASE_REV} and {VLM_REV}", flush=True)


@app.local_entrypoint()
def prepare(tag: str = "a4979fc-exact-r2", first: int = 25000, last: int = 25000,
            tasks: str = "", shard_size: int = 1, smoke: bool = False, output: str = "") -> None:
    staging = stage_models.spawn()
    collect_all(tag, first, last, tasks, shard_size)
    staging.get()
    if smoke:
        smoke_tag = f"{tag}-smoke"
        dataset = convert_data.remote(tag, 8)
        result = train_model.remote(tag, dataset, smoke_tag, 200, 8, 1e-4, 1200)
        print(json.dumps(result), flush=True)
        selftest.remote(smoke_tag)
        evaluate(smoke_tag, "9000", 120, "bolt_to_tray", 0, output)


@app.function(cpu=8, memory=24576, timeout=2700, block_network=True,
              volumes={str(ARTIFACTS): data_volume})
def convert_data(tag: str, episode_limit: int) -> str:
    from smolvla.data import conversion_name, demo_shards

    data_volume.reload()
    data = ARTIFACTS / valid_tag(tag)
    demos = data / "demos"
    shards = [shard.name for shard in demo_shards(demos)]
    name = conversion_name(shards, episode_limit)
    target = data / name
    receipt = target / "conversion.json"
    if receipt.is_file():
        report = json.loads(receipt.read_text())
        if report.get("contestant_pack") != PACK_REVISION or report.get("source_shards") != shards:
            raise ValueError(f"dataset receipt does not match source shards: {receipt}")
        return name
    with TemporaryDirectory(prefix="smolvla-convert-", dir="/scratch") as work:
        scratch = Path(work) / name
        run_python("-m", "smolvla.data", str(demos), str(scratch), "--limit", str(episode_limit))
        report = json.loads((scratch / "conversion.json").read_text())
        if report["source_shards"] != shards:
            raise ValueError(f"source shards changed during conversion: {demos}")
        shutil.copytree(scratch, target)
    data_volume.commit()
    return name


@app.function(cpu=4, memory=12288, timeout=2700, volumes={str(ARTIFACTS): data_volume})
def real_dataset(tag: str = "a4979fc-real-v3") -> dict:
    from huggingface_hub import snapshot_download

    from smolvla.real_data import REPO_ID, REVISION, adapt

    target = ARTIFACTS / valid_tag(tag) / "lerobot"
    receipt = target / "real_conversion.json"
    if receipt.is_file():
        report = json.loads(receipt.read_text())
        if report["revision"] != REVISION:
            raise ValueError(f"unexpected real dataset revision: {report['revision']}")
        return report
    scratch = Path("/scratch/smolvla-real-dataset")
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, token=False, local_dir=scratch,
                      allow_patterns=["README.md", "data/**", "meta/**", "videos/**"])
    report = adapt(scratch)
    shutil.copytree(scratch, target, ignore=shutil.ignore_patterns(".cache"))
    data_volume.commit()
    print(json.dumps(report), flush=True)
    return report


@app.function(gpu=os.environ.get("SMOLVLA_TRAIN_GPU") or ["H100", "A100"],
              cpu=8, memory=49152, timeout=7800, block_network=True,
              volumes={"/smolvla-data": data_volume.with_mount_options(read_only=True),
                       "/smolvla-models": model_volume})
def train_model(data_tag: str, dataset: str, tag: str, steps: int, batch: int,
                lr: float, max_seconds: int, final_export: dict | None = None, checkpoint_every: int = 0,
                tracking_error_input: bool = False, phase_balanced: bool = False) -> dict:
    import torch

    started = time.monotonic()
    print(f"Training on {torch.cuda.get_device_name()}; dataset={data_tag}/{dataset}", flush=True)
    models = Path("/smolvla-models")
    target = models / valid_tag(tag)
    if target.exists():
        raise FileExistsError(target)
    source = ARTIFACTS / valid_tag(data_tag) / valid_tag(dataset)
    real_receipt = source / "real_conversion.json"
    real = json.loads(real_receipt.read_text()) if real_receipt.is_file() else None
    if final_export is not None:
        if (real is not None or final_export.get("ok") is not True
                or json.loads((source.parent / "preflight.json").read_text()) != final_export):
            raise ValueError("training requires the matching successful final-export preflight")
    elif real is not None:
        from smolvla.real_data import REVISION

        if real["revision"] != REVISION:
            raise ValueError(f"unexpected real dataset revision: {real['revision']}")
    elif json.loads((source / "conversion.json").read_text()).get("contestant_pack") != PACK_REVISION:
        raise ValueError(f"stale training dataset: {source}; use a new tag")
    with TemporaryDirectory(prefix="smolvla-train-", dir="/scratch") as work:
        return train_in_scratch(Path(work), source, models, target, steps, batch, lr, max_seconds,
                                real, final_export, started, checkpoint_every, tracking_error_input, phase_balanced)


def train_in_scratch(scratch, source, models, target, steps, batch, lr, max_seconds, real,
                     final_export, started, checkpoint_every=0, tracking_error_input=False, phase_balanced=False):
    data = scratch / "data"
    shutil.copytree(source, data)
    feedback_prefix = 0
    if final_export is not None:
        from smolvla.final_data import pinned_manifest, verify_files

        manifest = pinned_manifest(data, final_export["dataset_uri"], final_export["manifest_sha256"],
                                   final_export["action_mode"])
        verify_files(data, manifest)
        feedback_prefix = final_export.get("feedback_prefix", 0)
        if feedback_prefix != manifest.get("generation", {}).get("feedback_prefix", 0):
            raise ValueError("feedback prefix differs from the pinned manifest")
    run_python("-m", "smolvla.train", "--data", str(scratch / "data"), "--base", str(models / "base"),
               "--output", str(scratch / "out"), "--steps", str(steps), "--batch", str(batch),
               "--learning-rate", str(lr), "--max-seconds", str(max_seconds),
               "--checkpoint-every", str(checkpoint_every),
               *(("--feedback-prefix", str(feedback_prefix)) if feedback_prefix else ()),
               *(("--tracking-error-input",) if tracking_error_input else ()),
               *(("--phase-balanced",) if phase_balanced else ()),
               *(("--workers", "2") if real is not None else ()),
               env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    training = scratch / "out" / "training.json"
    result = json.loads(training.read_text())
    if real is not None:
        result["data"] = real
    if final_export is not None:
        settings = {"action_mode": final_export["action_mode"]}
        if feedback_prefix:
            settings.update(prefix=feedback_prefix, feedback_prefix=feedback_prefix)
        if tracking_error_input:
            settings["tracking_error_input"] = True
        for weights in [scratch / "out" / "weights", *(scratch / "out").glob("checkpoints/*/weights")]:
            (weights / "inference.json").write_text(json.dumps(settings) + "\n")
        result["data"] = final_export
    gpu = result["gpu"]
    rate = (0.001261 if "H200" in gpu else 0.001097 if "H100" in gpu
            else 0.000694 if "80GB" in gpu else 0.000583)
    result["estimated_gpu_usd"] = round(rate * result["train_seconds"], 4)
    result["gpu_rate_usd_per_second"] = rate
    billed_seconds = time.monotonic() - started
    result["estimated_modal_compute_usd"] = round(billed_seconds * (rate + 8 * 0.0000131 + 48 * 0.00000222), 4)
    result["estimated_modal_compute_seconds"] = round(billed_seconds, 2)
    training.write_text(json.dumps(result, indent=2) + "\n")
    shutil.copytree(scratch / "out", target)
    model_volume.commit()
    return result


@app.function(cpu=4, memory=16384, timeout=7200)
def preflight_export(dataset_uri: str, digest: str, mode: str, output: str = "",
                     tracking_error_input: bool = False, phase_balanced: bool = False) -> dict:
    from smolvla.final_data import copy_export, pinned_manifest, source_uri, validate

    try:
        kind, name, location = source_uri(dataset_uri)
        with TemporaryDirectory(prefix="smolvla-preflight-", dir="/scratch") as work:
            if kind == "hf":
                from huggingface_hub import snapshot_download

                source = Path(snapshot_download(name, revision=location, repo_type="dataset",
                                                allow_patterns=["smolvla-manifest.json", "meta/**",
                                                                "data/**", "videos/**"]))
            else:
                source = Path("/final-source") / location
            manifest = pinned_manifest(source, dataset_uri, digest, mode)
            checked = Path(work) / "data"
            copy_export(source, checked, manifest)
            mocks = json.loads(Path("/reference/infra/mock_tasks/suite.json").read_text())["tasks"]
            report = validate(checked, dataset_uri, digest, mode, mocks, tracking_error_input=tracking_error_input)
            if phase_balanced and not report.get("feedback_prefix"):
                raise ValueError("phase-balanced sampling requires feedback-aligned demonstrations")
            if output:
                if (Path("/smolvla-models") / output).exists():
                    raise FileExistsError(f"checkpoint already exists: {output}")
                base = Path("/smolvla-models/base")
                for file in ("config.json", "model.safetensors", "vlm/config.json",
                             "vlm/model.safetensors", "vlm/tokenizer.json"):
                    if not (base / file).is_file():
                        raise FileNotFoundError(f"pinned base not staged: {file}")
                stage = ARTIFACTS / output
                stage.mkdir(exist_ok=False)
                shutil.copytree(checked, stage / "validated")
                (stage / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
                data_volume.commit()
            return report
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        return {"ok": False, "dataset_uri": dataset_uri, "manifest_sha256": digest,
                "action_mode": mode, "error": str(exc)}


@app.local_entrypoint()
def train_final(dataset_uri: str, manifest_sha256: str, action_mode: str = "delta",
                tag: str = "", dataset_ready: bool = False, checkpoint_every: int = 0,
                tracking_error_input: bool = False, phase_balanced: bool = False) -> None:
    """Preflight a pinned export; train only with explicit confirmation and a new tag."""
    from smolvla.final_data import source_uri

    kind, name, _ = source_uri(dataset_uri)
    if not re.fullmatch(r"[a-f0-9]{64}", manifest_sha256) or action_mode not in {"delta", "abs"}:
        raise ValueError("expected a manifest SHA-256 and action mode delta or abs")
    if checkpoint_every < 0:
        raise ValueError("checkpoint interval must be nonnegative")
    volumes = {}
    if kind == "volume":
        volumes["/final-source"] = modal.Volume.from_name(name).with_mount_options(read_only=True)
    output = ""
    if dataset_ready:
        output = f"final-{valid_tag(tag)}-{action_mode}-{manifest_sha256[:12]}"
        volumes[str(ARTIFACTS)] = data_volume
        volumes["/smolvla-models"] = model_volume.with_mount_options(read_only=True)
    report = preflight_export.with_options(volumes=volumes).remote(
        dataset_uri, manifest_sha256, action_mode, output, tracking_error_input, phase_balanced)
    print(json.dumps(report, indent=2), flush=True)
    if not report["ok"]:
        raise ValueError("final dataset preflight failed")
    if dataset_ready:
        result = train_model.remote(output, "validated", output, 3500, 8, 1e-4, 5400, report, checkpoint_every,
                                    tracking_error_input, phase_balanced)
        print(json.dumps({"checkpoint_tag": output, **result}, indent=2), flush=True)


def prepare_submission(repo: Path, *, example: bool = False, abs_targets: bool = False,
                       tray_transport: bool = False) -> Path:
    if tray_transport and (example or abs_targets):
        raise ValueError("tray transport requires a delta SmolVLA checkpoint")
    module = ("base_example:ExamplePolicy" if example else
              "smolvla.tray_transport:TrayTransportPolicy" if tray_transport else
              "smolvla.abs_adapter:AbsoluteUR12eSmolVLA" if abs_targets else "smolvla.policy:UR12eSmolVLA")
    repo.mkdir(parents=True)
    (repo / "smolvla").mkdir()
    extras = ("tray_transport.py", "tray_vision.py") if tray_transport else ("abs_adapter.py",) if abs_targets else ()
    for name in ("policy.py", "data.py", "safety.py", *extras):
        shutil.copyfile(SOURCE / "smolvla" / name, repo / "smolvla" / name)
    if example:
        shutil.copyfile(SOURCE / "base_example.py", repo / "base_example.py")
    (repo / "manifest.json").write_text(json.dumps(
        {"contract": "v0", "schema_version": 3, "entry_point": module}))
    return repo


def inference_settings(weights: Path) -> dict:
    path = weights / "inference.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def checkpoint_weights(tag: str) -> Path:
    run, sep, step = tag.partition("@")
    root = ARTIFACTS / valid_tag(run)
    if not sep:
        return root / "weights"
    if not re.fullmatch(r"[1-9]\d{0,5}", step):
        raise ValueError(f"invalid checkpoint step: {step!r}")
    return root / "checkpoints" / f"step-{int(step):06d}" / "weights"


@app.function(gpu=["L4", "A10G"], cpu=4, memory=16384, timeout=2400, block_network=True,
              volumes={str(ARTIFACTS): model_volume.with_mount_options(read_only=True)})
def selftest(tag: str, tray_transport: bool = False) -> None:
    from smolvla.eval_diagnostics import require_tray_feedback

    weights = checkpoint_weights(tag)
    settings = inference_settings(weights)
    require_tray_feedback(settings, tray_transport)
    repo = prepare_submission(Path("/scratch/smolvla-selftest"),
                              abs_targets=settings.get("action_mode") == "abs",
                              tray_transport=tray_transport)
    shutil.copytree(SOURCE / "scripts", repo / "scripts")
    shutil.copytree(SOURCE / "rc_sdk", repo / "rc_sdk")
    result = subprocess.run(
        [sys.executable, str(repo / "scripts/selftest.py"), "--weights", str(weights)],
        cwd=repo, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        stdout=subprocess.PIPE, text=True,
    )
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    if not result.stdout.rstrip().endswith("\nALL PASS"):
        raise RuntimeError("attached-pack self-test did not complete load() and act()")


@app.function(gpu=["L4", "A10G"], cpu=4, memory=16384, timeout=2700, max_containers=8,
              block_network=True, volumes={str(ARTIFACTS): model_volume.with_mount_options(read_only=True)})
def eval_task(tag: str, task: str, seeds: str, max_steps: int, prefix: int, trace: bool = False,
              motion: str = "", tray_transport: bool = False) -> dict:
    started = time.monotonic()
    with TemporaryDirectory(prefix="smolvla-eval-", dir="/scratch") as work:
        result = eval_in_scratch(Path(work), tag, task, seeds, max_steps, prefix, trace, motion, tray_transport)
    return {**result, "compute_seconds": time.monotonic() - started}


def eval_in_scratch(work: Path, tag: str, task: str, seeds: str, max_steps: int,
                    prefix: int, trace: bool, motion: str, tray_transport: bool = False) -> dict:
    import infra.eval as harness
    from infra.modal_eval import run_harness, setup
    from rc_runner.practice import act_timing

    from smolvla.eval_diagnostics import (
        episode_diagnostics, evaluation_prefix, read_diagnostics, require_protective_stop, require_tray_feedback,
    )

    setup()
    example = tag == "base-example"
    saved = ARTIFACTS / "base" if example else checkpoint_weights(tag)
    settings = inference_settings(saved)
    require_tray_feedback(settings, tray_transport)
    prefix = 1 if example else evaluation_prefix(settings, prefix)
    repo = prepare_submission(work / "repo", example=example, abs_targets=settings.get("action_mode") == "abs",
                              tray_transport=tray_transport)
    weights = work / "weights"
    weights.mkdir()
    for path in saved.iterdir():
        if not example and path.name == "inference.json":
            continue
        if example and path.name in {"config.json", "policy_preprocessor.json"}:
            config = json.loads(path.read_text())
            if path.name == "config.json":
                config["vlm_model_name"] = str(weights / "vlm")
            else:
                for step in config["steps"]:
                    if step.get("registry_name") == "tokenizer_processor":
                        step["config"]["tokenizer_name"] = str(weights / "vlm")
            (weights / path.name).write_text(json.dumps(config))
            continue
        (weights / path.name).symlink_to(path)
    if not example:
        (weights / "inference.json").write_text(json.dumps({**settings, "prefix": prefix}))
    os.environ["MUJOCO_GL"] = "egl"
    act_ms = []
    stops = {}
    frames = {}
    progress = {}
    chunks = {}
    episode_ids = []
    run_episode = harness.run_episode
    engine_client = harness.EngineClient
    policy_client = harness.PolicyClient

    class ChunkRecordingClient(policy_client):
        chunk_starts = None

        def act(self, body, *, step, **kwargs):
            if self.chunk_starts is not None:
                self.chunk_starts.append(step + 1)
            return super().act(body, step=step, **kwargs)

    class StopRecordingClient(engine_client):
        def record_frame(self, response, step):
            if self.trace is not None:
                images = response["observation"].get("images") or {}
                if "left" in images:
                    self.trace[step] = images["left"]

        trace = None

        def reset(self, *args, **kwargs):
            response = super().reset(*args, **kwargs)
            self.record_frame(response, 0)
            return response

        def step(self, *args, **kwargs):
            response = super().step(*args, **kwargs)
            if stop := (response.get("info") or {}).get("protective_stop"):
                self.last_stop = stop
            if (doneness := response.get("doneness")) is not None:
                self.peak_doneness = max(self.peak_doneness, doneness)
            step = response.get("step", 0)
            if self.trace is not None and (step in (200, 600) or response.get("done")):
                self.record_frame(response, step)
            return response

    def capture(*args, **kwargs):
        client = kwargs["engine"]
        policy = kwargs["policy"]
        client.last_stop = None
        client.peak_doneness = 0.0
        client.trace = {} if trace else None
        if motion == "raw":
            policy.chunk_starts = []
        try:
            result = run_episode(*args, **kwargs)
        finally:
            if motion == "raw":
                chunk_starts, policy.chunk_starts = policy.chunk_starts, None
        act_ms.extend(result.act_ms)
        episode_ids.append(result.episode_id)
        progress[result.seed] = (result.doneness, client.peak_doneness if result.steps else None)
        if motion == "raw":
            chunks[result.seed] = chunk_starts
        if client.last_stop is not None:
            stops[result.seed] = client.last_stop
        if client.trace is not None:
            frames[result.seed] = client.trace
            client.trace = None
        return result

    harness.run_episode = capture
    harness.EngineClient = StopRecordingClient
    if motion == "raw":
        harness.PolicyClient = ChunkRecordingClient
    motion_trace = work / "motion.jsonl"
    popen = subprocess.Popen

    def with_observer(command, *args, **kwargs):
        if isinstance(command, list) and command[:3] == [sys.executable, "-m", "rc_engine"]:
            command = [*command[:2], "smolvla.eval_diagnostics", *command[3:]]
            fd = diagnostic_stream.fileno()
            env = {**os.environ, "SMOLVLA_DIAGNOSTIC_FD": str(fd), "RC_SAFETY_STOP": "enforce"}
            if motion:
                env["SMOLVLA_MOTION_TRACE"] = str(motion_trace)
            kwargs.update(env=env, pass_fds=(fd,))
        return popen(command, *args, **kwargs)

    try:
        with TemporaryFile(mode="w+t", dir=work) as diagnostic_stream:
            with patch.object(subprocess, "Popen", with_observer):
                result = run_harness(repo, weights, task, seeds, max_steps or None, work / "logs")
            require_protective_stop(result["engine"])
            diagnostic_stream.seek(0)
            diagnostics = read_diagnostics(diagnostic_stream)
    finally:
        harness.run_episode = run_episode
        harness.EngineClient = engine_client
        harness.PolicyClient = policy_client
    for row, episode_id in zip(result["episodes"], episode_ids, strict=True):
        row["final_doneness"], row["peak_sampled_doneness"] = progress[row["seed"]]
        if row["end_reason"] == "protective_stop" and row["seed"] in stops:
            row["protective_stop"] = stops[row["seed"]]
            print(f"{task} seed={row['seed']} protective_stop={row['protective_stop']}", flush=True)
        row["diagnostics"] = episode_diagnostics(diagnostics.get(episode_id), row)
    result["act"] = {**act_timing(act_ms), "mean_ms": sum(act_ms) / len(act_ms) if act_ms else None}
    result["act_samples_ms"] = act_ms
    result["prefix"] = prefix
    if trace:
        result["frames"] = frames
    if motion == "raw":
        result["motion"] = base64.b64encode(gzip.compress(motion_trace.read_bytes())).decode("ascii")
        result["chunk_starts"] = chunks
    elif motion:
        peaks = {}
        with motion_trace.open() as stream:
            for line in stream:
                record = json.loads(line)
                seed = record["seed"]
                peaks[seed] = max(peaks.get(seed, 0.0), record["peak_speed_m_s"])
        for row in result["episodes"]:
            row["peak_flange_speed_m_s"] = peaks.get(row["seed"])
    return result


@app.local_entrypoint()
def diagnose_motion(output: str, tag: str = "a4979fc-synthetic-baseline-r1") -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    tasks = (("mock_m36_then_m24", "9000-9001"), ("bolt_to_tray", "9000"))
    for result in eval_task.starmap([(tag, task, seeds, 0, 8, False, "raw") for task, seeds in tasks],
                                  order_outputs=False):
        task = next(iter(result["tasks"]))
        (destination / f"{task}.jsonl").write_bytes(gzip.decompress(base64.b64decode(result.pop("motion"))))
        (destination / f"{task}.json").write_text(json.dumps(result, indent=2) + "\n")


def evaluate(tag: str, seeds: str, max_steps: int, tasks: str, prefix: int, output: str,
             motion: str = "", max_containers: int = 0, protocol: str = "", tray_transport: bool = False) -> dict:
    from statistics import mean

    sys.path.insert(0, str(REFERENCE))
    from infra.suite import MOCK, PUBLIC

    all_tasks = PUBLIC + MOCK
    chosen = tasks.split(",") if tasks else all_tasks
    if not set(chosen) <= set(all_tasks) or len(set(chosen)) != len(chosen):
        raise ValueError("select distinct held-out tasks")
    by_task = {}
    worker = eval_task.with_options(max_containers=max_containers) if max_containers else eval_task
    for task_result in worker.starmap(
        [(tag, task, seeds, max_steps, prefix, False, motion, tray_transport) for task in chosen], order_outputs=False
    ):
        name, stats = next(iter(task_result["tasks"].items()))
        by_task[name] = task_result
        print(f"{name}: {json.dumps(stats)}, /act {json.dumps(task_result['act'])}", flush=True)

    def suite_mean(names):
        points = [by_task.get(name, {}).get("tasks", {}).get(name, {}).get("mean_points") for name in names]
        return mean(points) if all(p is not None for p in points) else None

    public, mock = suite_mean(PUBLIC), suite_mean(MOCK)
    estimate = 0.25 * public + 0.75 * mock if protocol != "screen" and public is not None and mock is not None else None
    latencies = sorted(ms for task in by_task.values() for ms in task["act_samples_ms"])
    timings = {
        "calls": len(latencies),
        "mean_ms": mean(latencies) if latencies else None,
        "p50_ms": latencies[(len(latencies) - 1) // 2] if latencies else None,
        "p95_ms": latencies[(95 * len(latencies) - 1) // 100] if latencies else None,
    }
    summaries = {}
    for name, group in (("public", PUBLIC), ("mock", MOCK)):
        rows = [row for task in group if task in by_task for row in by_task[task]["episodes"]]
        quality = [row["quality"] for row in rows if row["quality"] is not None]
        memory = [by_task[task]["sandbox_peak_gpu_mib"] for task in group
                  if task in by_task and by_task[task]["sandbox_peak_gpu_mib"] is not None]
        if rows:
            summaries[name] = {"repetitions": len(rows), "successes": sum(row["success"] for row in rows),
                               "mean_precision": mean(quality) if quality else None,
                               "mean_steps": mean(row["steps"] for row in rows),
                               "end_reasons": dict(Counter(row["end_reason"] or row["failure_code"]
                                                           or ("success" if row["success"] else "failed")
                                                           for row in rows)),
                               "peak_sandbox_gpu_mib": max(memory, default=None)}
    executed_prefixes = {task["prefix"] for task in by_task.values()}
    if len(executed_prefixes) != 1:
        raise ValueError("scored tasks did not use a single execution prefix")
    report = {"tag": tag, "contestant_pack": PACK_REVISION, "seeds": seeds, "max_steps": max_steps or 1200,
              "prefix": executed_prefixes.pop(),
              "public_points": public, "mock_points": mock, "estimated_overall_mock_proxy": estimate,
              "act": timings, "summaries": summaries, "tasks": by_task}
    if protocol:
        report["benchmark_protocol"] = protocol
    if tray_transport:
        report["tray_transport"] = True
    if output:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "tasks"}), flush=True)
    return report


@app.local_entrypoint()
def experiment(data_tag: str = "a4979fc-exact-r2", tag: str = "a4979fc-exact-r2-smoke", steps: int = 200,
               batch: int = 8, lr: float = 1e-4, max_seconds: int = 5400, episode_limit: int = 8,
               seeds: str = "9000", max_steps: int = 120, tasks: str = "bolt_to_tray",
               output: str = "", evaluate_only: bool = False, prefix: int = 0) -> None:
    if not evaluate_only:
        dataset = convert_data.remote(data_tag, episode_limit)
        print(f"Dataset ready: {data_tag}/{dataset}; requesting training", flush=True)
        result = train_model.remote(data_tag, dataset, tag, steps, batch, lr, max_seconds)
        print(json.dumps(result), flush=True)
    selftest.remote(tag)
    evaluate(tag, seeds, max_steps, tasks, prefix, output)


@app.local_entrypoint()
def initial(output: str = "", seeds: str = "9000", max_steps: int = 120,
            tasks: str = "bolt_to_tray") -> None:
    stage_models.remote()
    evaluate("base-example", seeds, max_steps, tasks, 0, output)


@app.local_entrypoint()
def real_baseline(tag: str = "a4979fc-real-baseline-r1", data_tag: str = "a4979fc-real-v3",
                  output: str = "", steps: int = 3500, max_seconds: int = 5400,
                  evaluate_only: bool = False) -> None:
    if not evaluate_only:
        data = real_dataset.remote(data_tag)
        print(f"Real dataset ready: {json.dumps(data)}", flush=True)
        training = train_model.remote(data_tag, "lerobot", tag, steps, 8, 1e-4, max_seconds)
        print(f"Real baseline training: {json.dumps(training)}", flush=True)
        if output:
            Path(output).with_suffix(".training.json").write_text(json.dumps(training, indent=2) + "\n")
    selftest.remote(tag)
    evaluate(tag, "9000-9003", 0, "", 8, output)


@app.local_entrypoint()
def rescore(output: str, tag: str = "a4979fc-synthetic-baseline-r1", max_containers: int = 0,
            protocol: str = "comparison", tray_transport: bool = False) -> None:
    from smolvla.final_data import COMPARISON_SEEDS, SELECTION_SEEDS

    if not 0 <= max_containers <= 8:
        raise ValueError("evaluation container cap must be 0–8")
    if protocol not in {"screen", "comparison", "held-out"}:
        raise ValueError("unknown benchmark protocol")
    group = SELECTION_SEEDS if protocol == "held-out" else COMPARISON_SEEDS
    screen = protocol == "screen"
    seeds = str(group.start) if screen else f"{group.start}-{group.stop - 1}"
    selftest.remote(tag, tray_transport)
    evaluate(tag, seeds, 600 if screen else 0, "", 8, output, motion="summary",
             max_containers=max_containers, protocol=protocol, tray_transport=tray_transport)


@app.local_entrypoint()
def inspect_rollouts(output: str, tag: str = "a4979fc-real-baseline-r1") -> None:
    from base64 import b64decode

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    tasks = ("bolt_to_tray", "mock_bolt_standing_tray")
    for report in eval_task.starmap([(tag, task, "9000", 0, 8, True) for task in tasks], order_outputs=False):
        task = next(iter(report["tasks"]))
        for seed, trace in report.pop("frames").items():
            for step, jpg in trace.items():
                (destination / f"{task}-{seed}-{step:04d}.jpg").write_bytes(b64decode(jpg))
        (destination / f"{task}.json").write_text(json.dumps(report, indent=2) + "\n")
