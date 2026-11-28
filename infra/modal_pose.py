"""Modal entry point for private pose-data generation and multi-view model experiments."""
from __future__ import annotations

import json
import os
import time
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
        .env({
            "HOME": "/scratch/home",
            "TORCH_HOME": "/scratch/torch",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "MUJOCO_GL": "egl",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
            "PYTHONPATH": "/submission:/opt/rc-eval",
        })
        .add_local_file(release_path, "/opt/rc-eval/release.json")
        .add_local_file(REPO / "infra/pose_data.py", "/submission/infra/pose_data.py")
        .add_local_file(REPO / "infra/perception_pack.py", "/submission/infra/perception_pack.py")
        .add_local_file(REPO / "infra/training_pack.py", "/submission/infra/training_pack.py")
        .add_local_file(REPO / "perception/__init__.py", "/submission/perception/__init__.py")
        .add_local_file(REPO / "perception/fixture_geometry.json", "/submission/perception/fixture_geometry.json")
        .add_local_file(REPO / "perception/geometry.py", "/submission/perception/geometry.py")
        .add_local_file(REPO / "perception/keypoint_net.py", "/submission/perception/keypoint_net.py")
        .add_local_file(REPO / "perception/part_geometry.json", "/submission/perception/part_geometry.json")
        .add_local_file(REPO / "perception/train_keypoints.py", "/submission/perception/train_keypoints.py")
        .add_local_file(REPO / "perception/pose_net.py", "/submission/perception/pose_net.py")
        .add_local_file(REPO / "perception/train_pose.py", "/submission/perception/train_pose.py")
        .add_local_dir(BUNDLE / "engine/rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "runner/rc_runner", "/opt/rc-eval/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "checks/rc_checks/rc_checks", "/opt/rc-eval/rc_checks", ignore=["**/__pycache__"])
    )

app = modal.App("zeroshot-perception-keypoints-v1b", image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts", create_if_missing=True)
DATA_ROOT = Path("/eval-data/perception-v1")


def setup() -> None:
    for path in ("/scratch/home", "/scratch/tmp", "/scratch/torch"):
        Path(path).mkdir(parents=True, exist_ok=True)


@app.function(gpu=["L4", "A10G"], cpu=4, memory=16384, timeout=7200,
              volumes={"/eval-data": artifacts})
def generate(tag: str, train_per_task: int, eval_seeds: int) -> dict:
    from infra.pose_data import generate_experiment
    import torch

    setup()
    started = time.monotonic()
    summary = generate_experiment(DATA_ROOT / tag, train_per_task=train_per_task, eval_seeds=eval_seeds)
    summary["generation_wall_s"] = time.monotonic() - started
    summary["generation_gpu"] = torch.cuda.get_device_name(0)
    artifacts.commit()
    return summary


@app.function(gpu=["L4", "A10G"], cpu=4, memory=16384, timeout=14400, max_containers=6,
              volumes={"/eval-data": artifacts})
def generate_task(tag: str, task_id: str, train_per_task: int, eval_seeds: int) -> dict:
    from infra.pose_data import generate_experiment
    import torch

    setup()
    started = time.monotonic()
    task_root = DATA_ROOT / tag / "tasks" / task_id
    summary = generate_experiment(
        task_root, train_per_task=train_per_task, eval_seeds=eval_seeds, selected_task_id=task_id,
    )
    summary["generation_wall_s"] = time.monotonic() - started
    summary["generation_gpu"] = torch.cuda.get_device_name(0)
    artifacts.commit()
    return summary


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/eval-data": artifacts})
def task_ids() -> list[str]:
    from infra.perception_pack import write_perception_pack
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    from rc_engine.tasks.tabletop import PUBLIC_IDS

    setup()
    pack_dir = Path("/scratch/perception-training-pack")
    pack_dir.mkdir(parents=True, exist_ok=True)
    write_perception_pack(pack_dir)
    return list(PUBLIC_IDS) + load_packs(pack_dir, builtin_catalog())


@app.function(cpu=2, memory=4096, timeout=1800, volumes={"/eval-data": artifacts})
def aggregate_task_shards(tag: str, summaries: list[dict]) -> dict:
    from infra.pose_data import EVAL_SEED_FIRST, HOLDOUT_FAMILY, IMAGE_HEIGHT, IMAGE_WIDTH, POSE_CLASSES, TRAIN_SEED_FIRST
    import numpy as np

    artifacts.reload()
    root = DATA_ROOT / tag
    task_roots = root / "tasks"
    train_tasks, eval_tasks = set(), set()
    train_scenes = train_records = eval_scenes = eval_records = 0
    room_counts: dict[str, int] = {}
    generation_gpus: dict[str, int] = {}
    ik_errors = []
    overlays = []
    slots = None
    keypoint_names = None
    for summary in summaries:
        task_id = (summary["eval"]["tasks"] or summary["train"]["tasks"])[0]
        task_root = task_roots / task_id
        if slots is None:
            slots = summary["slots"]
        elif slots != summary["slots"]:
            raise ValueError("task shards disagree on per-SKU slot ordering")
        if keypoint_names is None:
            keypoint_names = summary["keypoint_names"]
        elif keypoint_names != summary["keypoint_names"]:
            raise ValueError("task shards disagree on keypoint channel ordering")
        train_tasks.update(summary["train"]["tasks"])
        eval_tasks.update(summary["eval"]["tasks"])
        train_scenes += summary["train"]["scene_samples"]
        train_records += summary["train"]["records"]
        eval_scenes += summary["eval"]["scene_samples"]
        eval_records += summary["eval"]["records"]
        for room, count in summary["rooms"].items():
            room_counts[room] = room_counts.get(room, 0) + count
        generation_gpus[summary["generation_gpu"]] = generation_gpus.get(summary["generation_gpu"], 0) + 1
        ik_errors.extend(json.loads((task_root / "ik_position_errors.json").read_text()))
        overlays.extend(f"tasks/{task_id}/overlays/{name}" for name in summary["projection_overlays"])
    root.mkdir(parents=True, exist_ok=True)
    eval_seed_count = max(
        summary["eval"]["seed_range"][-1] - summary["eval"]["seed_range"][0] + 1
        for summary in summaries
    )
    train_seed_end = max(
        (summary["train"]["seed_range"][-1] for summary in summaries if summary["train"]["tasks"]),
        default=TRAIN_SEED_FIRST,
    )
    dataset = {
        "train": {
            "scene_samples": train_scenes,
            "records": train_records,
            "tasks": sorted(train_tasks),
            "seed_range": [TRAIN_SEED_FIRST, train_seed_end],
            "home_current_records": sum(summary["train"]["home_current_records"] for summary in summaries),
            "wrist_current_records": sum(summary["train"]["wrist_current_records"] for summary in summaries),
            "goal_records": train_scenes,
        },
        "eval": {
            "scene_samples": eval_scenes,
            "records": eval_records,
            "tasks": sorted(eval_tasks),
            "heldout_family": HOLDOUT_FAMILY,
            "seed_range": [EVAL_SEED_FIRST, EVAL_SEED_FIRST + eval_seed_count - 1],
            "records_by_view": {
                "current_home": eval_scenes, "current_wrist": eval_scenes, "goal": eval_scenes,
            },
        },
        "slots": slots,
        "keypoint_names": keypoint_names,
        "fixture_geometry": "perception/fixture_geometry.json",
        "pose_classes": list(POSE_CLASSES),
        "resolution": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "jpeg_quality": 90,
        "modal_render_backend": "egl",
        "no_explicit_physics_steps": True,
        "rooms": room_counts,
        "generation_gpus": generation_gpus,
        "ik_position_error_m": {
            "count": len(ik_errors),
            "median": float(np.median(ik_errors)) if ik_errors else None,
            "p90": float(np.percentile(ik_errors, 90)) if ik_errors else None,
            "max": float(max(ik_errors)) if ik_errors else None,
        },
        "projection_overlays": sorted(overlays),
        "errors": [],
    }
    (root / "dataset.json").write_text(json.dumps(dataset, indent=2))
    (root / "ik_position_errors.json").write_text(json.dumps(ik_errors))
    artifacts.commit()
    return dataset


def train_model(tag: str, steps: int, batch: int, gpu_name: str) -> dict:
    from perception.train_pose import train_and_evaluate

    setup()
    artifacts.reload()
    root = DATA_ROOT / tag
    started = time.monotonic()
    result = train_and_evaluate(root, steps=steps, batch_size=batch, output=root / "checkpoints")
    result["training"]["requested_gpu"] = gpu_name
    result["training"]["run_wall_s"] = time.monotonic() - started
    result = json.loads(json.dumps(result))
    (root / "checkpoints" / "metrics.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


def train_keypoint_model(tag: str, steps: int, batch: int, gpu_name: str) -> dict:
    from perception.train_keypoints import train_keypoint_model as run_training

    setup()
    artifacts.reload()
    root = DATA_ROOT / tag
    started = time.monotonic()
    result = run_training(root, steps=steps, batch_size=batch, output=root / "checkpoints")
    result["training"]["requested_gpu"] = gpu_name
    result["training"]["run_wall_s"] = time.monotonic() - started
    result = json.loads(json.dumps(result))
    (root / "checkpoints" / "keypoint_metrics.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    return result


@app.function(gpu=["L4", "A10G"], cpu=8, memory=32768, timeout=14400,
              volumes={"/eval-data": artifacts})
def train_small_gpu(tag: str, steps: int, batch: int) -> dict:
    return train_model(tag, steps, batch, "L4/A10G Modal fallback")


@app.function(gpu="H100", cpu=8, memory=65536, timeout=14400, volumes={"/eval-data": artifacts})
def train_h100(tag: str, steps: int, batch: int) -> dict:
    return train_model(tag, steps, batch, "H100")


@app.function(gpu="H100", cpu=8, memory=65536, timeout=21600, volumes={"/eval-data": artifacts})
def train_keypoints_h100(tag: str, steps: int, batch: int) -> dict:
    return train_keypoint_model(tag, steps, batch, "H100")


@app.function(gpu="H100", cpu=8, memory=65536, timeout=21600, volumes={"/eval-data": artifacts})
def evaluate_keypoints_h100(tag: str, batch: int) -> dict:
    from perception.train_keypoints import evaluate_keypoint_checkpoint

    started = time.monotonic()
    setup()
    artifacts.reload()
    root = DATA_ROOT / tag
    metrics_path = root / "checkpoints" / "keypoint_metrics.json"
    metrics = json.loads(metrics_path.read_text())
    evaluation_started = time.monotonic()
    evaluation = evaluate_keypoint_checkpoint(
        root, root / "checkpoints" / "keypoint_model.pt", batch_size=batch,
    )
    evaluation_wall_s = time.monotonic() - evaluation_started
    metrics["evaluation"] = evaluation
    metrics["posthoc_evaluation_wall_s"] = time.monotonic() - started
    metrics_path.write_text(json.dumps(metrics, indent=2))
    artifacts.commit()
    return {
        "posthoc_evaluation_wall_s": metrics["posthoc_evaluation_wall_s"],
        "evaluation_wall_s": evaluation_wall_s,
        "current_wrist_nut_yaw_symmetry_deg": (
            evaluation["geometry"]["wrist_hover"]["triangulated_nut_yaw_symmetry_deg"]
        ),
        "nut_yaw_symmetry_deg_by_view_group": (
            evaluation["geometry"]["triangulated_nut_yaw_symmetry_deg_by_view_group"]
        ),
    }


@app.function(gpu=["L4", "A10G"], cpu=8, memory=32768, timeout=21600,
              volumes={"/eval-data": artifacts})
def train_keypoints_a10(tag: str, steps: int, batch: int) -> dict:
    return train_keypoint_model(tag, steps, batch, "L4/A10G Modal fallback")


@app.local_entrypoint()
def main(mode: str = "small", tag: str = "small", train_per_task: int = 100, eval_seeds: int = 16,
         steps: int = 500, batch: int = 16) -> None:
    if Path(tag).name != tag or tag in {"", ".", ".."}:
        raise ValueError("tag must be a single directory name under perception-v1/")
    if mode in {"small", "generate"}:
        result = generate.remote(tag, train_per_task, eval_seeds)
    elif mode == "scale-generate":
        started = time.monotonic()
        ids = task_ids.remote()
        summaries = list(generate_task.starmap(
            (tag, task_id, train_per_task, eval_seeds) for task_id in ids
        ))
        result = aggregate_task_shards.remote(tag, summaries)
        result["generation_wall_s"] = time.monotonic() - started
        print(f"parallel data generation used {len(ids)} task workers")
    elif mode == "train-small":
        result = train_small_gpu.remote(tag, steps, batch)
    elif mode == "train-h100":
        result = train_h100.remote(tag, steps, batch)
    elif mode == "keypoints-train-h100":
        result = train_keypoints_h100.remote(tag, steps, batch)
    elif mode == "keypoints-eval-h100":
        result = evaluate_keypoints_h100.remote(tag, batch)
    elif mode == "keypoints-train-a10":
        result = train_keypoints_a10.remote(tag, steps, batch)
    else:
        raise ValueError("mode must be small, generate, scale-generate, train-small, train-h100, "
                         "keypoints-train-h100, keypoints-eval-h100 or keypoints-train-a10")
    print(json.dumps(result, indent=2))
