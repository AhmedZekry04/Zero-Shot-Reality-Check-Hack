"""Train and evaluate the multi-view pose model inside the pinned policy image."""
from __future__ import annotations

import json
import math
import random
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .pose_net import PoseNet

RESOLUTION = (384, 216)
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
CAMERAS = ("wrist", "left", "right")
SHAPES = ("bolt", "nut", "washer")


def _decode_cache(shard_directory: Path, cache_directory: Path, *, split: str) -> list[dict[str, Any]]:
    cache_directory.mkdir(parents=True, exist_ok=True)
    records = []
    for shard in sorted(shard_directory.rglob("*.tar.gz")):
        with tarfile.open(shard, mode="r:gz") as archive:
            for member in archive:
                if not member.name.endswith("/labels.json"):
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                record = json.loads(source.read())
                if record["split"] != split:
                    continue
                record_dir = cache_directory / record["id"]
                record_dir.mkdir(parents=True, exist_ok=True)
                record["image_paths"] = {}
                for camera in CAMERAS:
                    image_member = archive.getmember(f"records/{record['id']}/{camera}.jpg")
                    image_source = archive.extractfile(image_member)
                    if image_source is None:
                        raise ValueError(f"{shard}: missing {camera} image for {record['id']}")
                    image_path = record_dir / f"{camera}.jpg"
                    image_path.write_bytes(image_source.read())
                    record["image_paths"][camera] = str(image_path)
                records.append(record)
    if not records:
        raise ValueError(f"no records found in {shard_directory}")
    return records


def _augment(image: Image.Image) -> Image.Image:
    width, height = image.size
    if random.random() < 0.55:
        dx = random.randint(0, max(1, int(width * 0.04)))
        dy = random.randint(0, max(1, int(height * 0.04)))
        crop = image.crop((dx, dy, width - dx, height - dy))
        image = crop.resize((width, height), Image.Resampling.BILINEAR)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        if random.random() < 0.75:
            image = enhancer(image).enhance(random.uniform(0.82, 1.18))
    if random.random() < 0.12:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.1)))
    return image


class PoseDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], *, augment: bool):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        views = []
        for camera in CAMERAS:
            with Image.open(record["image_paths"][camera]) as source:
                image = source.convert("RGB")
                if self.augment:
                    image = _augment(image)
                image = image.resize(RESOLUTION, Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.uint8).copy()
            views.append(torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0))
        images = torch.stack(views)
        images = (images - MEAN) / STD
        labels = record["labels"]
        return {
            "images": images,
            "joint_pos": torch.tensor(record["joint_pos"], dtype=torch.float32).div_(math.pi),
            "fixture": torch.tensor(labels["fixture"], dtype=torch.float32),
            "present": torch.tensor(labels["present"], dtype=torch.float32),
            "relative_positions": torch.tensor(labels["relative_positions"], dtype=torch.float32),
            "world_positions": torch.tensor(labels["positions"], dtype=torch.float32),
            "axes": torch.tensor(labels["axes"], dtype=torch.float32),
            "yaws": torch.tensor(labels["yaws"], dtype=torch.float32),
            "pose_classes": torch.tensor(labels["pose_classes"], dtype=torch.long),
            "shapes": torch.tensor(labels["shapes"], dtype=torch.long),
            "wrist_offset": torch.tensor(labels["wrist_offset"], dtype=torch.float32),
            "wrist_offset_valid": torch.tensor(labels["wrist_offset_valid"], dtype=torch.float32),
        }


def _loss(output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    present = batch["present"]
    shape = batch["shapes"]
    bolt_mask = present * (shape == 0).float()
    nut_mask = present * (shape == 1).float()
    slot_norm = present.sum().clamp_min(1.0)
    bolt_norm = bolt_mask.sum().clamp_min(1.0)
    nut_norm = nut_mask.sum().clamp_min(1.0)

    fixture_xy = F.mse_loss(output["fixture"][:, :2], batch["fixture"][:, :2])
    fixture_yaw = F.mse_loss(output["fixture"][:, 2:], batch["fixture"][:, 2:])
    presence = F.binary_cross_entropy_with_logits(output["presence"], present)
    relative = ((output["relative_positions"] - batch["relative_positions"]).square().sum(dim=-1) * present)
    relative = relative.sum() / (slot_norm * 3.0)
    predicted_axis = F.normalize(output["axes"], dim=-1)
    axis_similarity = (predicted_axis * batch["axes"]).sum(dim=-1).clamp(-1.0, 1.0)
    axis = ((1.0 - axis_similarity) * bolt_mask).sum() / bolt_norm
    yaw_pred = F.normalize(output["yaws"], dim=-1)
    yaw_similarity = (yaw_pred * batch["yaws"]).sum(dim=-1).clamp(-1.0, 1.0)
    yaw = ((1.0 - yaw_similarity) * nut_mask).sum() / nut_norm
    pose_values = F.cross_entropy(
        output["pose_classes"].reshape(-1, 6), batch["pose_classes"].reshape(-1), reduction="none"
    ).reshape_as(present)
    pose = (pose_values * present).sum() / slot_norm
    wrist_mask = batch["wrist_offset_valid"]
    wrist = ((output["wrist_offset"] - batch["wrist_offset"]).square().sum(dim=-1) * wrist_mask).sum()
    wrist = wrist / wrist_mask.sum().clamp_min(1.0)

    total = (100.0 * fixture_xy + 3.0 * fixture_yaw + 1.0 * presence + 100.0 * relative
             + 1.5 * axis + 1.5 * yaw + 0.75 * pose + 100.0 * wrist)
    parts = {
        "fixture_xy": fixture_xy,
        "fixture_yaw": fixture_yaw,
        "presence": presence,
        "relative_position": relative,
        "axis": axis,
        "yaw": yaw,
        "pose": pose,
        "wrist_offset": wrist,
    }
    return total, {name: float(value.detach()) for name, value in parts.items()}


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p90": None}
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90))}


def _metric_table(rows: list[dict[str, Any]], slots: list[str]) -> dict[str, Any]:
    if not rows:
        return {"records": 0}
    fixture_xy_errors, fixture_yaw_errors = [], []
    presence_truth, presence_pred = [], []
    pose_truth, pose_pred = [], []
    shape_errors = {name: {"relative_xy": [], "relative_z": [], "world_xy": [], "world_z": []}
                    for name in SHAPES}
    axis_errors, nut_yaw_errors, wrist_offsets = [], [], []
    tolerance_hits: dict[str, list[bool]] = {"nut_hex_pocket": [], "bolt_hole": []}
    task_names, families, rooms = set(), set(), set()
    for row in rows:
        target = row["target"]
        task_names.add(row["task"])
        families.add(row["family"])
        rooms.add(row["room"])
        fixture_pred = row["pred_fixture"]
        fixture_true = row["fixture"]
        fixture_xy_errors.append(float(np.linalg.norm(np.asarray(fixture_pred[:2]) - fixture_true[:2]) * 1000.0))
        pred_yaw = math.atan2(fixture_pred[2], fixture_pred[3])
        true_yaw = math.atan2(fixture_true[2], fixture_true[3])
        fixture_yaw_errors.append(abs(math.degrees(math.atan2(math.sin(pred_yaw - true_yaw),
                                                              math.cos(pred_yaw - true_yaw)))))
        presence_truth.extend(row["present"])
        presence_pred.extend(row["pred_presence"])
        for slot_index, sku in enumerate(slots):
            if not row["present"][slot_index]:
                continue
            shape_name = sku.split("_", 1)[0]
            target_relative = np.asarray(row["relative_positions"][slot_index])
            pred_relative = np.asarray(row["pred_relative_positions"][slot_index])
            target_world = np.asarray(row["world_positions"][slot_index])
            pred_world = np.asarray(row["pred_world_positions"][slot_index])
            errors = shape_errors[shape_name]
            errors["relative_xy"].append(float(np.linalg.norm(pred_relative[:2] - target_relative[:2]) * 1000.0))
            errors["relative_z"].append(float(abs(pred_relative[2] - target_relative[2]) * 1000.0))
            errors["world_xy"].append(float(np.linalg.norm(pred_world[:2] - target_world[:2]) * 1000.0))
            errors["world_z"].append(float(abs(pred_world[2] - target_world[2]) * 1000.0))
            pose_truth.append(row["pose_classes"][slot_index])
            pose_pred.append(row["pred_pose_classes"][slot_index])
            if shape_name == "bolt":
                a = np.asarray(row["pred_axes"][slot_index])
                b = np.asarray(row["axes"][slot_index])
                cosine = float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))
                axis_errors.append(math.degrees(math.acos(cosine)))
            elif shape_name == "nut":
                a = np.asarray(row["pred_yaws"][slot_index])
                b = np.asarray(row["yaws"][slot_index])
                a /= max(float(np.linalg.norm(a)), 1e-12)
                b /= max(float(np.linalg.norm(b)), 1e-12)
                nut_yaw_errors.append(math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1)))) / 6.0)
        if row["wrist_offset_valid"]:
            error = float(np.linalg.norm(np.asarray(row["pred_wrist_offset"]) - row["wrist_offset"]) * 1000.0)
            wrist_offsets.append(error)
            if target and target.get("seat") and target.get("tolerance_mm") is not None:
                seat, sku = target["seat"], target["sku"]
                key = "nut_hex_pocket" if sku.startswith("nut_") and seat.startswith("hex_") else \
                      "bolt_hole" if sku.startswith("bolt_") and seat.startswith("bore_") else None
                if key:
                    tolerance_hits[key].append(error <= float(target["tolerance_mm"]))

    n_slots = len(presence_truth)
    tp = sum(int(t and p) for t, p in zip(presence_truth, presence_pred))
    fp = sum(int(not t and p) for t, p in zip(presence_truth, presence_pred))
    fn = sum(int(t and not p) for t, p in zip(presence_truth, presence_pred))
    return {
        "records": len(rows),
        "tasks": sorted(task_names),
        "families": sorted(families),
        "rooms": sorted(rooms),
        "fixture_xy_mm": _percentiles(fixture_xy_errors),
        "fixture_yaw_deg": _percentiles(fixture_yaw_errors),
        "part_pose_fixture_relative_mm": {
            shape: {
                "xy": _percentiles(values["relative_xy"]),
                "z": _percentiles(values["relative_z"]),
                "world_xy": _percentiles(values["world_xy"]),
                "world_z": _percentiles(values["world_z"]),
                "parts": len(values["relative_xy"]),
            }
            for shape, values in shape_errors.items()
        },
        "bolt_axis_angle_deg": _percentiles(axis_errors),
        "nut_yaw_symmetry_deg": _percentiles(nut_yaw_errors),
        "presence": {
            "accuracy": sum(t == p for t, p in zip(presence_truth, presence_pred)) / max(n_slots, 1),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        },
        "pose_class_accuracy": sum(t == p for t, p in zip(pose_truth, pose_pred)) / max(len(pose_truth), 1),
        "wrist_target_offset_error_mm": _percentiles(wrist_offsets),
        "wrist_target_tolerance_hit_rate": {
            name: (sum(values) / len(values) if values else None)
            for name, values in tolerance_hits.items()
        },
        "wrist_target_tolerance_counts": {name: len(values) for name, values in tolerance_hits.items()},
    }


def evaluate_model(model: PoseNet, records: list[dict[str, Any]], slots: list[str],
                   batch_size: int, device: torch.device) -> dict[str, Any]:
    loader = DataLoader(PoseDataset(records, augment=False), batch_size=batch_size, shuffle=False, num_workers=2)
    outputs_by_group: dict[str, list[dict[str, Any]]] = {}
    model.eval()
    cursor = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            joints = batch["joint_pos"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(images, joints)
            arrays = {name: value.float().cpu().numpy() for name, value in output.items()}
            size = len(batch["images"])
            for offset in range(size):
                record = records[cursor + offset]
                labels = record["labels"]
                fixture_pred = arrays["fixture"][offset].tolist()
                fixture_pred[2:] = (np.asarray(fixture_pred[2:]) /
                                    max(float(np.linalg.norm(fixture_pred[2:])), 1e-12)).tolist()
                predicted_relative = arrays["relative_positions"][offset]
                fixture_x, fixture_y = fixture_pred[:2]
                fixture_yaw = math.atan2(fixture_pred[2], fixture_pred[3])
                c, s = math.cos(fixture_yaw), math.sin(fixture_yaw)
                predicted_world = predicted_relative.copy()
                predicted_world[:, 0] = fixture_x + c * predicted_relative[:, 0] - s * predicted_relative[:, 1]
                predicted_world[:, 1] = fixture_y + s * predicted_relative[:, 0] + c * predicted_relative[:, 1]
                predicted_presence = arrays["presence"][offset] >= 0.0
                predicted_axes = arrays["axes"][offset]
                predicted_axes /= np.maximum(np.linalg.norm(predicted_axes, axis=1, keepdims=True), 1e-12)
                predicted_yaws = arrays["yaws"][offset]
                predicted_yaws /= np.maximum(np.linalg.norm(predicted_yaws, axis=1, keepdims=True), 1e-12)
                row = {
                    "task": record["task"],
                    "family": record["family"],
                    "room": record["room"],
                    "target": record["target"],
                    "pred_fixture": fixture_pred,
                    "fixture": labels["fixture"],
                    "present": labels["present"],
                    "pred_presence": predicted_presence.tolist(),
                    "relative_positions": labels["relative_positions"],
                    "pred_relative_positions": predicted_relative.tolist(),
                    "world_positions": labels["positions"],
                    "pred_world_positions": predicted_world.tolist(),
                    "axes": labels["axes"],
                    "pred_axes": predicted_axes.tolist(),
                    "yaws": labels["yaws"],
                    "pred_yaws": predicted_yaws.tolist(),
                    "pose_classes": labels["pose_classes"],
                    "pred_pose_classes": arrays["pose_classes"][offset].argmax(axis=-1).tolist(),
                    "wrist_offset": labels["wrist_offset"],
                    "pred_wrist_offset": arrays["wrist_offset"][offset].tolist(),
                    "wrist_offset_valid": bool(labels["wrist_offset_valid"]),
                }
                outputs_by_group.setdefault(record["view_group"], []).append(row)
            cursor += size

    by_view = {group: _metric_table(rows, slots) for group, rows in outputs_by_group.items()}
    heldout = {
        group: _metric_table([row for row in rows if row["family"] == "multi_nut"], slots)
        for group, rows in outputs_by_group.items()
    }
    return {"by_view": by_view, "heldout_family_multi_nut": heldout}


def train_and_evaluate(root: Path, *, steps: int, batch_size: int, output: Path,
                       resolution: tuple[int, int] = RESOLUTION) -> dict[str, Any]:
    if resolution != RESOLUTION:
        raise ValueError("the selected model pipeline currently uses the fixed 384x216 resolution")
    dataset_manifest = json.loads((root / "dataset.json").read_text())
    slots = dataset_manifest["slots"]
    cache = Path("/scratch/perception-cache")
    train_records = _decode_cache(root, cache / "train", split="train")
    eval_records = _decode_cache(root, cache / "eval", split="eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("pose training requires the assigned Modal GPU")
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    random.seed(2027)
    model = PoseNet(len(slots), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loader = DataLoader(
        PoseDataset(train_records, augment=True), batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    iterator = iter(loader)
    losses = []
    started = time.monotonic()
    model.train()
    for step in range(1, steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["images"].to(device, non_blocking=True)
        joints = batch["joint_pos"].to(device, non_blocking=True)
        targets = {key: value.to(device, non_blocking=True) for key, value in batch.items()
                   if key not in {"images", "joint_pos"}}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output_values = model(images, joints)
            loss, loss_parts = _loss(output_values, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 50 == 0 or step == steps:
            print(json.dumps({"step": step, "loss": losses[-1], "components": loss_parts}), flush=True)
    train_s = time.monotonic() - started
    model_path = output / "pose_model.pt"
    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "slots": slots,
        "pose_classes": dataset_manifest["pose_classes"],
        "resolution": list(RESOLUTION),
        "joint_normalization": math.pi,
        "backbone": "torchvision.resnet18:IMAGENET1K_V1",
    }, model_path)
    metrics = evaluate_model(model, eval_records, slots, batch_size, device)
    result = {
        "dataset": dataset_manifest,
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "resolution": list(RESOLUTION),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "optimizer": "AdamW",
            "learning_rate": 3e-4,
            "augmentation": ["brightness/contrast/color jitter", "small random crop", "Gaussian blur"],
            "loss_weights": {
                "fixture_xy": 100,
                "fixture_yaw": 3,
                "presence": 1,
                "fixture_relative_part_position": 100,
                "bolt_axis": 1.5,
                "nut_yaw": 1.5,
                "pose_class": 0.75,
                "wrist_offset": 100,
            },
            "mean_train_loss": float(np.mean(losses)),
            "final_train_loss": losses[-1],
            "train_wall_s": train_s,
        },
        "evaluation": metrics,
        "checkpoint": str(model_path),
        "total_wall_s": time.monotonic() - started,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
