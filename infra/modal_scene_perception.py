"""Train the a4979fc keypoint and side-calibration heads from perception-only scene shards."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from infra.modal_eval import app, artifacts
from infra.scene_batches import SceneBatches

ROOT = Path("/eval-data/perception-v1")
SCENES = ROOT / "a4979fc-scenes-01aea73"


def visible_labels(data, view, parts):
    import numpy as np

    pixels = data["keypoint_px"][:, view]
    flags = data["keypoint_visible"][:, view] & data["keypoint_in_frame"][:, view]
    xy = np.zeros((len(pixels), len(parts), 3, 2), np.float32)
    visible = np.zeros(xy.shape[:-1], dtype=bool)
    area = data["visible_pixels"][:, view]
    for k, sku in enumerate(parts):
        count = np.where((data["part_id"] == sku) & (data["part_name"] != ""), area, -1)
        index = count.argmax(axis=1)
        rows = np.flatnonzero(count.max(axis=1) > 0)
        uv = pixels[rows, index[rows]] + 0.5
        good = flags[rows, index[rows]] & np.isfinite(uv).all(axis=-1)
        xy[rows, k] = np.where(good[..., None], uv, 0) / ([512, 288] if view == 0 else [256, 144])
        visible[rows, k] = good
    return xy, visible


@app.function(gpu=["L4", "A10G", "T4"], cpu=6, memory=18000, timeout=10000,
              volumes={"/eval-data": artifacts}, include_source=False)
def train_scenes(output: str, steps: int) -> dict:
    with ThreadPoolExecutor(max_workers=2) as loader:
        return _train_scenes(output, steps, loader)


def _train_scenes(output, steps, loader):
    import numpy as np
    from safetensors.torch import load_file, save_file
    import torch
    from torch.nn import functional as F

    from policy.keypoints import KeypointNet, decode, keypoint_loss

    card = json.loads((SCENES / "dataset.json").read_text())
    if card["card_version"] != 2 or card["cameras"] != ["wrist", "left", "right"]:
        raise ValueError("Unexpected collection manifest")
    versions = {v: [row for row in card["shards"] if row["shard_version"] == v] for v in (1, 2)}
    if not all(versions.values()):
        raise ValueError("Both v1 and v2 shards are required")
    destination = ROOT / output / "weights"
    if destination.exists():
        raise FileExistsError(destination)
    prior = ROOT / "a4979fc-pilot-r2/weights"
    parts = json.loads((prior / "pose.json").read_text())["parts"]
    if any(name.startswith("bolt_m36") for name in parts):
        raise ValueError("The a4979fc kit does not contain M36 bolts")
    print(f"Snapshot: v2 {card['v2_scenes']} scenes; {len(versions[1])} v1 shards and "
          f"{len(versions[2])} v2 shards; parts={parts}", flush=True)
    torch.manual_seed(14)
    rng = np.random.default_rng(14)
    torch.set_num_threads(2)
    model = KeypointNet(len(parts)).cuda()
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    model.load_state_dict(load_file(str(prior / "pose.safetensors")))
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-5)
    fields = {
        1: ("eps", "imgs", "side_tripod_offset"),
        2: ("eps", "wrist_rgb", "side_rgb", "side_tripod_offset", "keypoint_px",
            "keypoint_visible", "keypoint_in_frame", "part_id", "part_name", "visible_pixels"),
    }

    train = {version: SceneBatches(SCENES, rows, fields[version], rng, loader)
             for version, rows in versions.items()}

    def gpu(array):
        return torch.from_numpy(np.ascontiguousarray(array)).cuda()

    def side_images(data, version):
        if version == 2:
            return data["side_rgb"]
        images = data["imgs"]
        return images.reshape(*images.shape[:-1], 3, 3)[..., 1:, :].transpose(0, 3, 1, 2, 4)

    def keypoints(data, view):
        images = data["wrist_rgb"] if view == 0 else data["side_rgb"][:, view - 1]
        maps, logits, _ = model(gpu(images[:, None]))
        xy, visible = map(gpu, visible_labels(data, view, parts))
        return maps[:, 0], logits[:, 0], xy, visible

    started = last_log = perf_counter()
    last_step, data_seconds = 0, 0.
    for step in range(1, steps + 1):
        view = step % 3
        version = 1 + step % 2
        before_data = perf_counter()
        data = train[2].sample(24)
        cal = data if version == 2 else train[1].sample(24)
        data_seconds += perf_counter() - before_data
        opt.zero_grad(set_to_none=True)
        maps, logits, xy, visible = keypoints(data, view)
        loss = keypoint_loss(maps, logits, xy, visible, torch.zeros_like(visible))
        _, _, offsets = model(gpu(side_images(cal, version)))
        calibrated = gpu(cal["side_tripod_offset"])
        loss = loss + 0.3 * F.smooth_l1_loss(100 * offsets, 100 * calibrated)
        loss.backward()
        opt.step()
        scheduler.step()
        if step == 1 or step % 25 == 0 or step == steps:
            value = loss.item()
            now = perf_counter()
            elapsed = now - last_log
            rate = (step - last_step) / elapsed
            print(f"step {step}/{steps}: loss={value:.4f}, {rate:.2f} step/s, "
                  f"data_wait={data_seconds / elapsed:.1%}, elapsed={now - started:.1f}s, "
                  f"train_eta={(steps - step) / rate:.1f}s", flush=True)
            last_step, last_log, data_seconds = step, now, 0.

    print("Training complete; running held-out validation", flush=True)
    train.clear()
    validation = {version: SceneBatches(SCENES, rows, fields[version], rng, loader,
                                        evaluation=True, reuse=2, block_shards=2)
                  for version, rows in versions.items()}
    model.eval()
    localization, offset_errors = [], []
    with torch.inference_mode():
        for view in range(3):
            errors, kept, all_labels = [], 0, 0
            for _ in range(40):
                maps, logits, xy, visible = keypoints(validation[2].sample(24), view)
                predicted = decode(maps)
                scale = xy.new_tensor([512, 288] if view == 0 else [256, 144])
                error = ((predicted - xy) * scale).norm(dim=-1)
                errors += error[visible].cpu().tolist()
                kept += ((error <= 5) & (logits.sigmoid() >= 0.25) & visible).sum().item()
                all_labels += visible.sum().item()
            localization.append({"view": card["cameras"][view], "visible": all_labels,
                                 "within_5px_and_confident": kept,
                                 "median_px": float(np.median(errors)) if errors else None})
        for version in (1, 2):
            errors = []
            for _ in range(30):
                data = validation[version].sample(24)
                _, _, offsets = model(gpu(side_images(data, version)))
                errors.append((offsets - gpu(data["side_tripod_offset"])).cpu().numpy())
            error = np.concatenate(errors)
            offset_errors.append({"shard_version": version,
                                  "median_translation_mm": float(np.median(np.linalg.norm(error[..., :3], axis=-1)) * 1000),
                                  "median_rotation_deg": float(np.rad2deg(np.median(np.linalg.norm(error[..., 3:], axis=-1))))})
    result = {"method": "keypoints-v2", "parts": parts, "train_samples": {"goal": 0},
              "collection": card["schema"], "v2_scenes": card["v2_scenes"], "holdout": "episode hash mod 20 = 0",
              "wrist_resolution": [512, 288], "metrics": localization, "side_calibration": offset_errors}
    print(f"Validation complete; writing checkpoint to {destination}", flush=True)
    destination.mkdir(parents=True)
    save_file({k: value.detach().cpu() for k, value in model.state_dict().items()}, str(destination / "pose.safetensors"))
    (destination / "pose.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    print(f"Committed {destination}", flush=True)
    return result


@app.local_entrypoint()
def scene_train(output: str, steps: int = 3000):
    print(json.dumps(train_scenes.remote(output, steps), indent=2))
