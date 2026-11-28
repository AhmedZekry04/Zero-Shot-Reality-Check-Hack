"""Train perception from recorder-v2 receipts in the v13 runtime."""
from pathlib import Path
import json

from infra.modal_eval import app, artifacts

ROOT = Path("/eval-data")
RECORDER = "recorder-v2/a4979fc-recorder-v2-pilot-r2"
OUTPUT = "perception-v1/a4979fc-pilot-r2"
FIRST_HELDOUT = 60651


@app.function(gpu=["L4", "A10G"], cpu=6, memory=20000, timeout=5400,
              volumes={"/eval-data": artifacts}, include_source=False)
def train(steps: int = 4500) -> dict:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F

    from infra.recording_schema import archive_paths
    from policy.keypoints import KeypointNet, keypoint_loss
    from tools.train_keypoints import evaluate, recorder_labels

    paths = archive_paths(ROOT / RECORDER)
    train_paths = [p for p in paths if 60000 <= int(p.stem) < FIRST_HELDOUT]
    eval_paths = [p for p in paths if FIRST_HELDOUT <= int(p.stem) < 60684]
    if len(paths) != len(train_paths) + len(eval_paths) or not train_paths or not eval_paths:
        raise ValueError("Unexpected recorder split")
    out = ROOT / OUTPUT / "weights"
    if out.exists():
        raise FileExistsError(out)
    parts = set()
    samples = []
    for p in train_paths:
        with np.load(p) as shard:
            n = len(shard["step"])
            rows = np.unique(np.r_[0, np.linspace(0, n - 1, min(n, 52), dtype=int)])
            sample = {k: shard[k][rows] for k in
                      ("imgs", "part_pose", "part_clutter", "part_id", "phase", "props", "camera")}
            parts.update(sample["part_id"][~sample["part_clutter"]])
            samples.append(sample)
    parts = sorted(parts)

    def collate(samples):
        rows = [recorder_labels(shard, parts) for shard in samples]
        return {k: torch.from_numpy(np.concatenate([d[k] for d in rows])) for k in rows[0]}

    train_data = collate(samples)
    del samples
    torch.manual_seed(0)
    device = "cuda"
    model = KeypointNet(len(parts)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    print(f"Training: {len(train_paths)} episodes, {len(train_data['images'])} frames, {parts}", flush=True)
    for step in range(1, steps + 1):
        index = torch.randint(len(train_data["images"]), (32,))
        images, xy, visible, ignore, delta_true = (train_data[k][index].to(device)
                                                   for k in ("images", "xy", "visible", "ignore", "corrections"))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            maps, confidence, delta = model(images)
            loss = keypoint_loss(maps, confidence, xy, visible, ignore)
            loss += F.smooth_l1_loss(delta[:, [0, 2]], delta_true)
        loss.backward()
        opt.step()
        sched.step()
        if step == 1 or step % 500 == 0 or step == steps:
            print(f"Step {step}/{steps}: loss {loss.item():.4f}", flush=True)
    del train_data
    samples = []
    for p in eval_paths:
        with np.load(p) as shard:
            samples.append({k: shard[k][::5] for k in
                            ("imgs", "part_pose", "part_clutter", "part_id", "phase", "props", "camera")})
    heldout = collate(samples)
    result = {"method": "keypoints-v2", "parts": parts, "train_episodes": len(train_paths),
              "heldout_seeds": [int(p.stem) for p in eval_paths], "heldout_frames": len(heldout["images"]),
              "metrics": evaluate(model, heldout, parts, device)}
    out.mkdir(parents=True)
    save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(out / "pose.safetensors"))
    (out / "pose.json").write_text(json.dumps(result, indent=2))
    artifacts.commit()
    print(f"Committed weights: {OUTPUT}/weights", flush=True)
    return result


@app.local_entrypoint()
def perception_train(steps: int = 4500):
    print(json.dumps(train.remote(steps), indent=2))
