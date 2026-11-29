"""Inventory-head adaptation only. Uses recorded scenes, never control commands as labels."""
from pathlib import Path
import modal

from infra.perc.train import Frames, artifacts, gpu_augment, image, load_shards, losses

app = modal.App("devin-v171-inventory", image=image)


@app.function(gpu=["H100", "A100-80GB", "L40S"], cpu=10, memory=32768,
              volumes={"/artifacts": artifacts}, timeout=1200, max_containers=1)
def fit(train_path: str, val_path: str, out: str, epochs: int, hard_train: str = "", hard_val: str = ""):
    import copy
    import hashlib
    import json
    import random
    import shutil
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from policy.perc_net import batch_input, build_model

    torch.manual_seed(41)
    np.random.seed(41)
    random.seed(41)
    root = Path("/artifacts")
    pure = root / "v171/pure/weights"
    dest = root / out / "weights"
    if dest.exists():
        raise FileExistsError(dest)
    tr, tr_rows = load_shards(root / train_path)
    va, va_rows = load_shards(root / val_path)
    sampler = None
    if bool(hard_train) != bool(hard_val):
        raise ValueError("supply both additional scene splits")
    if hard_train:
        extra, labs = load_shards(root / hard_train)
        extra_va, va_labs = load_shards(root / hard_val)
        if not extra or not extra_va:
            raise ValueError("missing hard scene shards")
        # Equal expected batch share for replayed trajectories and diverse start scenes.
        weights = [0.5 / len(tr)] * len(tr) + [0.5 / len(extra)] * len(extra)
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights), replacement=True)
        tr.extend(extra)
        tr_rows.extend(labs)
        va.extend(extra_va)
        va_rows.extend(va_labs)
    tr_keys = {(r["task"], r["seed"]) for r in tr_rows}
    va_keys = {(r["task"], r["seed"]) for r in va_rows}
    assert not tr_keys & va_keys and tr_keys and va_keys
    assert all(s >= 30000 for _, s in tr_keys | va_keys)
    tr_loader = torch.utils.data.DataLoader(Frames(tr, tr_rows, True), 12, shuffle=sampler is None, sampler=sampler,
                                            num_workers=4, persistent_workers=True, pin_memory=True)
    va_loader = torch.utils.data.DataLoader(Frames(va, va_rows, False), 12, num_workers=4,
                                            persistent_workers=True, pin_memory=True)
    base = pure / "perc/perc.safetensors"
    card = json.loads((pure / "perc/perc.json").read_text())
    net = build_model(card["backbone"], pretrained=False)
    original = load_file(str(base))
    net.load_state_dict(original)
    net.cuda().eval().requires_grad_(False)
    heads = ("hm", "pose") if hard_train else ("hm", "pose", "off", "height", "axis", "yaw")
    params = [p for h in heads for p in getattr(net, h).requires_grad_(True).parameters()]
    opt = torch.optim.AdamW(params, lr=5e-5)
    ema = copy.deepcopy(net).requires_grad_(False)

    def batch(batch, augment):
        rgb, cam, t = batch
        rgb = rgb.cuda(non_blocking=True)
        x = batch_input(gpu_augment(rgb.float()) if augment else rgb, cam)
        return x, {k: v.cuda(non_blocking=True) for k, v in t.items()}

    @torch.no_grad()
    def evaluate(model):
        total = 0.0
        for item in va_loader:
            x, t = batch(item, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            total += losses(pred, t)[0].item() * len(x)
        return total / len(va)

    best, history = float("inf"), []
    baseline = evaluate(net)
    for epoch in range(epochs):
        for item in tr_loader:
            x, t = batch(item, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)
            loss = losses(pred, t)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            with torch.no_grad():
                for head in heads:
                    for a, b in zip(getattr(ema, head).parameters(), getattr(net, head).parameters()):
                        a.lerp_(b, 0.10)
        val = evaluate(ema)
        history.append(val)
        print(f"epoch {epoch + 1} held-out loss {val:.4f} (pure {baseline:.4f})", flush=True)
        if np.isfinite(val) and val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
    assert np.isfinite(best)
    shutil.copytree(pure, dest)
    # Keep the best trained candidate even when its offline metric loses; the paired
    # downstream test, not this metric, decides whether it replaces pure.
    save_file(best_state, str(dest / "perc/perc.safetensors"))
    summary = dict(train_frames=len(tr), train_scenes=len(tr_keys), val_frames=len(va),
                   val_scenes=len(va_keys), pure_loss=baseline, trained_loss=best,
                   val_history=history, train_data=train_path, val_data=val_path, hard_train=hard_train,
                   hard_val=hard_val, trainable_heads=heads,
                   epochs=epochs, steps=epochs * len(tr_loader),
                   sha256=hashlib.sha256((dest / "perc/perc.safetensors").read_bytes()).hexdigest())
    (dest / "perc/perc.json").write_text(json.dumps({**card, "adaptation": summary}, indent=2))
    artifacts.commit()
    return summary


@app.local_entrypoint()
def main(train_path: str = "v171/data/pilot", val_path: str = "v171/data/holdout",
         out: str = "v171/dataset-a", epochs: int = 5, hard_train: str = "", hard_val: str = ""):
    import json
    summary = fit.remote(train_path, val_path, out, epochs, hard_train, hard_val)
    print(json.dumps(summary), flush=True)
