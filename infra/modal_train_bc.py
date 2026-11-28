"""Train pilot BC checkpoints on Modal using the judged policy image."""
import os
from pathlib import Path
import subprocess
import sys
import uuid

import modal

REPO = Path(__file__).resolve().parents[1]
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
volume = modal.Volume.from_name("reality-check-bc-pilot-demos", create_if_missing=True)
image = (
    modal.Image.from_registry(POLICY_IMAGE).entrypoint([])
    .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
    .add_local_file(REPO / "tools/train_bc.py", "/submission/tools/train_bc.py")
)
app = modal.App("reality-check-bc-train", image=image)


@app.function(gpu="L4", volumes={"/demos": volume}, timeout=1800)
def train(data, steps, batch, seed, log_every):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the Modal container")
    gpu = torch.cuda.get_device_name()
    directory = Path("/scratch/pilot-weights")
    command = [
        sys.executable, "-u", "-c",
        "import numpy as np, runpy, sys, torch; "
        "seed = int(sys.argv.pop(1)); np.random.seed(seed); torch.manual_seed(seed); "
        "runpy.run_path('tools/train_bc.py', run_name='__main__')",
        str(seed), "--data", data, "--out", str(directory), "--steps", str(steps),
        "--batch", str(batch), "--log-every", str(log_every),
    ]
    result = subprocess.run(command, cwd="/submission", env={**os.environ, "PYTHONPATH": "/submission"},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(gpu, result.stdout, sep="\n", flush=True)
    result.check_returncode()
    return gpu, result.stdout, (directory / "config.json").read_bytes(), (directory / "model.safetensors").read_bytes()


@app.local_entrypoint()
def main(out: str, tray_data: str = "", fixture_data: str = "", steps: int = 900, batch: int = 12,
         seed: int = 0, log_every: int = 225):
    sources = {name: Path(path) for name, path in (("tray", tray_data), ("fixture", fixture_data)) if path}
    if not sources or any(not list(path.glob("*.npz")) for path in sources.values()):
        raise ValueError("provide at least one dataset directory containing NPZ files")
    run = uuid.uuid4().hex
    with volume.batch_upload() as upload:
        for name, source in sources.items():
            for file in sorted(source.glob("*.npz")):
                upload.put_file(file, f"/{run}/{name}/{file.name}")
    jobs = {name: train.spawn(f"/demos/{run}/{name}", steps, batch, seed, log_every) for name in sources}
    for name, job in jobs.items():
        gpu, log, config, checkpoint = job.get()
        path = Path(out) / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_bytes(config)
        (path / "model.safetensors").write_bytes(checkpoint)
        (path / "train.log").write_text(f"{gpu}\n{log}")
        print(f"{name}: downloaded {gpu} checkpoint to {path}")
