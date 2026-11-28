"""Modal launcher for multi-GPU H100 LoRA fine-tuning of FLUX 3 Action."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_BUNDLE", REPO.parent / "reality-check-contestants"))
RELEASE_PATH = BUNDLE / "runtime/release.json" if modal.is_local() else Path("/opt/rc-eval/release.json")
POLICY_IMAGE = (
    f"{json.loads(RELEASE_PATH.read_text())['image']['repository']}@"
    f"{json.loads(RELEASE_PATH.read_text())['image']['platform_digests']['linux/amd64']}"
)

image = None
if modal.is_local():
    image = (
        modal.Image.from_registry(POLICY_IMAGE)
        .dockerfile_commands("ENTRYPOINT []")
        .env(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "F3_NATTEN_BACKEND": "flex-fna",
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": "/submission",
            }
        )
        .add_local_file(RELEASE_PATH, "/opt/rc-eval/release.json")
        .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
    )

app = modal.App("zeroshot-flux3-train", image=image)
cache_vol = modal.Volume.from_name("zeroshot-flux3-cache", create_if_missing=True)


def _run_torchrun(
    ngpus: int,
    dataset: str,
    variant: str,
    run_name: str,
    steps: int,
    batch_size: int,
    grad_accum: int,
    chunk_size: int,
    save_freq: int,
    overwrite: bool = False,
) -> dict:
    cache_vol.reload()
    run_name = run_name or f"flux3_{variant}_{int(time.time())}"
    out_dir = f"/flux3-cache/runs/{run_name}"
    if not overwrite and (Path(out_dir) / "final").exists():
        raise FileExistsError(
            f"Checkpoint already exists at {out_dir}/final; pass a distinct --run-name or --overwrite"
        )
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={ngpus}",
        "/submission/infra/flux3_train_worker.py",
        "--dataset",
        dataset,
        "--variant",
        variant,
        "--output-dir",
        out_dir,
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--chunk-size",
        str(chunk_size),
        "--save-freq",
        str(save_freq),
        "--num-workers",
        "4",
    ]
    print(f"[launcher] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    cache_vol.commit()
    summary_path = Path(out_dir) / "summary.json"
    return json.loads(summary_path.read_text())


@app.function(
    gpu=["H100:4", "H200:4"],
    cpu=32,
    memory=262144,
    timeout=18000,
    volumes={"/flux3-cache": cache_vol},
)
def train_4xh100(
    dataset: str = "demos_360x640_v1",
    variant: str = "gd",
    run_name: str = "",
    steps: int = 1200,
    batch_size: int = 2,
    grad_accum: int = 2,
    chunk_size: int = 17,
    save_freq: int = 400,
    overwrite: bool = False,
) -> dict:
    return _run_torchrun(4, dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)


@app.function(
    gpu=["H100:2", "H200:2", "RTX-PRO-6000:2"],
    cpu=16,
    memory=131072,
    timeout=18000,
    volumes={"/flux3-cache": cache_vol},
)
def train_2xh100(
    dataset: str = "demos_360x640_v1",
    variant: str = "gd",
    run_name: str = "",
    steps: int = 1200,
    batch_size: int = 2,
    grad_accum: int = 4,
    chunk_size: int = 17,
    save_freq: int = 400,
    overwrite: bool = False,
) -> dict:
    return _run_torchrun(2, dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)


@app.function(
    gpu=["H100", "H200", "RTX-PRO-6000"],
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/flux3-cache": cache_vol},
)
def train_1xh100(
    dataset: str = "demos_360x640_v1",
    variant: str = "gd",
    run_name: str = "",
    steps: int = 5,
    batch_size: int = 2,
    grad_accum: int = 1,
    chunk_size: int = 17,
    save_freq: int = 5,
    overwrite: bool = False,
) -> dict:
    return _run_torchrun(1, dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)


@app.local_entrypoint()
def main(
    ngpus: int = 4,
    dataset: str = "demos_360x640_v1",
    variant: str = "gd",
    run_name: str = "",
    steps: int = 1200,
    batch_size: int = 2,
    grad_accum: int = 2,
    chunk_size: int = 17,
    save_freq: int = 400,
    overwrite: bool = False,
):
    run_name = run_name or f"flux3_{variant}_{int(time.time())}"
    if ngpus == 1:
        res = train_1xh100.remote(dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)
    elif ngpus == 2:
        res = train_2xh100.remote(dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)
    else:
        res = train_4xh100.remote(dataset, variant, run_name, steps, batch_size, grad_accum, chunk_size, save_freq, overwrite)
    Path(f"/tmp/{run_name}_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
