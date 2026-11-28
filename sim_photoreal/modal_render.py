"""Batch expert capture and Filament rendering on a private Modal volume."""

import os
from pathlib import Path

import modal


REPO = Path(__file__).resolve().parents[1]
CONTESTANTS = Path(os.environ.get("RC_CONTESTANTS", REPO.parent / "reality-check-contestants"))
DATA = Path("/photoreal")

app = modal.App("zeroshot-photoreal-mujoco")
volume = modal.Volume.from_name("zeroshot-photoreal-mujoco", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1", "libosmesa6", "libegl-mesa0", "libgl1-mesa-dri", "libvulkan1", "xvfb", "xauth")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "huggingface-hub==2.4.0")
    .env({"PYTHONPATH": "/repo:/engine", "MUJOCO_GL": "egl"})
    .add_local_dir(CONTESTANTS / "engine" / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "sim_photoreal", "/repo/sim_photoreal", ignore=["**/__pycache__"])
    .add_local_file(REPO / "tools" / "expert.py", "/repo/tools/expert.py")
)


def generate(task, seeds, device, run, randomize, max_steps, keep_all):
    import subprocess
    import sys
    from time import perf_counter

    if Path(run).name != run or run in {"", ".", ".."}:
        raise ValueError("run must be a single directory name")
    start = perf_counter()
    work = DATA / run
    rollout_dir, bc_dir = work / "states", work / "bc"
    if work.exists():
        raise ValueError(f"choose an unused run name: {run}")
    assets = DATA / "simready"
    command = [sys.executable, "-m", "sim_photoreal.replay"]
    subprocess.run(command + ["assets", "--assets", str(assets)], check=True)
    args = command + ["record", "--task", task, "--seeds", seeds, "--out", str(rollout_dir)]
    if max_steps:
        args += ["--max-steps", str(max_steps)]
    if keep_all:
        args += ["--keep-all"]
    subprocess.run(args, check=True)
    files = sorted(rollout_dir.glob("*.npz"))
    if not files:
        raise ValueError("no retained rollouts")
    args = command + ["render", "--device", device, "--goal-views", "--assets", str(assets),
                      "--out", str(bc_dir), *(str(path) for path in files)]
    if randomize >= 0:
        args += ["--randomize", str(randomize)]
    if device == "cpu":
        args = ["xvfb-run", "-a", *args]
    env = {"VK_LOADER_DRIVERS_SELECT": "nvidia*"} if device == "gpu" else {}
    subprocess.run(args, env={**os.environ, **env}, check=True)
    volume.commit()
    return f"{len(files)} rollouts and BC shards stored under {work} in {perf_counter() - start:.2f}s"


@app.function(image=image, volumes={str(DATA): volume}, cpu=4, memory=8192, timeout=1800,
              secrets=[modal.Secret.from_name("huggingface")])
def cpu_render(task, seeds, run, randomize, max_steps, keep_all):
    return generate(task, seeds, "cpu", run, randomize, max_steps, keep_all)


@app.function(image=image, volumes={str(DATA): volume}, cpu=4, memory=8192, gpu="L4", timeout=1800,
              secrets=[modal.Secret.from_name("huggingface")])
def gpu_render(task, seeds, run, randomize, max_steps, keep_all):
    return generate(task, seeds, "gpu", run, randomize, max_steps, keep_all)


@app.local_entrypoint()
def main(task: str, seeds: str, run: str, device: str = "gpu", randomize: int = -1,
         max_steps: int = 0, keep_all: bool = False):
    workers = {"cpu": cpu_render, "gpu": gpu_render}
    if device not in workers:
        raise ValueError("device must be cpu or gpu")
    print(workers[device].remote(task, seeds, run, randomize, max_steps, keep_all))
