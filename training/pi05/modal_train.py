"""Run training/pi05/train.py with torchrun on one Modal H100 node inside the judged image."""
import os
import subprocess

import modal

POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
GPUS = int(os.environ.get("RC_TRAIN_GPUS", "8"))
image = (modal.Image.from_registry(POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
         .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4"})
         .add_local_file(os.path.join(os.path.dirname(__file__), "train.py"), "/opt/train.py"))
app = modal.App("rc-train-pi05", image=image)
volumes = {"/data": modal.Volume.from_name("rc-train-data"),
           "/demos": modal.Volume.from_name("zeroshot-lerobot-demos"),
           "/models": modal.Volume.from_name("rc-models"),
           "/ckpt": modal.Volume.from_name("rc-ckpt", create_if_missing=True)}


@app.function(gpu=f"H100:{GPUS}", cpu=8 * GPUS + 4, memory=32768 * GPUS, volumes=volumes,
              timeout=24 * 3600, retries=modal.Retries(max_retries=2, initial_delay=30))
def train(argv: list[str]):
    out = argv[argv.index("--out") + 1]
    gpus = int(subprocess.check_output(["python", "-c", "import torch; print(torch.cuda.device_count())"]))
    print(f"{gpus} visible GPUs", flush=True)
    commit = volumes["/ckpt"]
    stop = __import__("threading").Event()

    def committer():
        while not stop.wait(600):
            commit.commit()
    __import__("threading").Thread(target=committer, daemon=True).start()
    try:
        subprocess.run(["python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
                        "/opt/train.py", *argv], check=True)
    finally:
        stop.set()
        commit.commit()
    return out


@app.local_entrypoint()
def main(args: str):
    print(train.remote(args.split()))
