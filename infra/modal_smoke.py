"""Modal smoke test: run this repo's self-test inside the judged policy image on a Modal GPU.

Checks, in one container: GPU + CUDA visible to torch, the image's lerobot, this repo's
scripts/selftest.py on example weights (must print ALL PASS), and the `huggingface` Modal secret.

    modal run infra/modal_smoke.py          # from the repo root, profile `zeroshot` active

Not part of the policy: judging never runs this file.
"""
from __future__ import annotations

import pathlib

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
# rc-policy-v13, linux/amd64 platform digest (contestant pack runtime/release.json). Judging runs amd64.
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"

image = modal.Image.from_registry(POLICY_IMAGE).add_local_dir(
    REPO, "/submission", ignore=[".git", ".venv", "**/__pycache__", "*.zip", "weights"]
)
app = modal.App("zeroshot-smoke", image=image)


@app.function(gpu="L4", secrets=[modal.Secret.from_name("huggingface")], timeout=1800)
def smoke() -> dict:
    import os
    import subprocess
    import sys

    os.makedirs("/scratch/tmp", exist_ok=True)  # the image points HOME/TMPDIR/HF_HOME under /scratch
    out: dict = {}

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    out["gpu"] = gpu.stdout.strip() or gpu.stderr.strip()

    import lerobot
    import torch

    out["python"] = sys.version.split()[0]
    out["torch"] = torch.__version__
    out["cuda_available"] = torch.cuda.is_available()
    out["lerobot"] = getattr(lerobot, "__version__", "?")

    weights = "/scratch/example-weights"
    subprocess.run([sys.executable, "scripts/make_example_weights.py", weights], cwd="/submission", check=True)
    st = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", weights],
                        cwd="/submission", capture_output=True, text=True)
    tail = (st.stdout + st.stderr).strip().splitlines()[-3:]
    out["selftest"] = "ALL PASS" if any(line.strip() == "ALL PASS" for line in tail) else "\n".join(tail)

    # The policy image runs offline; allow the network for this one check only.
    os.environ["HF_HUB_OFFLINE"] = "0"
    try:
        from huggingface_hub import whoami

        out["hf_user"] = whoami(token=os.environ.get("HF_TOKEN"))["name"]
    except Exception as exc:  # report, don't crash the smoke test
        out["hf_user"] = f"FAILED: {type(exc).__name__}: {exc}"[:200]
    return out


@app.local_entrypoint()
def main() -> None:
    result = smoke.remote()
    for key, value in result.items():
        print(f"{key:15s} {value}")
    ok = result.get("selftest") == "ALL PASS" and result.get("cuda_available") and "FAILED" not in str(result.get("hf_user"))
    print("SMOKE:", "OK" if ok else "PROBLEM (see above)")
