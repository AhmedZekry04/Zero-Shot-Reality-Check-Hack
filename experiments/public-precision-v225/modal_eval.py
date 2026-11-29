"""Staged public-task precision evaluation on paired Modal A10G GPUs."""
import json
import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
ASSETS = Path(os.environ.get("RC_PRECISION_ASSETS", "."))
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
image = (modal.Image.from_registry(IMAGE).dockerfile_commands("ENTRYPOINT []")
         .env({"MUJOCO_GL": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONUTF8": "1",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
               "PYTHONPATH": "/evaluation:/submission:/submission/rc_sdk:/opt/rc-eval"})
         .add_local_dir(BUILD / "baseline", "/submission", ignore=["**/__pycache__"])
         .add_local_dir(BUILD / "candidate", "/alt", ignore=["**/__pycache__"])
         .add_local_dir(ASSETS / "reality-check-practice/engine/rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
         .add_local_dir(ASSETS / "weights", "/artifacts/perc/final2/weights")
         .add_local_file(ROOT / "pinned_runtime.py", "/evaluation/pinned_runtime.py")
         .add_local_file(ROOT / "experiments.py", "/evaluation/experiments.py"))
app = modal.App("pc1-v225-public-precision")


@app.function(image=image, gpu="A10G", cpu=2, memory=8192, max_containers=8, timeout=3600, scaledown_window=30)
def evaluate_case(task: str, seed: int, arms: dict) -> list[dict]:
    import importlib.metadata
    import os
    import subprocess
    import torch
    assert torch.cuda.is_available()
    os.environ["RC_SAFETY_STOP"] = "measure"
    from pinned_runtime import _run_rep
    names = list(arms)
    shift = seed % len(names)
    names = names[shift:] + names[:shift]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True).strip()
    rows = []
    for arm in names:
        settings = {"RC_SAFETY_STOP": "measure", "ZS_DIAG": "1", "RC_FULL_LOG": "1", "EVAL_NUT_FINE": "0", **arms[arm]}
        print(f"START {task} {seed} {arm}", flush=True)
        row = _run_rep(task, seed, "policy.assembly:Policy", "perc/final2/weights", 1200,
                       ",".join(f"{key}={value}" for key, value in settings.items()))
        row.update(arm=arm, settings=settings, gpu=torch.cuda.get_device_name(), gpu_driver=gpu,
                   pair_execution_order=names, packages={name: importlib.metadata.version(name) for name in ("torch", "mujoco", "numpy", "scipy", "timm")})
        rows.append(row)
        print(f"END {task} {seed} {arm} {row['score']:.3f} {row['end_reason']}", flush=True)
    return rows


@app.local_entrypoint()
def main(phase: str = "screen", limit: int = 0):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if (BUILD / "phase").read_text(encoding="utf-8").strip() != phase:
        raise ValueError(f"Run prepare.py {phase} before starting this evaluation")
    config = manifest["phases"][phase]
    directory = ROOT / "episodes" / phase
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for task in config["tasks"]:
        for seed in (config["seeds"][:limit] if limit else config["seeds"]):
            paths = [directory / f"{task}--{seed}--{arm}.json" for arm in config["arms"]]
            complete = all(path.exists() and json.loads(path.read_text(encoding="utf-8"))["end_reason"] not in ("policy_error", "infra_error") for path in paths)
            if not complete:
                jobs.append((task, seed, config["arms"]))
    print(f"PHASE {phase}: {len(jobs)} paired cases", flush=True)
    errors = []
    for result in evaluate_case.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(result, BaseException):
            errors.append(repr(result))
            print("INFRA", repr(result), flush=True)
            continue
        for row in result:
            key = f"{row['task']}--{row['seed']}--{row['arm']}"
            (directory / f"{key}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(key, row["score"], row["end_reason"], flush=True)
            if row["end_reason"] in ("policy_error", "infra_error"):
                errors.append((key, row.get("error")))
    if errors:
        raise RuntimeError(errors)
