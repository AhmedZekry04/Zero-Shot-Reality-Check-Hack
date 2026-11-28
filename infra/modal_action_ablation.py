"""Run the paired BC label pilot on the pinned practice engine and private artifacts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import modal

from tools.audit.action_representation import ENGINE_REV, EXPERT_REV

REPO = Path(__file__).resolve().parents[1]
TASK = "bolt_to_tray"
HELDOUT = (51000, 51001, 51002, 51003, 51004, 51005, 51006, 51007, 51009, 51011,
           51012, 51013, 51014, 51015, 51016, 51017, 51018, 51019, 51021, 51023)
RUN = Path("/ablation")
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
image = None
if modal.is_local():
    pack = Path(os.environ.get("RC_BUNDLE", REPO.parent / "rc-pack-a4979fc/reality-check-practice"))
    if (pack / "PUBLISHED_FROM").read_text().strip() != ENGINE_REV:
        raise ValueError("RC_BUNDLE must point to the a4979fc pack")
    image = (
        modal.Image.from_registry(IMAGE)
        .dockerfile_commands("ENTRYPOINT []")
        .pip_install("numpy==2.4.6")
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl", "RC_SAFETY_STOP": "measure",
              "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
              "PYTHONPATH": "/submission:/opt/rc-pack/engine:/opt/rc-pack/runner:/opt/rc-pack/checks"})
        .add_local_file(pack / "PUBLISHED_FROM", "/opt/rc-pack/PUBLISHED_FROM")
        .add_local_file(REPO / "manifest.json", "/submission/manifest.json")
        .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "tools", "/submission/tools", ignore=["**/__pycache__"])
        .add_local_dir(pack / "engine/rc_engine", "/opt/rc-pack/engine/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(pack / "runner/rc_runner", "/opt/rc-pack/runner/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(pack / "checks/rc_checks/rc_checks", "/opt/rc-pack/checks/rc_checks",
                       ignore=["**/__pycache__"])
    )
app = modal.App("zeroshot-action-representation", image=image)
volume = modal.Volume.from_name("zeroshot-action-representation", create_if_missing=True)


def setup():
    for path in ("/scratch/home", "/scratch/tmp"):
        Path(path).mkdir(parents=True, exist_ok=True)


def run_dir(tag):
    if not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError("use a simple run tag")
    return RUN / tag


@app.function(cpu=2, memory=6144, timeout=1500, max_containers=16, volumes={str(RUN): volume})
def collect_shard(tag: str, seeds: list[int], source: bytes, reference: bool = False):
    from types import SimpleNamespace

    import numpy as np

    from tools.audit.action_representation import collect

    os.environ.update(MUJOCO_GL="osmesa", LP_NUM_THREADS="1")

    setup()
    out = run_dir(tag) / ("references" if reference else "paired")
    collect(SimpleNamespace(seeds=seeds, noise=0.0 if reference else 0.03,
                            render=not reference, out=out), source, reference=reference)
    rows = []
    for seed in seeds:
        path = out / f"{seed}.npz"
        if not path.exists():
            rows.append({"seed": seed, "outcome": "excluded"})
            continue
        with np.load(path) as data:
            rows.append({"seed": seed, "outcome": str(data["outcome"][0]), "rows": len(data["step"]),
                         "score": float(data["score"][-1]), "instruction": str(data["instr"][0])})
    volume.commit()
    return rows


@app.function(gpu="A10G", cpu=4, memory=12288, timeout=1800, max_containers=4, volumes={str(RUN): volume})
def train_one(tag: str, seeds: list[int], label: str, train_seed: int, steps: int, batch: int):
    import tempfile

    import torch

    from tools.audit.action_representation import paired_training_data

    if not torch.cuda.is_available():
        device = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        raise RuntimeError(f"CUDA unavailable for paired training: {torch.version.cuda}; "
                           f"{device.stdout.strip()} {device.stderr.strip()}")
    if not 50 <= len(seeds) <= 100 or list(sorted(set(seeds))) != seeds:
        raise ValueError("expected 50–100 matching, distinct demo seeds")
    setup()
    root = run_dir(tag)
    target = root / "models" / f"{label}-{train_seed}"
    target.mkdir(parents=True, exist_ok=False)
    print(f"training {label}-{train_seed} on {torch.cuda.get_device_name()}", flush=True)
    log_path = target / "train.log"
    try:
        with tempfile.TemporaryDirectory() as tmp, log_path.open("w") as log:
            data = Path(tmp) / "demos"
            stats = paired_training_data(root / "paired", data, seeds, label)
            subprocess.run([sys.executable, "-m", "tools.train_bc", "--data", str(data), "--out",
                            str(target / "weights"), "--seed", str(train_seed), "--steps", str(steps),
                            "--batch", str(batch), "--device-data", "--arch", "bc"], cwd="/submission", check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError:
        print(log_path.read_text(), flush=True)
        raise
    with (target / "weights/model.safetensors").open("rb") as weights:
        checkpoint_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
    result = {**json.loads((target / "weights/config.json").read_text()),
              "label": label, "seeds": seeds, "label_stats": stats,
              "checkpoint_sha256": checkpoint_sha256, "log": log_path.read_text().splitlines()}
    (target / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def train(tag: str, collection: str, output: str, demos: int = 56, steps: int = 2000, batch: int = 64):
    seeds = sorted(row["seed"] for row in json.loads(Path(collection).read_text())["data"]
                   if row["outcome"] == "success")[:demos]
    if len(seeds) != demos or not 50 <= demos <= 100:
        raise ValueError(f"need {demos} accepted demos, found {len(seeds)}")
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    configs = [(tag, seeds, label, seed, steps, batch)
               for seed in (0, 1) for label in ("measured", "commanded")]
    rows = list(train_one.starmap(configs))
    if len({r["gpu"] for r in rows}) != 1:
        raise ValueError("use the same GPU type across all checkpoints")
    if len({r["label_stats"]["shared_columns_sha256"] for r in rows}) != 1:
        raise ValueError("observation and gripper labels must match across all checkpoints")
    for seed in (0, 1):
        pair = [r for r in rows if r["seed"] == seed]
        if len({r["initial_sha256"] for r in pair}) != 1:
            raise ValueError(f"initializations do not match for pair {seed}")
    out.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(f"{row['label']}-{row['seed']} {row['gpu']}: {row['log'][-2]}")


def pinned_source():
    return subprocess.check_output(["git", "show", f"{EXPERT_REV}:policy/skills.py"], cwd=REPO)


@app.local_entrypoint()
def record(tag: str, output: str, first: int = 50004, attempts: int = 72, shard_size: int = 6):
    if not (50000 <= first < first + attempts <= 51000 and 1 <= shard_size <= 12):
        raise ValueError("use the allocated data and evaluation ranges")
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    source = pinned_source()
    configs = [(tag, pool[i:i + shard_size], source, ref)
               for pool, ref in ((list(range(first, first + attempts)), False), (list(HELDOUT), True))
               for i in range(0, len(pool), shard_size)]
    result = {"data": [], "heldout": []}
    for rows, (_, _, _, ref) in zip(collect_shard.starmap(configs), configs, strict=True):
        result["heldout" if ref else "data"].extend(rows)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: {label: sum(row["outcome"] == label for row in rows)
                         for label in sorted({row["outcome"] for row in rows})} for k, rows in result.items()}))


@app.function(gpu="A10G", cpu=2, memory=6144, timeout=1800, max_containers=16, volumes={str(RUN): volume})
def evaluate_shard(tag: str, label: str, train_seed: int, seeds: list[int]):
    import torch

    from infra.eval import stop
    from tools.audit.action_representation import read_trace
    from tools.audit.phase_eval import evaluate_phases

    if label not in {"measured", "commanded"} or not seeds or any(not 51000 <= seed < 51100 for seed in seeds):
        raise ValueError("evaluation must use the reserved held-out seeds")
    setup()
    root = run_dir(tag)
    target = root / "models" / f"{label}-{train_seed}"
    logs = target / "evaluations" / f"{seeds[0]}-{seeds[-1]}"
    logs.mkdir(parents=True, exist_ok=False)
    refs = {(TASK, seed): read_trace(root / "references" / f"{seed}.npz") for seed in seeds}
    with (logs / "engine.log").open("w") as log:
        engine = subprocess.Popen(
            [sys.executable, "-m", "tools.audit.phase_eval", "--serve", "8091", "--tasks", TASK],
            cwd="/submission", stdout=log, stderr=subprocess.STDOUT)
        try:
            report = evaluate_phases("http://127.0.0.1:8091", target / "weights", [TASK], seeds,
                                     logs, None, references=refs, timing_samples=True)
        except Exception:
            for path in logs.glob("*.log"):
                print(f"--- {path.name} ---\n" + "\n".join(path.read_text().splitlines()[-15:]))
            raise
        finally:
            stop(engine)
    report.update(label=label, train_seed=train_seed, gpu=torch.cuda.get_device_name())
    (logs / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def evaluate(tag: str, collection: str, output: str, shard_size: int = 5):
    seeds = sorted(row["seed"] for row in json.loads(Path(collection).read_text())["heldout"])
    if tuple(seeds) != HELDOUT or not 1 <= shard_size <= 10:
        raise ValueError("need at least 20 independent held-out seeds")
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    configs = [(tag, label, train_seed, seeds[i:i + shard_size])
               for train_seed in (0, 1) for label in ("measured", "commanded")
               for i in range(0, len(seeds), shard_size)]
    with out.open("x") as stream:
        for row in evaluate_shard.starmap(configs, order_outputs=False):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(f"{row['label']}-{row['train_seed']} seeds={row['seeds']} "
                  f"successes={sum(r['success'] for r in row['episodes'])}", flush=True)
