"""Run independent data generation shards on Modal, or merge completed shards."""
import json
import os
from pathlib import Path

import modal

from tools.demo_subset import build_subset
from tools.generate_demos import DISTRACTORS, ROOT, generate, merge_shards, pick_variants, shard_arguments, verify_merged

ENGINE = Path(os.environ.get("RC_ENGINE_DIR", Path.home() / "data" / "rc-pack-a4979fc" /
                             "reality-check-practice" / "engine"))
if modal.is_local() and not (ENGINE / "rc_engine").is_dir():
    raise FileNotFoundError(f"RC_ENGINE_DIR must contain rc_engine: {ENGINE}")

GPUS = os.environ.get("RC_DEMO_GPU", "L4,A10,T4").split(",")
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
image = (
    modal.Image.from_registry(POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    .env({"MUJOCO_GL": "egl", "PYTHONPATH": "/work:/engine", "OPENBLAS_NUM_THREADS": "1",
          "OMP_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics"})
    .workdir("/work")
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tools", "/work/tools", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "training", "/work/training")
)
app = modal.App("zeroshot-demo-generation")
volume = modal.Volume.from_name("zeroshot-lerobot-demos", create_if_missing=True)
MOUNT = Path("/demos")


def run_path(name):
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("run name must contain only alphanumeric characters, underscores, or hyphens")
    return MOUNT / name


def run_shard(run, variant, start, stop, success_limit, noise, extra_distractors, backend):
    os.environ["MUJOCO_GL"] = backend
    volume.reload()
    report = generate(variant, start, stop, 0, run_path(run) / "shards" / f"{variant}-{start}-{stop}",
                      noise, render_backend=backend, distractors=DISTRACTORS if extra_distractors else None,
                      success_limit=success_limit)
    volume.commit()
    return report


@app.function(image=image, gpu=GPUS, cpu=4, memory=8192,
              volumes={str(MOUNT): volume}, timeout=14400)
def worker(run, variant, start, stop, success_limit, noise, extra_distractors):
    return run_shard(run, variant, start, stop, success_limit, noise, extra_distractors, "egl")


@app.function(image=image, cpu=4, memory=8192, volumes={str(MOUNT): volume}, timeout=14400)
def cpu_worker(run, variant, start, stop, success_limit, noise, extra_distractors):
    return run_shard(run, variant, start, stop, success_limit, noise, extra_distractors, "osmesa")


@app.function(image=image, cpu=4, memory=8192, volumes={str(MOUNT): volume}, timeout=14400)
def merge(run):
    volume.reload()
    target = run_path(run)
    shards = [p.parent for p in (target / "shards").glob("*/report.json")]
    out = target / "merged"
    merge_shards(shards, out)
    report = verify_merged(out)
    (target / "merge-report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(image=image, cpu=4, memory=8192, volumes={str(MOUNT): volume}, timeout=14400)
def subset(run, budget):
    volume.reload()
    target = run_path(run)
    source = target / "merged"
    out = target / f"subset-{budget}"
    report = build_subset(source, out, budget, f"modal://zeroshot-lerobot-demos/{run}/merged")
    volume.commit()
    return report


@app.local_entrypoint()
def main(run: str, seed_start: int = 0, seed_stop: int = 5, variants: str = "all",
         episodes_per_variant: int = 5, seeds_per_worker: int = 25, noise: float = 0.05,
         combine: bool = False, merge_only: bool = False, report_out: str = "",
         extra_distractors: bool = False, backend: str = "gpu", successful_per_variant: int = 0,
         subset_budget_bytes: int = 0):
    if subset_budget_bytes:
        if subset_budget_bytes < 0 or combine or merge_only:
            raise ValueError("a subset requires a positive byte budget and an existing merge")
        print(json.dumps(subset.remote(run, subset_budget_bytes), indent=2))
        return
    workers = {"gpu": worker, "cpu": cpu_worker}
    if backend not in workers:
        raise ValueError("backend must be gpu or cpu")
    if not merge_only:
        arguments = shard_arguments(run, pick_variants(variants), seed_start, seed_stop, episodes_per_variant,
                                    seeds_per_worker, successful_per_variant, noise, extra_distractors)
        reports = list(workers[backend].starmap(arguments))
        attempted = sum(r["attempted"] for r in reports)
        successful = sum(r["successful"] for r in reports)
        hours = sum(r["worker_seconds"] for r in reports) / 3600
        for variant in sorted({r["variant"] for r in reports}):
            rows = [r for r in reports if r["variant"] == variant]
            print(f"{variant}: {sum(r['successful'] for r in rows)}/{sum(r['attempted'] for r in rows)}")
        unit = "GPU" if backend == "gpu" else "CPU worker"
        print(f"{successful}/{attempted} successes; {hours:.4f} active {unit}-hours; "
              f"{successful / hours:.1f} successful episodes/{unit}-hour")
        print(f"protective stops: {sum(r['protective_stops'] for r in reports)}")
        if report_out:
            Path(report_out).write_text(json.dumps(reports, indent=2) + "\n")
        underfilled = [r["variant"] for r in reports if r["successful"] < successful_per_variant]
        if underfilled:
            raise RuntimeError(f"seed range exhausted below success quota: {', '.join(underfilled)}")
        combine = combine and successful > 0
    if combine or merge_only:
        print(json.dumps(merge.remote(run), indent=2))
