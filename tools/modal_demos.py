"""Run independent data generation shards on Modal, or merge completed shards."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import subprocess
from threading import Event, Thread
import time

import modal

from tools.demo_subset import build_subset
from tools.generate_demos import (
    ROOT, generate_shard, gl_renderer, merge_shards, packed_shards, pick_variants,
    shard_arguments, variant_quotas, verify_merged, write_recorder_collection,
)

ENGINE = Path(os.environ.get("RC_ENGINE_DIR", Path.home() / "data" / "pack2" /
                             "reality-check-practice" / "engine"))
if modal.is_local() and not (ENGINE / "rc_engine").is_dir():
    raise FileNotFoundError(f"RC_ENGINE_DIR must contain rc_engine: {ENGINE}")

GPUS = os.environ.get("RC_DEMO_GPU", "L4,A10,T4").split(",")
H100_MAX_CONTAINERS = int(os.environ.get("RC_H100_MAX_CONTAINERS", "10"))
H100_CPU, H100_MEMORY = 32, 65536
POLICY_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def collection_env():
    env = {"RC_POLICY_IMAGE": POLICY_IMAGE}
    if modal.is_local():
        published = ENGINE.parent / "PUBLISHED_FROM"
        if published.is_file():
            env["RC_ENGINE_COMMIT"] = published.read_text().strip()
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "policy/skills.py"], cwd=ROOT).returncode == 0:
            env["RC_EXPERT_COMMIT"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return env


image = (
    modal.Image.from_registry(POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    .env({"MUJOCO_GL": "egl", "PYTHONPATH": "/work:/engine", "OPENBLAS_NUM_THREADS": "1",
          "OMP_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics", **collection_env()})
    .workdir("/work")
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tools", "/work/tools", ignore=["**/__pycache__"])
    .add_local_file(ROOT / "infra/recording_schema.py", "/work/infra/recording_schema.py")
    .add_local_dir(ROOT / "policy", "/work/policy", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "training", "/work/training", ignore=["historical-lerobot-subset"])
)
app = modal.App("zeroshot-demo-generation")
volume = modal.Volume.from_name("zeroshot-lerobot-demos", create_if_missing=True)
MOUNT = Path("/demos")


def run_path(name):
    if not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError("run name must contain only alphanumeric characters, underscores, or hyphens")
    return MOUNT / name


def run_shard(run, *arg):
    volume.reload()
    report = generate_shard((run_path(run), *arg))
    volume.commit()
    return report


@app.function(image=image, gpu=GPUS, cpu=4, memory=8192,
              volumes={str(MOUNT): volume}, timeout=14400)
def worker(run, variant, start, stop, success_limit, noise, extra_distractors):
    return run_shard(run, variant, start, stop, success_limit, noise, extra_distractors, "egl")


@app.function(image=image, cpu=4, memory=8192, volumes={str(MOUNT): volume}, timeout=14400)
def cpu_worker(run, variant, start, stop, success_limit, noise, extra_distractors):
    return run_shard(run, variant, start, stop, success_limit, noise, extra_distractors, "osmesa")


@app.function(image=image, gpu="H100", cpu=32, memory=65536, timeout=180)
def h100_probe():
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    print(f"provisioned GPU: {gpu}", flush=True)
    return {"gpu": gpu, "egl_renderer": gl_renderer(require_nvidia=True)}


def gpu_stats(stop, utilization, memory):
    while not stop.is_set():
        row = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True)
        for line in row.stdout.splitlines():
            usage, used = line.split(",")
            if usage.strip().isdigit():
                utilization.append(int(usage))
            if used.strip().isdigit():
                memory.append(int(used))
        stop.wait(1)


@app.function(image=image, gpu="H100", cpu=H100_CPU, memory=H100_MEMORY,
              max_containers=H100_MAX_CONTAINERS, volumes={str(MOUNT): volume}, timeout=14400)
def h100_worker(arguments):
    start = time.perf_counter()
    volume.reload()
    stop = Event()
    utilization, memory = [], []
    sampler = Thread(target=gpu_stats, args=(stop, utilization, memory), daemon=True)
    sampler.start()
    try:
        work = [(run_path(run), *arg, "egl") for run, *arg in arguments]
        with ProcessPoolExecutor(max_workers=len(work), mp_context=multiprocessing.get_context("spawn")) as pool:
            reports = list(pool.map(generate_shard, work))
        volume.commit()
    finally:
        stop.set()
        sampler.join()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    seconds = time.perf_counter() - start
    success = sum(report["successful"] for report in reports)
    summary = {"processes": len(arguments), "gpu": gpu, "seconds": seconds, "successful": success,
               "successes_per_gpu_hour": success * 3600 / seconds,
               "mean_gpu_util_pct": mean(utilization) if utilization else None,
               "max_gpu_util_pct": max(utilization, default=None), "gpu_util_samples": len(utilization),
               "max_vram_mib": max(memory, default=None)}
    print(json.dumps(summary), flush=True)
    return {"reports": reports, **summary}


def sweep(run, process_counts, report_out):
    counts = [int(value) for value in process_counts.split(",")]
    if any(not 0 < count <= 48 for count in counts):
        raise ValueError("process counts must be in [1, 48]")
    cases = ("train_m16b_bore_m16", "train_m24n_hex_m30", "train_m33w_tray", "train_m30b_tray")
    groups = [[(f"{run}-{count}", cases[i % len(cases)], 30000 + 5 * i, 30005 + 5 * i, 1, 0.05, False)
               for i in range(count)] for count in counts]
    rows = list(h100_worker.map(groups))
    summaries = [{k: v for k, v in row.items() if k != "reports"} for row in rows]
    print(json.dumps(summaries, indent=2))
    if report_out:
        Path(report_out).write_text(json.dumps(summaries, indent=2) + "\n")


@app.function(image=image, cpu=4, memory=8192, volumes={str(MOUNT): volume}, timeout=14400)
def merge(run):
    volume.reload()
    target = run_path(run)
    shards = [p.parent for p in (target / "shards").glob("*/report.json")]
    recorder_shards = [shard for shard in shards if (shard / "recorder-v2" / "dataset.json").is_file()]
    if recorder_shards and len(recorder_shards) != len(shards):
        raise ValueError("cannot combine recorder-v2 shards with legacy or incomplete recorder exports")
    out = target / "merged"
    merge_shards(shards, out)
    report = verify_merged(out)
    if recorder_shards:
        recorder_out = target / "recorder-v2"
        card = write_recorder_collection(shards, recorder_out, copy_archives=True)
        report["recorder_v2"] = {"path": f"modal://zeroshot-lerobot-demos/{run}/recorder-v2",
                                 "families": card["families"], "totals": card["totals"]}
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
def main(run: str, seed_start: int = 30000, seed_stop: int = 30005, variants: str = "all",
         episodes_per_variant: int = 5, seeds_per_worker: int = 25, noise: float = 0.05,
         combine: bool = False, merge_only: bool = False, report_out: str = "",
         extra_distractors: bool = False, backend: str = "h100", successful_per_variant: int = 0,
         subset_budget_bytes: int = 0, processes_per_gpu: int = 48, successes_per_process: int = 2,
         sweep_process_counts: str = "", probe_h100: bool = False, family_quotas: str = ""):
    if probe_h100:
        print(json.dumps(h100_probe.remote(), indent=2), flush=True)
        return
    if sweep_process_counts:
        sweep(run, sweep_process_counts, report_out)
        return
    if subset_budget_bytes:
        if subset_budget_bytes < 0 or combine or merge_only:
            raise ValueError("a subset requires a positive byte budget and an existing merge")
        print(json.dumps(subset.remote(run, subset_budget_bytes), indent=2))
        return
    workers = {"gpu": worker, "cpu": cpu_worker, "h100": h100_worker}
    if backend not in workers:
        raise ValueError("backend must be h100, gpu, or cpu")
    if not merge_only:
        if not 30000 <= seed_start < seed_stop <= 40000:
            raise ValueError("new generation requires a seed range inside [30000, 40000)")
        if family_quotas and successful_per_variant:
            raise ValueError("choose either family quotas or a uniform per-variant quota")
        chosen = pick_variants(variants)
        arguments = shard_arguments(run, chosen, seed_start, seed_stop, episodes_per_variant, seeds_per_worker,
                                    successful_per_variant, noise, extra_distractors)
        quotas = (variant_quotas(chosen, json.loads(family_quotas)) if family_quotas else
                  {name: successful_per_variant for name in chosen})
        if family_quotas:
            arguments = []
            for name, quota in quotas.items():
                if backend == "h100":
                    arguments.extend(packed_shards(run, [name], seed_start, seed_stop, quota,
                                                   min(quota, successes_per_process), noise, extra_distractors))
                else:
                    arguments.extend(shard_arguments(run, [name], seed_start, seed_stop, 0, seeds_per_worker,
                                                     quota, noise, extra_distractors))
        if backend == "h100":
            if not 1 <= processes_per_gpu <= 48:
                raise ValueError("processes per GPU must be in [1, 48]")
            if successful_per_variant:
                arguments = packed_shards(run, chosen, seed_start, seed_stop, successful_per_variant,
                                          successes_per_process, noise, extra_distractors)
            groups = [arguments[i:i + processes_per_gpu] for i in range(0, len(arguments), processes_per_gpu)]
            packs = list(h100_worker.map(groups))
            reports = [report for pack in packs for report in pack["reports"]]
            seconds = sum(pack["seconds"] for pack in packs)
        else:
            reports = list(workers[backend].starmap(arguments))
            seconds = sum(r["worker_seconds"] for r in reports)
        attempted = sum(r["attempted"] for r in reports)
        successful = sum(r["successful"] for r in reports)
        hours = seconds / 3600
        per_variant = {name: sum(r["successful"] for r in reports if r["variant"] == name) for name in chosen}
        for variant in sorted({r["variant"] for r in reports}):
            rows = [r for r in reports if r["variant"] == variant]
            print(f"{variant}: {per_variant[variant]}/{sum(r['attempted'] for r in rows)}")
        unit = "CPU worker" if backend == "cpu" else "GPU"
        print(f"{successful}/{attempted} successes; {hours:.4f} active {unit}-hours; "
              f"{successful / hours:.1f} successful episodes/{unit}-hour")
        print(f"protective stops: {sum(r['protective_stops'] for r in reports)}")
        if report_out:
            Path(report_out).write_text(json.dumps(reports, indent=2) + "\n")
        underfilled = [name for name, count in per_variant.items() if count < quotas[name]]
        if underfilled:
            raise RuntimeError(f"seed range exhausted below success quota: {', '.join(underfilled)}")
        combine = combine and successful > 0
    if combine or merge_only:
        print(json.dumps(merge.remote(run), indent=2))
