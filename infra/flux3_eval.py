"""Modal RTX PRO 6000 self-test and PR #1 held-out harness evaluation for FLUX 3 Action."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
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
                "NVIDIA_DRIVER_CAPABILITIES": "all",
                "MUJOCO_GL": "egl",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "F3_NATTEN_BACKEND": "flex-fna",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "2",
                "PYTHONPATH": "/submission:/opt/rc-eval",
            }
        )
        .add_local_file(RELEASE_PATH, "/opt/rc-eval/release.json")
        .add_local_file(REPO / "manifest.json", "/submission/manifest.json")
        .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "scripts", "/submission/scripts", ignore=["**/__pycache__"])
        .add_local_dir(REPO / "tools", "/submission/tools", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "engine/rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "runner/rc_runner", "/opt/rc-eval/rc_runner", ignore=["**/__pycache__"])
        .add_local_dir(BUNDLE / "checks/rc_checks/rc_checks", "/opt/rc-eval/rc_checks", ignore=["**/__pycache__"])
    )

app = modal.App("zeroshot-flux3-eval", image=image)
cache_vol = modal.Volume.from_name("zeroshot-flux3-cache", create_if_missing=True)


def _assemble_weights_view(run_ckpt_rel: str, dst: Path) -> Path:
    """Create a read-only-style /weights layout with symlinks to policy + base VAE + text encoder."""
    ckpt = Path("/flux3-cache") / run_ckpt_rel
    base = Path("/flux3-cache/flux-3-action-base")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for item in ckpt.iterdir():
        (dst / item.name).symlink_to(item)
    (dst / "video_vae.safetensors").symlink_to(base / "video_vae.safetensors")
    (dst / "text_encoder").symlink_to(base / "text_encoder")
    return dst


def _make_flux3_repo(dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree("/submission/policy", dst / "policy", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree("/submission/scripts", dst / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "manifest.json").write_text(
        json.dumps(
            {
                "contract": "v0",
                "schema_version": 3,
                "entry_point": "policy.flux3:Flux3ActionPolicy",
            },
            indent=2,
        )
    )
    return dst


@app.function(
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=1800,
    block_network=True,
    volumes={"/flux3-cache": cache_vol},
)
def run_selftest(run_ckpt_rel: str, exec_steps: int = 12) -> dict:
    cache_vol.reload()
    weights = _assemble_weights_view(run_ckpt_rel, Path("/scratch/weights"))
    repo = _make_flux3_repo(Path("/scratch/repo"))
    env = {
        **os.environ,
        "RC_WEIGHTS_DIR": str(weights),
        "RC_SUBMISSION_DIR": str(repo),
        "FLUX3_EXEC_STEPS": str(exec_steps),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "F3_NATTEN_BACKEND": "flex-fna",
        "HOME": "/scratch/home",
        "TMPDIR": "/scratch/tmp",
    }
    Path("/scratch/home").mkdir(parents=True, exist_ok=True)
    Path("/scratch/tmp").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, str(repo / "scripts/selftest.py"), "--weights", str(weights)],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = round(time.monotonic() - t0, 1)
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    passed = proc.returncode == 0 and "ALL PASS" in proc.stdout
    return {
        "passed": passed,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-2000:],
    }


@app.function(
    gpu=["RTX-PRO-6000", "H100", "H200"],
    cpu=8,
    memory=65536,
    timeout=3600,
    block_network=True,
    max_containers=8,
    volumes={"/flux3-cache": cache_vol},
)
def eval_task_rtx6000(run_ckpt_rel: str, task: str, seeds: list[int], exec_steps: int = 12) -> dict:
    from threading import Event, Thread
    from infra.eval import evaluate
    from infra.suite import PACK

    cache_vol.reload()
    weights = _assemble_weights_view(run_ckpt_rel, Path("/scratch/weights"))
    repo = _make_flux3_repo(Path("/scratch/repo"))
    log_dir = Path("/scratch/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("/scratch/home").mkdir(parents=True, exist_ok=True)
    Path("/scratch/tmp").mkdir(parents=True, exist_ok=True)

    gpu_samples: list[int] = []
    gpu_names: set[str] = set()
    done = Event()

    def _sample_gpu() -> None:
        while not done.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                for line in out.splitlines():
                    name, mem = line.split(",")
                    gpu_names.add(name.strip())
                    gpu_samples.append(int(mem.strip()))
            except Exception:
                return
            done.wait(2)

    monitor = Thread(target=_sample_gpu, daemon=True)
    engine_log = (log_dir / "engine.log").open("w")
    engine_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rc_engine",
            "--host",
            "127.0.0.1",
            "--task-packs",
            str(PACK),
            "--tasks",
            task,
        ],
        cwd="/submission",
        stdout=engine_log,
        stderr=subprocess.STDOUT,
    )
    exec_steps_file = weights / "flux3_exec_steps.txt"
    exec_steps_file.unlink(missing_ok=True)
    exec_steps_file.write_text(str(exec_steps))
    monitor.start()
    try:
        report = evaluate(
            engine_url="http://127.0.0.1:8090",
            repo=repo,
            weights=weights,
            tasks=[task],
            seeds=seeds,
            log_dir=log_dir,
            max_steps=1200,
        )
        report["gpu_name"] = sorted(gpu_names)[0] if gpu_names else "unknown"
        report["gpu_used_mb"] = max(gpu_samples, default=0)
        report["task"] = task
        report["seeds"] = seeds
        report["exec_steps"] = exec_steps
        return report
    except BaseException:
        for p in log_dir.glob("*.log"):
            print(f"--- {p.name} ---\n" + "\n".join(p.read_text().splitlines()[-15:]), flush=True)
        raise
    finally:
        done.set()
        if engine_proc.poll() is None:
            engine_proc.terminate()
            try:
                engine_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                engine_proc.kill()
        engine_log.close()
        monitor.join()


@app.function(
    gpu=["RTX-PRO-6000", "H100", "H200"],
    cpu=4,
    memory=65536,
    timeout=900,
    block_network=True,
    volumes={"/flux3-cache": cache_vol},
)
def diagnose_ckpt(run_ckpt_rel: str, dataset: str = "demos_360x640_v1") -> dict:
    import io
    import numpy as np
    import torch
    from PIL import Image
    from policy.flux3 import Flux3ActionPolicy

    cache_vol.reload()
    weights = _assemble_weights_view(run_ckpt_rel, Path("/scratch/weights"))
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    pol = Flux3ActionPolicy()
    pol.load()

    ds_root = Path("/flux3-cache") / dataset
    manifest = json.loads((ds_root / "manifest.json").read_text())
    ep_rel = manifest["episodes"][0]["file"]
    d = np.load(ds_root / "episodes" / ep_rel, allow_pickle=True)
    instr = str(d["instruction"])
    print(f"[diag] ep={ep_rel} task={d['task']} instr={instr!r} T={len(d['state'])}", flush=True)
    print(f"[diag] postprocess steps: {[type(s).__name__ for s in pol.postprocess.steps]}", flush=True)
    print(f"[diag] preprocess steps: {[type(s).__name__ for s in pol.preprocess.steps]}", flush=True)

    out_rows = []
    for t in (0, 40, 100):
        if t + 17 >= len(d["state"]):
            continue
        raw_obs = {
            "observation.state": torch.from_numpy(d["state"][t : t + 1].astype(np.float32)),
            "task": instr,
        }
        for cname, ckey in [
            ("wrist_jpg", "observation.images.wrist"),
            ("left_jpg", "observation.images.left"),
            ("right_jpg", "observation.images.right"),
        ]:
            arr = np.asarray(Image.open(io.BytesIO(d[cname][t])).convert("RGB"), dtype=np.uint8)
            raw_obs[ckey] = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous().unsqueeze(0)

        pol.policy.reset()
        pol.preprocess.reset()
        pol.postprocess.reset()
        anchor = d["q_tgt"][0:1] if t == 0 else d["action"][t - 1 : t]
        if pol._history_step is not None:
            pol._history_step.last_command = torch.from_numpy(anchor.astype(np.float32))
        with torch.inference_mode():
            batch = pol.preprocess(raw_obs)
            chunk = pol.policy.predict_action_chunk(batch)
            post = pol.postprocess(chunk)

        gt_abs = d["action"][t : t + 17]
        gt_dq = d["dq"][t : t + 17]
        raw_np = chunk[0].detach().float().cpu().numpy()
        post_np = post[0].detach().float().cpu().numpy()
        pred_dq = np.diff(np.concatenate([anchor[:, :6], post_np[:, :6]], axis=0), axis=0)
        mae_abs = float(np.mean(np.abs(post_np[:, :6] - gt_abs[:, :6])))
        mae_dq = float(np.mean(np.abs(pred_dq - gt_dq[:, :6])))
        row = {
            "t": t,
            "anchor": np.round(anchor[0], 4).tolist(),
            "gt_abs_0": np.round(gt_abs[0], 4).tolist(),
            "gt_abs_8": np.round(gt_abs[8], 4).tolist(),
            "post_0": np.round(post_np[0], 4).tolist(),
            "post_8": np.round(post_np[8], 4).tolist(),
            "raw_0": np.round(raw_np[0], 4).tolist(),
            "gt_dq_0": np.round(gt_dq[0], 4).tolist(),
            "pred_dq_0": np.round(pred_dq[0], 4).tolist(),
            "mae_abs_rad": round(mae_abs, 4),
            "mae_dq_rad": round(mae_dq, 4),
        }
        print(f"[diag] t={t}: {json.dumps(row)}", flush=True)
        out_rows.append(row)
    return {"episode": ep_rel, "rows": out_rows}


@app.function(cpu=2, memory=4096, timeout=120)
def inspect_processor() -> str:
    import inspect
    from lerobot.policies.flux3 import processor_flux3
    return inspect.getsource(processor_flux3)


@app.local_entrypoint()
def main(
    run_ckpt: str = "runs/flux3_gd_v1/final",
    mode: str = "all",
    exec_steps: int = 12,
    public_seeds: str = "0-3,9000-9015",
    mock_seeds: str = "9000-9003",
    out_name: str = "flux3_gd_v1_eval",
):
    if mode == "inspect-proc":
        print(inspect_processor.remote())
        return
    if mode == "diag":
        res = diagnose_ckpt.remote(run_ckpt)
        print(json.dumps(res, indent=2))
        return
    from infra.suite import MOCK, PUBLIC

    def _parse_seeds(spec: str) -> list[int]:
        out = []
        for part in spec.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        return out

    result: dict = {"run_ckpt": run_ckpt, "exec_steps": exec_steps}
    if mode in ("selftest", "all"):
        print(f"Running v13 selftest on RTX PRO 6000 for {run_ckpt}...", flush=True)
        st = run_selftest.remote(run_ckpt, exec_steps=exec_steps)
        result["selftest"] = st
        print(f"Selftest passed={st['passed']} ({st['elapsed_s']}s)", flush=True)
        if not st["passed"]:
            Path(f"/tmp/{out_name}.json").write_text(json.dumps(result, indent=2))
            raise RuntimeError("Selftest FAILED — aborting eval")

    if mode in ("eval", "all"):
        pub_list = _parse_seeds(public_seeds)
        mock_list = _parse_seeds(mock_seeds)
        jobs = [(run_ckpt, t, pub_list, exec_steps) for t in PUBLIC] + [
            (run_ckpt, t, mock_list, exec_steps) for t in MOCK
        ]
        print(f"Launching {len(jobs)} parallel RTX PRO 6000 eval jobs...", flush=True)
        reports = list(eval_task_rtx6000.starmap(jobs))
        result["task_reports"] = reports

        # Aggregate summary
        pub_pts, mock_pts = [], []
        pub_done, pub_tot = 0, 0
        mock_done, mock_tot = 0, 0
        act_p95s, ready_times = [], []
        for rep in reports:
            t = rep["task"]
            t_info = rep.get("tasks", {}).get(t, {})
            mp = t_info.get("mean_points")
            cr = t_info.get("completion_rate", 0.0)
            n = t_info.get("repetitions", 0)
            if t in PUBLIC:
                if mp is not None:
                    pub_pts.append(mp)
                pub_done += round(cr * n)
                pub_tot += n
            else:
                if mp is not None:
                    mock_pts.append(mp)
                mock_done += round(cr * n)
                mock_tot += n
            at = rep.get("act", {})
            if at.get("p95_ms") is not None:
                act_p95s.append(at["p95_ms"])
            st_info = rep.get("startup", {}).get(t, {})
            ready_val = st_info.get("readyz_s")
            if ready_val is not None:
                ready_val = float(ready_val) + float(st_info.get("warmup_s") or 0.0)
                ready_times.append(ready_val)

        result["summary"] = {
            "public_mean_points": round(sum(pub_pts) / len(pub_pts), 2) if pub_pts else None,
            "mock_mean_points": round(sum(mock_pts) / len(mock_pts), 2) if mock_pts else None,
            "public_completion": f"{pub_done}/{pub_tot} ({100*pub_done/max(1,pub_tot):.1f}%)",
            "mock_completion": f"{mock_done}/{mock_tot} ({100*mock_done/max(1,mock_tot):.1f}%)",
            "act_p95_ms_max": round(max(act_p95s), 1) if act_p95s else None,
            "ready_s_max": round(max(ready_times), 1) if ready_times else None,
        }
        print("\n=== EVAL SUMMARY ===")
        print(json.dumps(result["summary"], indent=2))

    out_path = Path(f"/tmp/{out_name}.json")
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved full eval report to {out_path}", flush=True)
