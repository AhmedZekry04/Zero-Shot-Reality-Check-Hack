"""Collect native 360x640 expert demonstrations for FLUX 3 Action fine-tuning on Modal.

Runs headless first to filter for successful seeds, then replays only successful seeds
with 640x360 EGL rendering for the three DROID-layout cameras [wrist, left, right].
Stores one compressed episode .npz per successful seed on zeroshot-flux3-cache and
computes exact FLUX 3 history-conditioning normalization quantiles.
"""
from __future__ import annotations

import io
import json
import os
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
                "MUJOCO_GL": "osmesa",
                "LP_NUM_THREADS": "2",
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

app = modal.App("zeroshot-flux3-data", image=image)
cache_vol = modal.Volume.from_name("zeroshot-flux3-cache", create_if_missing=True)

FORBIDDEN_EVAL_SEEDS = set(range(0, 4)) | set(range(9000, 9004))

DEFAULT_PLAN: list[tuple[str, int, int]] = [
    ("bolt_to_tray", 30000, 30059),
    ("bolt_and_nut_to_fixture", 30100, 30219),
    ("mock_bolt_standing_tray", 30300, 30339),
    ("mock_m24_hole_decoy", 30400, 30439),
    ("mock_m36_then_m24", 30500, 30539),
    ("mock_washer_on_standing_bolt", 30600, 30639),
    ("mock_washer_over_hole", 30700, 30739),
    ("mock_bolt_on_washer", 30800, 30839),
]


@app.function(
    cpu=4,
    memory=8192,
    timeout=1800,
    max_containers=42,
    volumes={"/flux3-cache": cache_vol},
)
def collect_360x640_shard(
    dataset_name: str,
    task: str,
    first: int,
    last: int,
    noise: float = 0.03,
    jpeg_quality: int = 90,
) -> dict:
    import numpy as np
    from PIL import Image
    from rc_engine.packs import load_packs
    from rc_engine.schema import JointDelta
    from rc_engine.tasks import builtin_catalog

    from infra.suite import MOCK, PACK
    from tools.expert import CAMS, EpisodeDone, Expert, MAXD

    for s in range(first, last + 1):
        if s in FORBIDDEN_EVAL_SEEDS:
            raise ValueError(f"Refusing to record eval seed {s}")

    out_dir = Path("/flux3-cache") / dataset_name / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = Path("/flux3-cache") / dataset_name / "receipts" / f"{task}_{first}-{last}.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        return json.loads(receipt.read_text())

    catalog = builtin_catalog()
    if task in MOCK:
        load_packs(PACK, catalog)

    class Flux3Expert(Expert):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.buf_jpg: dict[str, list[bytes]] = {c: [] for c in CAMS}
            self.buf_state: list[np.ndarray] = []
            self.buf_abs_act: list[np.ndarray] = []
            self.buf_dq: list[np.ndarray] = []
            self.buf_qtgt: list[np.ndarray] = []

        def run(self, seed: int) -> str:
            for c in CAMS:
                self.buf_jpg[c].clear()
            self.buf_state.clear()
            self.buf_abs_act.clear()
            self.buf_dq.clear()
            self.buf_qtgt.clear()
            return super().run(seed)

        def step(self, dq, grip, noisy):
            raw = self.raw
            if self.record:
                self.env.model.vis.quality.shadowsize = 512
                for cam_name in CAMS:
                    arr = self.env._grab(self.env.data, cam_name, (640, 360))
                    buf = io.BytesIO()
                    Image.fromarray(arr).save(buf, format="JPEG", quality=jpeg_quality)
                    self.buf_jpg[cam_name].append(buf.getvalue())
                q_before = self.q_tgt.copy()
                q_next_clean = q_before + dq
                self.buf_state.append(np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32))
                self.buf_abs_act.append(np.concatenate([q_next_clean, [grip]]).astype(np.float32))
                self.buf_dq.append(np.concatenate([dq, [grip]]).astype(np.float32))
                self.buf_qtgt.append(np.concatenate([q_before, [raw.gripper]]).astype(np.float32))
            exe = dq
            if noisy and self.noise > 0:
                exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
            res = self.env.step(JointDelta(tuple(float(v) for v in exe), float(grip)))
            self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
            self.q_tgt = self.env.target.copy()
            self.success = bool(res.success)
            if res.done or self.success or self.steps >= self.max_steps:
                raise EpisodeDone

    ex = Flux3Expert(task, noise=noise, record=False, debug=False, catalog=catalog, max_steps=1200, headless=False, render_width=640)

    t0 = time.monotonic()
    saved = 0
    total_frames = 0
    stats: dict[str, int] = {}
    for seed in range(first, last + 1):
        ep_path = out_dir / f"{task}_seed{seed:05d}.npz"
        if ep_path.exists():
            with np.load(ep_path) as d:
                total_frames += int(d["state"].shape[0])
            saved += 1
            stats["cached"] = stats.get("cached", 0) + 1
            continue

        ex.record = False
        result = ex.run(seed)
        stats[result] = stats.get(result, 0) + 1
        if result != "success":
            continue

        ex.record = True
        replay_res = ex.run(seed)
        if replay_res != "success" or len(ex.buf_state) < 25:
            stats["replay_drop"] = stats.get("replay_drop", 0) + 1
            continue

        np.savez(
            ep_path,
            wrist_jpg=np.array(ex.buf_jpg["wrist"], dtype=object),
            left_jpg=np.array(ex.buf_jpg["left"], dtype=object),
            right_jpg=np.array(ex.buf_jpg["right"], dtype=object),
            state=np.stack(ex.buf_state),
            action=np.stack(ex.buf_abs_act),
            dq=np.stack(ex.buf_dq),
            q_tgt=np.stack(ex.buf_qtgt),
            instruction=np.array(ex.instruction),
            task=np.array(task),
            seed=np.int64(seed),
            score=np.float32(ex.score),
        )
        saved += 1
        total_frames += len(ex.buf_state)

    summary = {
        "task": task,
        "first": first,
        "last": last,
        "attempted": last - first + 1,
        "saved": saved,
        "frames": total_frames,
        "stats": stats,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    receipt.write_text(json.dumps(summary, indent=2))
    cache_vol.commit()
    print(f"[data] {task} {first}-{last}: saved={saved}/{last-first+1} frames={total_frames} ({summary['elapsed_s']}s)", flush=True)
    return summary


@app.function(
    cpu=4,
    memory=16384,
    timeout=600,
    volumes={"/flux3-cache": cache_vol},
)
def build_manifest(dataset_name: str) -> dict:
    import numpy as np

    cache_vol.reload()
    root = Path("/flux3-cache") / dataset_name
    ep_dir = root / "episodes"
    ep_files = sorted(ep_dir.glob("*.npz"))
    if not ep_files:
        raise RuntimeError(f"No episodes found in {ep_dir}")

    all_states = []
    all_deltas = []
    episodes_meta = []
    task_counts: dict[str, int] = {}
    total_frames = 0

    for p in ep_files:
        with np.load(p, allow_pickle=True) as d:
            st = d["state"].astype(np.float32)
            act = d["action"].astype(np.float32)
            seed = int(d["seed"])
            task = str(d["task"])
            instr = str(d["instruction"])
            if seed in FORBIDDEN_EVAL_SEEDS:
                raise RuntimeError(f"Eval seed leak detected: {p}")
            n = int(st.shape[0])
            if n < 25:
                continue
            # Command-delta targets matching FLUX 3 ActionTargetNormalizerProcessorStep:
            # dims 0..5 = act[t] - act[t-1] (with t=0 using act[0] - st[0]), dim 6 = absolute gripper.
            prev_act = np.concatenate([st[:1], act[:-1]], axis=0)
            delta_act = act.copy()
            delta_act[:, :6] = act[:, :6] - prev_act[:, :6]
            all_states.append(st)
            all_deltas.append(delta_act)
            episodes_meta.append(
                {
                    "file": p.name,
                    "task": task,
                    "seed": seed,
                    "instruction": instr,
                    "length": n,
                }
            )
            task_counts[task] = task_counts.get(task, 0) + 1
            total_frames += n

    states_cat = np.concatenate(all_states, axis=0)
    deltas_cat = np.concatenate(all_deltas, axis=0)

    def _quantiles(arr: np.ndarray) -> dict[str, list[float]]:
        q01 = np.quantile(arr, 0.01, axis=0).astype(float).tolist()
        q99 = np.quantile(arr, 0.99, axis=0).astype(float).tolist()
        # Guard against zero-width quantiles (e.g. a static joint)
        for i in range(len(q01)):
            if q99[i] - q01[i] < 1e-4:
                q01[i] -= 1e-3
                q99[i] += 1e-3
        return {"q01": q01, "q99": q99}

    norm_stats = {
        "state": _quantiles(states_cat),
        "action": _quantiles(deltas_cat),
    }

    manifest = {
        "dataset_name": dataset_name,
        "fps": 20.0,
        "resolution_hw": [360, 640],
        "camera_order": ["wrist", "left", "right"],
        "action_dim": 7,
        "action_representation": "delta",
        "delta_absolute_dims": [6],
        "num_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "task_counts": task_counts,
        "normalization_stats": norm_stats,
        "episodes": episodes_meta,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    cache_vol.commit()
    print(f"[manifest] {dataset_name}: {len(episodes_meta)} episodes, {total_frames} frames, tasks={task_counts}", flush=True)
    return {k: v for k, v in manifest.items() if k != "episodes"}


@app.local_entrypoint()
def main(dataset_name: str = "demos_360x640_v1", shard_size: int = 10, manifest_only: bool = False):
    if not manifest_only:
        jobs = []
        for task, start, end in DEFAULT_PLAN:
            for s in range(start, end + 1, shard_size):
                jobs.append((dataset_name, task, s, min(s + shard_size - 1, end)))
        print(f"Launching {len(jobs)} shards across up to 42 CPU containers...", flush=True)
        results = list(collect_360x640_shard.starmap(jobs))
        tot_ep = sum(r["saved"] for r in results)
        tot_fr = sum(r["frames"] for r in results)
        print(f"Collection complete: {tot_ep} episodes, {tot_fr} frames across {len(results)} shards", flush=True)

    summary = build_manifest.remote(dataset_name)
    Path("/tmp/flux3_data_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
