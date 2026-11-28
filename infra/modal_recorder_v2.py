"""Run a bounded recorder-v2 pilot on the published a4979fc practice bundle."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import modal

REPO = Path(__file__).resolve().parents[1]
ENGINE = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
VOLUME = "zeroshot-eval-artifacts"
SUITE_START = 60000
PILOT_ATTEMPTS_PER_TASK = 38
QUOTAS = dict(stand=34, washer_hole=34, washer_bolt=33, stack=33, insert_decoy=33, multi_nut=33)
GPU = ["L4", "A10G", "T4"]
image = None
if modal.is_local():
    bundle = Path(os.environ["RC_BUNDLE"])
    if (bundle / "PUBLISHED_FROM").read_text().strip() != ENGINE:
        raise ValueError("RC_BUNDLE must point to the original a4979fc practice bundle")
    release = json.loads((bundle / "runtime/release.json").read_text())["image"]
    pin = f"{release['repository']}@{release['platform_digests']['linux/amd64']}"
    image = (modal.Image.from_registry(pin)
             .dockerfile_commands("ENTRYPOINT []")
             .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "RC_SAFETY_STOP": "measure",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "PYTHONPATH": "/submission:/bundle"})
             .add_local_file(bundle / "PUBLISHED_FROM", "/bundle/PUBLISHED_FROM")
             .add_local_dir(bundle / "engine/rc_engine", "/bundle/rc_engine", ignore=["**/__pycache__"])
             .add_local_dir(REPO / "infra", "/submission/infra", ignore=["**/__pycache__"])
             .add_local_dir(REPO / "tools", "/submission/tools", ignore=["**/__pycache__"])
             .add_local_dir(REPO / "policy", "/submission/policy", ignore=["**/__pycache__"]))

app = modal.App("a4979fc-recorder-v2", image=image)
artifacts = modal.Volume.from_name(VOLUME)
ROOT = Path("/demos/recorder-v2")


def make_expert(task, recorder=None):
    import mujoco
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    from infra.training_pack import write_pack
    from tools.expert import Expert

    if Path("/bundle/PUBLISHED_FROM").read_text().strip() != ENGINE or mujoco.__version__ != "4.0.1":
        raise RuntimeError("Unexpected engine build")
    catalog = builtin_catalog()
    with TemporaryDirectory(dir="/scratch") as directory:
        load_packs(write_pack(Path(directory), official_instructions=True), catalog)
    return Expert(task, 0.03, False, False, catalog=catalog, max_steps=1200, headless=True,
                  a4979fc_guard=True, recorder=recorder)


def render_probe(fixtures):
    from tools.recorder_v2 import frames

    class Probe:
        def reset(self):
            self.samples = []

        def capture(self, expert, _delta, _grip):
            if expert.steps in (0, 24, 80):
                snapshot = expert.env.replay_snapshot()
                self.samples.append((expert.steps, snapshot["state"], frames(expert.env).tobytes()))

    samples = {}
    for task, seed in fixtures:
        probe = Probe()
        expert = make_expert(task, probe)
        expert.max_steps = 81
        try:
            expert.run(seed)
            if len(probe.samples) != 3:
                raise RuntimeError(f"Incomplete renderer probe for {task} seed {seed}")
            samples[(task, seed)] = probe.samples
        finally:
            expert.env.close()
    return samples


@app.function(cpu=2, memory=4096, timeout=600)
def probe_osmesa(fixtures):
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    return render_probe(fixtures)


@app.function(gpu=GPU, cpu=2, memory=4096, timeout=600)
def probe_egl(fixtures, cpu_samples):
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    import numpy as np
    from infra.recording_schema import HEIGHT, WIDTH
    from tools.recorder_v2 import render_state

    diffs = []
    for task, seed in fixtures:
        expert = make_expert(task)
        env = expert.env
        try:
            env.reset(seed, {"profile": "public"})
            for step, state, rgb in cpu_samples[(task, seed)]:
                a = np.frombuffer(rgb, dtype=np.uint8).reshape(HEIGHT, WIDTH, 9)
                b = render_state(env, state)
                views = []
                for index, name in enumerate(("wrist", "left", "right")):
                    i = index * 3
                    diff = np.abs(a[..., i:i + 3].astype(np.int16) - b[..., i:i + 3])
                    views.append(dict(camera=name, mean_abs=float(diff.mean()), max_abs=int(diff.max()),
                                      changed_fraction=float((diff != 0).any(axis=-1).mean())))
                diffs.append(dict(task=task, seed=seed, step=step, views=views))
        finally:
            env.close()
    return diffs


@app.function(gpu=GPU, cpu=2, memory=4096, timeout=5400, max_containers=24,
              volumes={"/demos": artifacts})
def collect_variant(tag, task, start, stop, quota, expert_commit, bundle_image):
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    from tools.recorder_v2 import Recorder, overlay

    root = ROOT / tag
    shard_dir = root / "shards" / task
    shard_dir.mkdir(parents=True, exist_ok=True)
    receipt = root / "receipts" / f"{task}.json"
    receipt.parent.mkdir(exist_ok=True)
    if receipt.exists():
        raise FileExistsError(receipt)
    totals = Counter(attempted=0, kept=0, stops=0, failed=0, raw_frames=0, raw_idle=0,
                     kept_frames=0, kept_idle=0)
    files, stop_rows = [], []
    recorder = Recorder()
    expert = make_expert(task)
    try:
        for seed in range(start, stop):
            if totals["kept"] == quota:
                break
            totals["attempted"] += 1
            result = expert.run(seed)
            if expert.protective_stop:
                totals["stops"] += 1
                stop_rows.append(dict(seed=seed, **expert.protective_stop))
            elif result == "success":
                expected = expert.steps, expert.score, expert.env.state_hash()
                expert.recorder = recorder
                try:
                    if expert.run(seed) != "success" or expert.protective_stop or expected != (
                            expert.steps, expert.score, expert.env.state_hash()):
                        raise RuntimeError(f"Rendered replay diverged from screened {task}/{seed}")
                finally:
                    expert.recorder = None
                path = shard_dir / f"{seed}.npz"
                if path.exists():
                    raise FileExistsError(path)
                recorder.save(path, expert, seed)
                if not files:
                    for index, where in enumerate((0, len(recorder.rows) // 3, 2 * len(recorder.rows) // 3, -1)):
                        overlay(shard_dir / f"{seed}-projection-{index}.png", recorder.rows[where])
                totals.update(kept=1, raw_frames=expert.steps, raw_idle=recorder.idle_seen,
                              kept_frames=len(recorder.rows), kept_idle=sum(r["idle"] for r in recorder.rows))
                files.append(str(path.relative_to(root)))
            else:
                totals["failed"] += 1
    finally:
        expert.env.close()
    row = dict(task=task, family=task.removeprefix("train_").rsplit("_", 1)[0], seed_range=[start, stop],
               quota=quota, engine_commit=ENGINE, expert_commit=expert_commit, policy_image=bundle_image,
               render_backend="egl", files=files, stop_rows=stop_rows, **totals)
    receipt.write_text(json.dumps(row, indent=2))
    artifacts.commit()
    return row


@app.function(cpu=1, memory=2048, timeout=600, volumes={"/demos": artifacts})
def finish(tag, card):
    root = ROOT / tag
    receipts = sorted((root / "receipts").glob("*.json"))
    if {p.stem for p in receipts} != {r["task"] for r in card["tasks"]}:
        raise RuntimeError("Missing or unexpected pilot receipts")
    for path in receipts:
        row = json.loads(path.read_text())
        if row not in card["tasks"] or any(not (root / file).is_file() for file in row["files"]):
            raise RuntimeError(f"Receipt mismatch: {path}")
    (root / "dataset.json").write_text(json.dumps(card, indent=2))
    artifacts.commit()


@app.local_entrypoint()
def main(tag: str, output: str, probe_only: bool = False):
    from infra.recording_schema import FIELDS, HEIGHT, IDLE_CAP, IDLE_RAD, PHASES, WIDTH
    from infra.training_pack import pack

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
        raise ValueError("Invalid collection tag")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True):
        raise ValueError("Commit the expert and recorder before launch")
    plan = []
    for index, task in enumerate(pack(official_instructions=True)["tasks"]):
        name = task["task_id"]
        family, variant = name.removeprefix("train_").rsplit("_", 1)
        quota, extra = divmod(QUOTAS[family], 3)
        seed = SUITE_START + index * PILOT_ATTEMPTS_PER_TASK
        plan.append((name, seed, seed + PILOT_ATTEMPTS_PER_TASK, quota + (int(variant) < extra)))
    fixtures = [(plan[k][0], plan[k][1]) for k in (0, 3, 6)]
    print("Rendering matched OSMesa probe frames", flush=True)
    cpu_frames = probe_osmesa.remote(fixtures)
    print("Rendering matched EGL probe frames", flush=True)
    diffs = probe_egl.remote(fixtures, cpu_frames)
    Path(output).write_text(json.dumps({"backend_diff": diffs}, indent=2))
    print(f"Compared {len(diffs)} matched physics frames across OSMesa and EGL", flush=True)
    if probe_only:
        return
    tasks = []
    for row in collect_variant.starmap([(tag, *args, commit, pin) for args in plan], order_outputs=False):
        tasks.append(row)
        print(json.dumps({k: row[k] for k in ("task", "attempted", "kept", "quota", "stops")}), flush=True)
    tasks.sort(key=lambda row: row["task"])
    families = {}
    counters = ("attempted", "kept", "stops", "failed", "quota", "raw_frames", "raw_idle", "kept_frames", "kept_idle")
    for name in QUOTAS:
        families[name] = {k: sum(r[k] for r in tasks if r["family"] == name) for k in counters}
    totals = {k: sum(r[k] for r in tasks) for k in counters}
    card = dict(tag=tag, schema_version=2, engine_commit=ENGINE, expert_commit=commit, policy_image=pin,
                safety="a4979fc always-on box/J1/J3/tool0; discard all protective stops",
                guard_speed_cap_mps=0.50, transit_dart_fraction=0.03,
                volume=VOLUME, path=str(Path("recorder-v2") / tag), render_backend="egl", backend_diff=diffs,
                resolution=[WIDTH, HEIGHT], image_dtype="uint8", cameras=["wrist", "left", "right"],
                fields=FIELDS, phase_ids=PHASES, world_frame="MuJoCo world; table at z=0; quaternion wxyz",
                seed_range_half_open=[SUITE_START, plan[-1][2]], idle_frame_cap=IDLE_CAP,
                idle_command_rad=IDLE_RAD, instruction_style="official: part kind/relative size, matching seats, then",
                families=families, totals=totals, tasks=tasks)
    card = json.loads(json.dumps(card))
    finish.remote(tag, card)
    Path(output).write_text(json.dumps(card, indent=2))
    print(json.dumps({"families": families, "totals": totals}, indent=2), flush=True)
