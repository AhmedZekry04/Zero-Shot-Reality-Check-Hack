"""Run the pinned team HTTP evaluator on isolated personal Modal workers."""

import functools
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import monotonic

import modal

STAGE = Path(os.environ.get("DEMI_V223_STAGE", Path(tempfile.gettempdir()) / "demi-v223-person-b"))
PAYLOAD = STAGE / "payload"
REMOTE_ROOT = "/opt/demi-v223"
REMOTE = Path(REMOTE_ROOT)
WEIGHTS = "/opt/rc-weights"
GPU = os.environ.get("DEMI_V223_GPU", "H100")
GPU_NAMES = {"H100": "NVIDIA H100 80GB HBM3", "L40S": "NVIDIA L40S", "L4": "NVIDIA L4"}
ARMS = {
    "A": {},
    "C": {"ZS_STAND_SLOW": "1"},
    "D": {"ZS_PERC_HELD_SETTLE": "6"},
}
COMMON = {"ZS_CONTACT_SLOW": "1", "ZS_SEGMENT_STRAIGHTEN": "1"}
PRIORITY_TASKS = ("mock_bolt_standing_tray", "bolt_and_nut_to_fixture", "bolt_to_tray")

runtime = None
if modal.is_local():
    if GPU not in GPU_NAMES:
        raise ValueError(f"Unrecognised evaluation GPU {GPU}")
    provenance = json.loads((PAYLOAD / "provenance.json").read_text(encoding="utf-8"))
    model, revision = provenance["model_repository"], provenance["model_revision"]
    runtime = (
        modal.Image.from_registry(provenance["image"])
        .dockerfile_commands("ENTRYPOINT []")
        .env({
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "MUJOCO_GL": "egl",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "RC_WEIGHTS_DIR": WEIGHTS,
        })
        .run_commands(
            f'''HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; snapshot_download('{model}', revision='{revision}', token=False, local_dir='{WEIGHTS}', allow_patterns=['*.json', '*.safetensors'])"'''
        )
        .env({
            "PYTHONPATH": f"{REMOTE_ROOT}/team:{REMOTE_ROOT}/bundle",
            "RC_SAFETY_STOP": "measure",
        })
        .add_local_dir(PAYLOAD, REMOTE_ROOT)
    )

app = modal.App("demi-independent-v223-person-b", image=runtime)


@functools.lru_cache(maxsize=1)
def renderer_metadata():
    probe = """import json
from mujoco import egl
from OpenGL import GL
c = egl.GLContext(1, 1)
try:
    c.make_current()
    print(json.dumps({key: GL.glGetString(attr).decode() for key, attr in {
        'vendor': GL.GL_VENDOR, 'renderer': GL.GL_RENDERER, 'version': GL.GL_VERSION,
    }.items()}))
finally:
    c.free()
"""
    raw = subprocess.check_output([sys.executable, "-c", probe], text=True, timeout=30)
    device = json.loads(raw.strip().splitlines()[-1])
    if "NVIDIA" not in device["vendor"]:
        raise RuntimeError(f"The EGL renderer is not an NVIDIA GPU: {device}")
    return device


def runtime_metadata(log, expected_gpu):
    config = None
    devices = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("DEMI_V223_CONFIG "):
            config = json.loads(line.split(" ", 1)[1])
        elif line.startswith("DEMI_V223_DEVICES "):
            devices.append(json.loads(line.split(" ", 1)[1]))
    if config is None or not devices:
        raise RuntimeError("Missing verification from the policy process")
    if config["gpu_name"] != expected_gpu:
        raise RuntimeError(f"Expected {expected_gpu}, observed {config['gpu_name']}")
    if not config["bf16_supported"]:
        raise RuntimeError("Assigned GPU must support the common BF16 autocast configuration")
    if any(model["fp32_fallback"] is True for state in devices for model in state.values()):
        raise RuntimeError(f"An inference tower fell back from BF16: {devices}")
    return {
        "effective_policy_config": config,
        "observed_model_devices": devices,
        "renderer": renderer_metadata(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("torch", "torchvision", "mujoco", "numpy", "scipy", "pillow", "safetensors")
        },
        "python": sys.version.split()[0],
    }


@app.function(gpu=GPU, cpu=4, memory=8192, timeout=1500, block_network=True, max_containers=16)
def evaluate_block(task, group, arm, seeds, expected_gpu):
    from infra import eval as team

    provenance = json.loads((REMOTE / "provenance.json").read_text(encoding="utf-8"))
    root = Path("/scratch")
    root.mkdir(exist_ok=True)
    log = Path(tempfile.mkdtemp(prefix=f"v223-{arm}-{task}-", dir=root))
    engine_log = log / "engine.log"
    policy_log = log / f"{task}.policy.log"
    engine = None
    started = monotonic()
    original_env = team.policy_env
    result = {"arm": arm, "task": task, "task_group": group, "seeds": seeds}

    def policy_env(*args):
        return {
            **original_env(*args), **COMMON, **ARMS[arm],
            "DEMI_V223_ASSEMBLY_SHA256": provenance["assembly_py_sha256"],
        }

    team.policy_env = policy_env
    try:
        if os.environ.get("RC_SAFETY_STOP") != "measure" or os.environ.get("MUJOCO_GL") != "egl":
            raise RuntimeError("Expected measure-only additional thresholds and EGL rendering")
        renderer_metadata()
        with engine_log.open("w", encoding="utf-8") as stream:
            engine = subprocess.Popen(
                [sys.executable, "-m", "rc_engine", "--host", "127.0.0.1", "--tasks", task,
                 "--task-packs", str(REMOTE / "team" / "infra" / "mock_tasks")],
                cwd=REMOTE / "submission", stdout=stream, stderr=subprocess.STDOUT,
            )
            report = team.evaluate(
                "http://127.0.0.1:8090", REMOTE / "submission", Path(WEIGHTS),
                [task], seeds, log, 1200,
            )
        result.update(
            runtime=runtime_metadata(policy_log, expected_gpu),
            engine=report["engine"],
            act=report["act"],
            startup=report["startup"],
            failures=report["failures"],
            episodes=[
                {**episode, "task": task, "task_group": group, "arm": arm}
                for episode in report["episodes"]
            ],
        )
        if len(result["episodes"]) != len(seeds):
            raise RuntimeError(f"Missing episodes for {task} {arm} {seeds}")
    except Exception as exc:
        result.update(
            error=f"{type(exc).__name__}: {exc}",
            engine_log_tail=engine_log.read_text(encoding="utf-8", errors="replace")[-2600:]
            if engine_log.exists() else "",
            policy_log_tail=policy_log.read_text(encoding="utf-8", errors="replace")[-2600:]
            if policy_log.exists() else "",
            episodes=[
                {"arm": arm, "task": task, "task_group": group, "seed": seed,
                 "error": f"{type(exc).__name__}: {exc}", "end_reason": "infra_error"}
                for seed in seeds
            ],
        )
    finally:
        team.policy_env = original_env
        if engine is not None:
            team.stop(engine)
        result["wall_s"] = round(monotonic() - started, 3)
    return result


def atomically_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


@app.local_entrypoint()
def main(out: str, phase: str = "screen", candidate: str = "", batch: int = 4):
    if os.environ.get("MODAL_PROFILE") != "oparaugunna" or any(
        os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
    ):
        raise RuntimeError("Use the verified oparaugunna profile with token overrides cleared")
    if not 1 <= batch <= 8:
        raise ValueError("Use a seed batch between 1 and 8")
    if phase == "screen":
        seeds, arms = range(9000, 9008), ["A", "C", "D"]
    elif phase == "confirmation" and candidate in {"C", "D"}:
        seeds, arms = range(9100, 9116), ["A", candidate]
    else:
        raise ValueError("Select screen or confirmation with candidate C or D")
    path = Path(out).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        **provenance,
        "workspace": "oparaugunna",
        "gpu_request": GPU,
        "expected_gpu_name": GPU_NAMES[GPU],
        "gpu_fallback_reason": "Prior oparaugunna L4 jobs waited for capacity; H100 supplied all comparison arms."
        if GPU == "H100" else "See runtime blocks.",
        "precision": "Scene pose model CUDA float32; inventory and held towers CUDA BF16 autocast with float32 parameters.",
        "common_policy_environment": COMMON,
        "arms": {name: {**COMMON, **options} for name, options in ARMS.items()},
        "settling_at_20_hz": {
            "A": {"held_steps": 3, "j45_extra_steps": 4, "initial_steps": 7, "post_straightening_steps": 3},
            "C": {"held_steps": 3, "j45_extra_steps": 4, "initial_steps": 7, "post_straightening_steps": 3},
            "D": {"held_steps": 6, "j45_extra_steps": 4, "initial_steps": 10, "post_straightening_steps": 6},
            "note": "The extra four apply only at the fast J4/J5 cap. The standing slow wrapper sets that cap to zero when active.",
        },
        "engine_settings": {"variation": "public", "safety_stop": "measure", "max_steps": 1200,
                            "act_budget_s": 90, "step_s": 0.05, "renderer": "egl"},
        "planned_seeds": {"screen": list(range(9000, 9008)), "confirmation": list(range(9100, 9116))},
        "modal_client": importlib.metadata.version("modal"),
    }
    if path.is_file():
        output = json.loads(path.read_text(encoding="utf-8"))
        if output["metadata"] != metadata:
            raise RuntimeError("Existing results have different versions, settings, tasks, or GPU")
    else:
        output = {"metadata": metadata, "screen": [], "confirmation": [], "selection": {}, "runtime_blocks": []}
    if phase == "confirmation":
        if output["selection"].get("candidate") != candidate:
            raise RuntimeError("Record this candidate selection before starting the reserved seeds")
    completed = {
        (row["task"], row["arm"], row["seed"])
        for row in output[phase] if not row.get("error") and row.get("failure_code") != "infra_error"
    }
    tasks = {task: group for group, names in provenance["task_groups"].items() for task in names}
    priority = PRIORITY_TASKS
    if phase == "confirmation" and candidate == "D":
        priority = ("mock_m24_hole_decoy", "bolt_and_nut_to_fixture", "mock_bolt_on_washer")
    order = list(priority) + [task for task in tasks if task not in priority]
    requests = []
    for first in range(seeds.start, seeds.stop, batch):
        for task in order:
            for arm in arms:
                missing = [seed for seed in range(first, min(first + batch, seeds.stop))
                           if (task, arm, seed) not in completed]
                if missing:
                    requests.append((task, tasks[task], arm, missing, GPU_NAMES[GPU]))
    print(f"{phase}: {len(requests)} worker groups, {sum(len(r[3]) for r in requests)} remaining episodes")
    atomically_write(path, output)
    for block in evaluate_block.starmap(requests, order_outputs=False):
        episodes = block.pop("episodes")
        replaced = {(ep["task"], ep["arm"], ep["seed"]) for ep in episodes}
        output[phase] = [
            row for row in output[phase] if (row["task"], row["arm"], row["seed"]) not in replaced
        ] + episodes
        output["runtime_blocks"].append({"phase": phase, **block})
        atomically_write(path, output)
        if block.get("error"):
            raise RuntimeError(f"{block['arm']} {block['task']} {block['seeds']}: {block['error']}")
        scores = [ep["score"] for ep in episodes if ep["score"] is not None]
        average = round(sum(scores) / len(scores), 3) if scores else None
        print(f"{block['arm']} {block['task']} {block['seeds']} "
              f"completed {sum(ep['success'] for ep in episodes)}/{len(episodes)} "
              f"mean={average} GPU={block['runtime']['effective_policy_config']['gpu_name']} "
              f"wall={block['wall_s']}s", flush=True)
