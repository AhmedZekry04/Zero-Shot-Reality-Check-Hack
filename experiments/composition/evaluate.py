"""Offline, in-process rollouts in the judged image; instrumentation never feeds labels to the policy."""
import ast
import contextlib
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import quantiles
import sys
import tempfile
import time

import modal

ROOT = Path(__file__).resolve().parents[2]
ENGINE = Path(os.environ.get("RC_ENGINE_DIR", "/opt/rc-eval"))
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
ENGINE_DIGEST = "bfeef89401fda4e71255c93f2afa7acec1d09555916222b29a932cd1c7744d66"
SAFETY = os.environ.get("RC_SAFETY_STOP", "enforce")
if SAFETY not in ("enforce", "measure"):
    raise ValueError("unknown safety mode")
image = (modal.Image.from_registry(IMAGE).dockerfile_commands("ENTRYPOINT []")
         .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "1", "RC_SAFETY_STOP": SAFETY, "RC_RENDER_OFFSAMPLES": "0",
               "PYTHONPATH": "/submission:/opt/rc-eval", "RC_WEIGHTS_DIR": "/artifacts/v171/pure/weights"})
         .add_local_dir(ENGINE / "rc_engine", "/opt/rc-eval/rc_engine", ignore=["**/__pycache__"])
         .add_local_dir(ROOT, "/submission", ignore=[".git", "runs", "**/__pycache__", "weights"]))
BASE = "173c50aea1f9561dd56285744c78b309537f8bb7"
WORKERS = int(os.environ.get("RC_WORKERS", "12"))
if not 1 <= WORKERS <= 12:
    raise ValueError("RC_WORKERS must be 1–12")
app = modal.App(os.environ.get("RC_APP", "devin-v221-composition"), image=image)
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@lru_cache
def verify(assembly_file, weights, learned):
    def digest(p):
        return hashlib.sha256(p.read_bytes()).digest()
    import rc_engine
    engine = Path(rc_engine.__file__).parent
    tree = hashlib.sha256()
    for p in sorted(engine.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            tree.update(p.relative_to(engine).as_posix().encode() + b"\0" + digest(p))
    if tree.hexdigest() != ENGINE_DIGEST:
        raise ValueError("not the pinned engine and assets")
    if digest(Path(assembly_file)).hex() != "8f20b2d77fdd968ee20f1fd235d849c5e7a683c7a92f73347cc3462bae492af2":
        raise ValueError("not the pinned v22.1 controller with the plan hook")
    root = Path(weights)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.relative_to(root).parts[0] != "grounding":
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + digest(p))
    if h.hexdigest() != "c03a820a26d95315fb10d0e17bfe7b0d1c22a3df39c2b3e4c43fc25aa2c5d359":
        raise ValueError("not the common baseline snapshot")
    if learned and digest(root/"grounding/source.safetensors").hex() != "99a6256ac04d226bc259693f516b2b75954ca17d8af3554b99716522ce6fd17c":
        raise ValueError("not the frozen selector")


@app.function(gpu="L40S", volumes={"/artifacts": artifacts}, max_containers=WORKERS, scaledown_window=3,
              timeout=240, retries=0)
def rollout(task, seed, arm):
    from dataclasses import asdict
    import torch
    from rc_engine.episode import EpisodeManager
    from rc_engine.arm_limits import safety_stop_mode
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    from experiments.composition.suite import pack
    from policy import assembly
    from unittest.mock import patch

    assert arm in ("pure", "rule", "learned", "diagnostic", "aligned")
    if arm == "aligned" and safety_stop_mode() != "enforce":
        raise ValueError("alignment gate requires strict force stops")
    catalog = builtin_catalog()
    with tempfile.TemporaryDirectory() as d:
        Path(d, "suite.json").write_text(json.dumps(pack()))
        load_packs(d, catalog)
    env = catalog.make(task)
    mgr = EpisodeManager({task: env}, jpeg_quality=90)
    ret = mgr.reset({"task_id": task, "seed": seed, "max_steps": 1200})
    initial_state = env.state_hash()
    eid = ret["episode_id"]
    from policy import grounded
    cls = {"pure": assembly.Policy, "aligned": assembly.Policy, "diagnostic": grounded.RulePolicy, "rule": grounded.RulePolicy,
           "learned": grounded.Policy}[arm]
    os.environ["RC_WEIGHTS_DIR"] = "/artifacts/" + ("v20/grounded-a/weights" if arm == "learned" else "v171/pure/weights")
    verify(assembly.__file__, os.environ["RC_WEIGHTS_DIR"], arm == "learned")
    p = cls()
    planner_cls = assembly.AssemblyPlanner if arm in ("pure", "aligned") else grounded.GroundedPlanner
    parse = assembly.AssemblyPlanner._plan if arm == "diagnostic" else planner_cls._plan
    log, parses, checks = io.StringIO(), [], []
    def observed_parse(planner, text, current, seats, *args, **kwargs):
        steps = parse(planner, text, current, seats, *args, **kwargs)
        row = {"inventory": [asdict(o) for o in current], "steps": [asdict(s) for s in steps]}
        if arm == "diagnostic":
            row["source"] = {o.part_id: planner.source(o) for o in current if o.kind in ("bolt", "nut", "washer")}
        parses.append(row)
        return steps
    who = {tp.name: tp.part.part_id for tp in env.task.parts}
    expected = [(who[g.part], g.seat or who[g.on], g.pose or "") for g in env.task.goals]
    def observe_check(fn):
        def checked(planner, obs, step, center, fixture):
            target = next((g for g in env.task.goals if who[g.part] == step.part_id), None)
            res = fn(planner, obs, step, center, fixture)
            checks.append(dict(step=env.step_count, part=step.part_id, seat=step.target_seat_id,
                               reported_miss=res is not None, pose_ok=bool(env._goal_ok(target)) if target else None))
            return res
        return checked
    dt = 0.
    calls = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(log))
        if arm == "aligned":
            stack.enter_context(patch.object(assembly, "TRAY_ALIGN", True))
        stack.enter_context(patch.object(planner_cls, "_plan", observed_parse))
        stack.enter_context(patch.object(assembly.AssemblyPlanner, "_missed_placement",
                                         observe_check(assembly.AssemblyPlanner._missed_placement)))
        p.load()
        if not assembly.PERC or not assembly.PERC_HELD or "model unavailable" in log.getvalue():
            raise RuntimeError("unexpected perception fallback")
        while not ret.get("done") and dt < 90:
            obs = ret["observation"]
            t = time.perf_counter()
            act = p.act(dict(obs, step=env.step_count, episode_id=eid))
            calls.append(time.perf_counter() - t)
            dt += calls[-1]
            if dt < 90:
                ret = mgr.step({"action": act, "episode_id": eid, "step": env.step_count})
    if "model unavailable" in log.getvalue():
        raise RuntimeError("unexpected perception fallback during rollout")
    end = ("act_budget" if dt >= 90 else "success" if ret["success"] else "protective_stop"
           if ret["info"].get("protective_stop") else "step_limit")
    lines = [line for line in log.getvalue().splitlines() if line.startswith("[zs] seen=") and " plan=" in line]
    planned = ast.literal_eval(lines[-1].split(" plan=", 1)[1]) if lines else []
    return dict(base=BASE, task=task, seed=seed, arm=arm, gpu=torch.cuda.get_device_name(0), max_steps=1200,
                engine=ENGINE_DIGEST, image=IMAGE, safety=safety_stop_mode(), initial_state=initial_state,
                peaks=ret.get("info", {}).get("safety_peaks"),
                call_p95_ms=1000 * (quantiles(calls, n=100, method="inclusive")[94] if len(calls)>1 else calls[0]),
                expected=expected, planned=planned, ordered=env.task.ordered, instruction=obs["instruction"],
                success=end=="success", score=ret.get("score", 0.), quality=ret.get("quality", 0.),
                act_s=round(dt, 3), steps=env.step_count, end=end, checks=checks, parses=parses,
                stop_detail=ret.get("info", {}).get("protective_stop"),
                log=[line for line in log.getvalue().splitlines() if "step_failed=" in line or "hold=" in line])


@app.local_entrypoint()
def main(split: str, out: str, seeds: int = 4, arms: str = "pure", start: int = 22400):
    from experiments.composition.suite import DISCOVERY, GATE, CONTROLS, CONFIRM, ALIGN_GATE
    from itertools import product
    if modal.Workspace.from_context().hydrate().name != "ahmedzekry04":
        raise ValueError("incorrect workspace")
    sets = {"discovery": list(DISCOVERY), "gate": list(GATE) + list(CONTROLS), "confirm": list(CONFIRM),
            "transfer": [*GATE, *CONTROLS, *CONFIRM], "alignment": list(ALIGN_GATE)}
    jobs = list(product(sets[split], range(start, start + seeds), arms.split(",")))
    if Path(out).exists():
        raise ValueError("use new output")
    rollout.autoscaler.update(min_containers=min(WORKERS, len(jobs)), max_containers=WORKERS)
    with open(out, "x") as f:
        for row in rollout.starmap(jobs, order_outputs=False):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row["task"], row["seed"], row["arm"], row["end"], flush=True)
