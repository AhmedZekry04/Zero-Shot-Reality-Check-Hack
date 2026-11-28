"""Privileged scripted expert + demonstration recorder (runs in-process in the public engine).

Reads ground-truth part poses from the simulator, plans top-down grasps with damped-least-squares IK on the
palm site, and records exactly what the judged policy sees (three JPEG'd camera frames, downscaled),
proprio, the instruction, and the expert's clean joint-delta labels. With --noise, executed actions are
perturbed (DART-style) while labels stay clean, so the learned policy sees recovery behaviour.

Run inside the engine image (rc-engine:dev), which has rc_engine at /app:

    docker run --rm --gpus all -e MUJOCO_GL=egl -e PYTHONPATH=/app:/submission -v $REPO:/submission:ro -v $WORK:/work \
      --entrypoint python rc-engine:dev -m tools.expert --task bolt_to_tray --seeds 100-399 --out /work/x.npz

Not part of the policy: judging never imports this file.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from rc_engine.tasks import builtin_catalog

from policy.skills import EXPERT_CAMERAS as CAMS, EpisodeDone, Expert

MAX_STEPS = 900


def parse_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--out", default="")
    ap.add_argument("--noise", type=float, default=0.0, help="executed-action noise, fraction of the joint step limit")
    ap.add_argument("--keep", default="success", choices=["success", "all"], help="which episodes to save")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--goal-views", action="store_true", help="record one goal-image triplet per retained episode")
    ap.add_argument("--task-packs", type=Path)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--render-width", type=int, choices=(192, 224, 320, 640))
    ap.add_argument("--square-frames", type=int, choices=(224,), default=0)
    ap.add_argument("--safe-motion", action="store_true")
    a = ap.parse_args()
    if a.render_width and (not a.out or a.keep != "success"):
        ap.error("--render-width requires --out and --keep success")
    catalog = builtin_catalog()
    if a.task_packs:
        from rc_engine.packs import load_packs

        load_packs(a.task_packs, catalog)
    ex = Expert(a.task, a.noise, record=bool(a.out), debug=a.debug, catalog=catalog,
                max_steps=a.max_steps, headless=not a.out, render_width=a.render_width, square_frames=a.square_frames,
                safe_motion=a.safe_motion, audit_trace=bool(a.out))
    imgs, props, acts, eps, instr, goals, goal_eps = [], [], [], [], [], [], []
    audit_rows = {}
    stats: dict[str, int] = {}
    t0 = time.time()
    part, total = 0, 0

    def flush():
        """Write the buffered episodes as OUT_partNN.npz and free them (keeps memory bounded)."""
        nonlocal part, total
        if not (a.out and acts):
            return
        stem = a.out[:-4] if a.out.endswith(".npz") else a.out
        goal_data = dict(goals=np.stack(goals), goal_eps=np.array(goal_eps)) if a.goal_views else {}
        np.savez(f"{stem}_part{part:02d}.npz", imgs=np.stack(imgs), props=np.stack(props), acts=np.stack(acts),
                 eps=np.array(eps), instr=np.array(instr), **goal_data,
                 **{key: np.concatenate(rows) for key, rows in audit_rows.items()})
        total += len(acts)
        part += 1
        for buf in (imgs, props, acts, eps, instr, goals, goal_eps):
            buf.clear()
        audit_rows.clear()

    for seed in parse_range(a.seeds):
        if a.render_width:
            ex.record = False
            result = ex.run(seed)
            if result == "success":
                ex.record = True
                if ex.run(seed) != result:
                    raise RuntimeError(f"rendered replay diverged for {a.task} seed {seed}")
        else:
            result = ex.run(seed)
        if ex.protective_stop:
            result = "stop"
        stats[result] = stats.get(result, 0) + 1
        met = getattr(ex.env.last_eval, "counted", "?") if ex.env.last_eval is not None else "?"
        print(f"{a.task} seed {seed:4d} {result:7s} steps {ex.steps:4d} score {ex.score:6.2f} met {met} | {ex.instruction}",
              flush=True)
        partial = isinstance(met, int) and met > 0
        if a.out and (result == "success" or (a.keep == "all" and partial)) and ex.trace:
            k = seed
            n = len(ex.trace)
            imgs += ex.buf_img[:n]
            props += ex.buf_prop[:n]
            acts += ex.buf_act[:n]
            eps += [k] * n
            instr += [ex.instruction] * n
            for key, values in ex.episode_data(include_images=False).items():
                if key not in {"imgs", "props", "acts", "eps", "instr"}:
                    audit_rows.setdefault(key, []).append(values)
            if a.goal_views:
                goals.append(ex.frames(ex.env.spec.episode_goal.frames()))
                goal_eps.append(k)
            if len(set(eps)) >= 10:
                flush()
    flush()
    print(f"{a.task}: {stats} | samples {total} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
