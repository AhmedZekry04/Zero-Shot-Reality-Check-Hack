"""Privileged expert driver and demonstration recorder."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import time

import numpy as np
from PIL import Image

from policy.skills import MAXD, SkillController, StepFeedback
from rc_engine.schema import JointDelta
from rc_engine.tasks import builtin_catalog

IMG_W, IMG_H = 96, 54
CAMS = ("wrist", "left", "right")
MAX_STEPS = 900


class EpisodeDone(Exception):
    pass


class ExpertExecutor:
    def __init__(self, driver):
        self.driver = driver
        self.stall_from_q = False

    @property
    def target_q(self):
        return self.driver.env.target.copy()

    @property
    def measured_q(self):
        return np.asarray(self.driver.raw.joint_pos, dtype=float).copy()

    @property
    def steps(self):
        return self.driver.steps

    @property
    def gripper(self):
        return self.driver.raw.gripper

    def send(self, dq, grip, *, noisy=False):
        done = False
        try:
            self.driver.step(dq, grip, noisy=noisy)
        except EpisodeDone:
            done = True
        return StepFeedback(self.measured_q, done=done)


class PrivilegedWorld:
    """World-model adapter over the in-process engine environment."""

    def __init__(self, env):
        self.env = env
        self.model, self.data, self.tip = env.model, env.data, env.tip
        self.seats = env.seats

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def fixture_pose(self):
        value = self.env.fixture_pose
        return value() if callable(value) else value

    def part_pose(self, name):
        return self.env.part_pose(name)

    def bolt_points(self, name):
        return self.env.bolt_points(name)

    def seat_pose(self, goal, slot=0, slots=1):
        return self.env.seated_pose(goal, slot, slots)

    def seated_pose(self, goal, slot=0, slots=1):
        return self.seat_pose(goal, slot, slots)

    def part_geometry(self, name):
        return self.env.task.part(name).part

    def goal_ok(self, goal):
        return self.env._goal_ok(goal)

    def palm(self):
        d = self.env.data
        return d.site_xpos[self.tip].copy(), d.site_xmat[self.tip].reshape(3, 3).copy()


class Expert:
    def __init__(self, task: str, noise: float, record: bool, debug: bool, *,
                 catalog=None, max_steps: int = MAX_STEPS, headless: bool = False,
                 render_width: int | None = None):
        self.env = (builtin_catalog() if catalog is None else catalog).make(task)
        self.env.configure_episode("three_view", 1200, None)
        self.env.render = not headless and render_width is None
        self.render_width = render_width
        self.max_steps = max_steps
        self.noise, self.record, self.debug = noise, record, debug

    def frames(self, images):
        out = []
        for cam in CAMS:
            buf = io.BytesIO()
            Image.fromarray(images[cam]).save(buf, format="JPEG", quality=90)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            out.append(np.asarray(img))
        return np.concatenate(out, axis=2)

    def step(self, dq, grip, noisy):
        raw = self.raw
        if self.record:
            images = raw.images
            if self.render_width:
                width = self.render_width
                self.env.model.vis.quality.shadowsize = 512
                images = {cam.name: self.env._grab(self.env.data, cam.name,
                          (width, round(width * cam.height / cam.width))) for cam in self.env.spec.cameras}
            self.buf_img.append(self.frames(images))
            self.buf_prop.append(np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32))
            self.buf_act.append(np.concatenate([dq, [grip]]).astype(np.float32))
        exe = dq
        if noisy and self.noise > 0:
            exe = np.clip(dq + self.rng.normal(0.0, self.noise, 6) * MAXD, -MAXD, MAXD)
        res = self.env.step(JointDelta(tuple(float(v) for v in exe), float(grip)))
        self.raw, self.steps, self.score = res.obs, self.steps + 1, res.score
        self.q_tgt = self.env.target.copy()
        self.success = bool(res.success)
        if res.done or self.success or self.steps >= self.max_steps:
            raise EpisodeDone

    def run(self, seed):
        env = self.env
        self.rng = np.random.default_rng(seed)
        self.raw = env.reset(seed, {"profile": "public"})
        self.steps, self.success, self.score = 0, False, 0.0
        self.buf_img, self.buf_prop, self.buf_act = [], [], []
        self.world = PrivilegedWorld(env)
        self.executor = ExpertExecutor(self)
        self.q_tgt = env.target.copy()
        self.instruction = env.spec.instruction or ""
        self.skills = SkillController(self.world, self.executor, debug=self.debug)
        self.pad_tip = self.skills.pad_tip
        self.c_loc = self.skills.c_loc
        for _ in self.skills.execute():
            pass
        return "success" if self.success else "fail"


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
    ap.add_argument("--render-width", type=int, choices=(192, 320, 640))
    a = ap.parse_args()
    if a.render_width and (not a.out or a.keep != "success"):
        ap.error("--render-width requires --out and --keep success")
    catalog = builtin_catalog()
    if a.task_packs:
        from rc_engine.packs import load_packs

        load_packs(a.task_packs, catalog)
    ex = Expert(a.task, a.noise, record=bool(a.out), debug=a.debug, catalog=catalog,
                max_steps=a.max_steps, headless=not a.out, render_width=a.render_width)
    imgs, props, acts, eps, instr, goals, goal_eps = [], [], [], [], [], [], []
    stats: dict[str, int] = {}
    t0 = time.time()
    part, total = 0, 0

    def flush():
        nonlocal part, total
        if not (a.out and acts):
            return
        stem = a.out[:-4] if a.out.endswith(".npz") else a.out
        goal_data = dict(goals=np.stack(goals), goal_eps=np.array(goal_eps)) if a.goal_views else {}
        np.savez(f"{stem}_part{part:02d}.npz", imgs=np.stack(imgs), props=np.stack(props), acts=np.stack(acts),
                 eps=np.array(eps), instr=np.array(instr), **goal_data)
        total += len(acts)
        part += 1
        for buf in (imgs, props, acts, eps, instr, goals, goal_eps):
            buf.clear()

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
        stats[result] = stats.get(result, 0) + 1
        met = getattr(ex.env.last_eval, "counted", "?") if ex.env.last_eval is not None else "?"
        print(f"{a.task} seed {seed:4d} {result:7s} steps {ex.steps:4d} score {ex.score:6.2f} met {met} | {ex.instruction}",
              flush=True)
        partial = isinstance(met, int) and met > 0
        if a.out and (result == "success" or (a.keep == "all" and partial)) and ex.buf_act:
            k = seed
            imgs += ex.buf_img
            props += ex.buf_prop
            acts += ex.buf_act
            eps += [k] * len(ex.buf_act)
            instr += [ex.instruction] * len(ex.buf_act)
            if a.goal_views:
                goals.append(ex.frames(ex.env.spec.episode_goal.frames()))
                goal_eps.append(k)
            if len(set(eps)) >= 10:
                flush()
    flush()
    print(f"{a.task}: {stats} | samples {total} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
