"""One shard per successful guarded episode, shared by imitation and perception."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from infra.recording_schema import HEIGHT, IDLE_CAP, IDLE_RAD, PHASES, WIDTH
from policy.camera_geometry import project
from policy.skills import EXPERT_CAMERAS as CAMS

def rgb_views(images):
    return np.concatenate([np.asarray(Image.fromarray(images[name]).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
                           for name in CAMS], axis=-1)


def camera_rows(env):
    return np.asarray([np.r_[env.data.cam_xpos[i], env.data.cam_xmat[i], env.model.cam_fovy[i]]
                       for name in CAMS for i in [env.model.camera(name).id]], dtype=np.float32)


def frames(env):
    return np.concatenate([env._grab(env.data, name, (WIDTH, HEIGHT)) for name in CAMS], axis=-1)


def render_state(env, state):
    """Render a captured integration state on a reset probe environment."""
    mujoco.mj_setState(env.model, env.data, np.asarray(state, dtype=np.float64),
                       mujoco.mjtState.mjSTATE_INTEGRATION)
    env._refresh_scene_kinematics()
    return frames(env)


def pose_label(env, name):
    body = env.part_body[name]
    part = env._parts[name].part
    rotation = env.data.xmat[body].reshape(3, 3)
    axis = abs(rotation[2, 0 if part.shape == "bolt" else 2])
    if part.shape == "bolt":
        state = "lying" if axis < 0.25 else "standing" if axis >= 0.95 else "leaning"
    else:
        state = "lying" if axis >= 0.95 else "on_edge" if axis < 0.25 else "leaning"
    return np.r_[env.data.xpos[body], env.data.xquat[body]], state


class IdleGate:
    def __init__(self):
        self.grip = None
        self.phase = None
        self.run = 0

    def step(self, delta, grip, phase):
        idle = self.grip == grip and bool(np.max(np.abs(delta)) <= IDLE_RAD)
        self.run = (self.run + 1 if self.phase == phase else 1) if idle else 0
        self.grip, self.phase = grip, phase
        return idle, self.run <= IDLE_CAP


class Recorder:
    def reset(self):
        self.rows = []
        self.commands = []
        self.gate = IdleGate()
        self.idle_seen = 0

    def capture(self, expert, delta, grip, submitted, target, measured):
        self.commands.append(np.r_[submitted, grip])
        self.action_features = {
            "action.submitted_delta": self.commands[-1],
            "action.commanded_target": np.r_[target, grip],
            "action.clean_delta": np.r_[delta, grip].astype(np.float32),
        }
        phase = expert.phase.split(" ", 1)[0]
        if phase not in PHASES:
            phase = "retreat" if phase == "back" else "hover" if phase == "reorient" else "carry"
        idle, keep = self.gate.step(delta, grip, expert.phase)
        self.idle_seen += idle
        if not keep:
            return
        env = expert.env
        names = tuple(p.name for p in env.task.parts) + env.active_clutter
        parts = [env._parts[name].part for name in names]
        poses, states = zip(*(pose_label(env, name) for name in names), strict=True)
        slots = env._tray_slots()
        fixture = env.fixture_pose
        self.rows.append(dict(
            imgs=rgb_views(expert.raw.images), props=np.r_[expert.raw.joint_pos, expert.raw.gripper].astype(np.float32),
            acts=self.action_features["action.clean_delta"], step=expert.steps,
            chunk_start=not self.rows or expert.steps != self.rows[-1]["step"] + 1, idle=idle,
            part_name=names, part_id=[p.part_id for p in parts], part_clutter=[n in env.active_clutter for n in names],
            part_size_mm=np.asarray([round(1000 * (p.diameter or p.hole)) for p in parts], dtype=np.int16),
            part_pose=np.asarray(poses, dtype=np.float32), part_state=states,
            fixture_pose=np.asarray([fixture.x, fixture.y, fixture.yaw], dtype=np.float32),
            goal_target_pose=np.asarray([np.concatenate(env.seated_pose(g, *slots.get(g.part, (0, 1))))
                                         for g in env.task.goals], dtype=np.float32),
            goal_part=[g.part for g in env.task.goals], active_goal=expert.active_goal,
            phase=PHASES.index(phase), camera=camera_rows(env),
            **self.action_features, **{"action.measured_next": measured},
        ))

    def save(self, path, expert, seed):
        if not expert.success or expert.protective_stop or not self.rows:
            raise ValueError("Only successful, stop-free episodes may be recorded")
        goal = expert.env.spec.episode_goal.frames()
        goal_rgb = rgb_views(goal)
        columns = {key: np.asarray([r[key] for r in self.rows]) for key in self.rows[0]}
        columns.update(goals=goal_rgb[None], goal_eps=np.array([seed]), eps=np.full(len(self.rows), seed),
                       instr=np.full(len(self.rows), expert.instruction))
        columns["replay.submitted_delta"] = np.asarray(self.commands, dtype=np.float64)
        with TemporaryDirectory(prefix=".recording-", dir=path.parent) as directory:
            stage = Path(directory) / path.name
            np.savez_compressed(stage, **columns)
            stage.replace(path)


def overlay(path, row):
    canvas = Image.new("RGB", (WIDTH * len(CAMS), HEIGHT + 17))
    inside_count = 0
    for view, name in enumerate(CAMS):
        offset = view * WIDTH
        img = Image.fromarray(row["imgs"][..., 3 * view:3 * (view + 1)])
        xy, inside = project(row["part_pose"][:, :3], row["camera"][view])
        draw = ImageDraw.Draw(img)
        for label, point, valid in zip(row["part_name"], xy, inside, strict=True):
            if valid:
                x, y = point * [WIDTH, HEIGHT] - 0.5
                inside_count += 1
                draw.line((x - 4, y, x + 4, y), fill="lime", width=1)
                draw.line((x, y - 4, x, y + 4), fill="lime", width=1)
                draw.text((x + 5, y - 9), label, fill="white", stroke_width=1, stroke_fill="black")
        canvas.paste(img, (offset, 0))
        ImageDraw.Draw(canvas).text((offset + 3, HEIGHT + 1), f"{name} · step {row['step']}", fill="white")
    canvas.save(path)
    return inside_count
