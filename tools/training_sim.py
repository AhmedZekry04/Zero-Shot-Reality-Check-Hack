"""Training-only adaptation of an unmodified practice engine checkout."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from rc_engine.arm_limits import JOINT_RANGES, plane_violation
from rc_engine.embodiment import HOME_Q, TOOL_MOUNT_YAW
from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import (
    FIXTURE_SPEC, GOAL_ARM_Q, SPAWN_REACH, SPAWN_X, SPAWN_Y, TableTask, TabletopEnv,
    _load_kit, parse_clutter, seats_for,
)
import rc_engine.arm_limits as arm_limits
import rc_engine.tasks.tabletop as tabletop


class RejectedLayout(Exception):
    pass


def engine_revision():
    if not (np.array_equal(GOAL_ARM_Q, HOME_Q) and TOOL_MOUNT_YAW == 7 * np.pi / 8
            and SPAWN_X[1] <= 0.95 and SPAWN_Y[0] >= -0.60):
        raise RuntimeError("use practice pack a4979fc or 60b22ac with HOME goal views and the narrowed spawn area")
    digest = sha256()
    for module in (arm_limits, tabletop):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def load_tasks(path, distractors=None):
    doc = json.loads(Path(path).read_text())
    tasks = [TableTask.from_pack(entry, Path(path).parent) for entry in doc["tasks"]]
    if any(task.visibility != "public" for task in tasks):
        raise ValueError("training tasks must have public visibility")
    by_id = {task.task_id: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("duplicate training task ID")
    if distractors is None:
        return by_id
    kit = _load_kit(Path(distractors))
    if any(part.shape not in ("nut", "washer") for part in kit.values()):
        raise ValueError("distractors must be nuts or washers")
    for name, task in by_id.items():
        goal_shapes = {tp.part.shape for tp in task.parts}
        entries = [{"part": key} for key, part in kit.items() if part.shape not in goal_shapes]
        clutter = task.clutter
        for start in range(0, len(entries), 4):
            clutter += parse_clutter(entries[start:start + 4], kit, start=len(clutter))
        by_id[name] = replace(task, clutter=clutter)
    return by_id


def load_profile(path):
    if path is None:
        return None
    path = Path(path)
    doc = json.loads(path.read_text())
    fixture = doc.get("fixture_pose", {})
    xy = float(fixture.get("xy_m", 0))
    if not 0 <= xy <= 0.08:
        raise ValueError("training fixture xy_m must be within [0, 0.08]")
    checked = {**doc, "fixture_pose": {**fixture, "xy_m": min(xy, 0.06)}}
    return replace(variation.Profile.from_json(checked, path.parent), fixture_xy_m=xy)


class TrainingEnv(TabletopEnv):
    def __init__(self, task, training_profile):
        super().__init__(task)
        self.enforce_safety_stop = False
        self.training_profile = training_profile
        self._reach_model = None

    def _reachable(self, point):
        m = self.model
        if m is not self._reach_model:
            self._reach_model = m
            self._reach_data = mujoco.MjData(m)
            self._reach_jac = np.zeros((3, m.nv))
        d, jac = self._reach_data, self._reach_jac
        lo, hi = self.ctrl_range[:6].T.copy()
        for joint, (minimum, maximum) in JOINT_RANGES.values():
            lo[joint] = max(lo[joint], minimum)
            hi[joint] = min(hi[joint], maximum)
        d.qpos[:6] = HOME_Q
        for _ in range(60):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = point - d.site_xpos[self.tip]
            if np.linalg.norm(err) < 0.008:
                return self._approach_in_box(d.qpos[:6].copy())
            mujoco.mj_jacSite(m, d, jac, None, self.tip)
            j = jac[:, :6]
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-3 * np.eye(3), err)
            d.qpos[:6] = np.clip(d.qpos[:6] + np.clip(dq, -0.15, 0.15), lo, hi)
        return False

    def _approach_in_box(self, target):
        d = self._reach_data
        segments = max(1, int(np.ceil(np.max(np.abs(target - HOME_Q)) / 0.02)))
        for fraction in np.linspace(0, 1, segments + 1):
            d.qpos[:6] = HOME_Q + fraction * (target - HOME_Q)
            mujoco.mj_kinematics(self.model, d)
            if plane_violation(self._box.points(d)) is not None:
                return False
        return True

    def _reachable_seats(self, pose):
        seats = seats_for(self.task.fixture_spec or FIXTURE_SPEC, pose)
        return all(np.hypot(*seats[g.seat].xy) <= SPAWN_REACH
                   and self._reachable(np.r_[seats[g.seat].xy, seats[g.seat].top_z + 0.09])
                   for g in self.task.goals if g.seat)

    @contextmanager
    def _training_options(self):
        profile = self.training_profile
        draw_fixture = variation.draw_fixture

        def checked_draw(ep, selected, shapes, clear_of, tries=60):
            def reachable(pose, part_shapes):
                if not clear_of(pose, part_shapes):
                    return False
                return self._reachable_seats(pose)

            return draw_fixture(ep, selected, shapes, reachable, tries)

        if profile is None:
            yield
        else:
            with patch.object(variation, "PUBLIC", profile), patch.object(variation, "draw_fixture", checked_draw):
                yield

    def reset(self, seed, options=None):
        with self._training_options():
            return super().reset(seed, options)

    def _draw_episode(self, seed, profile_name, room=None):
        ep, layout = super()._draw_episode(seed, profile_name, room)
        if self.training_profile is not None:
            if not self._reachable_seats(ep.fixture):
                raise RejectedLayout("no reachable fixture pose")
            for name, start in layout.items():
                if any(not (SPAWN_X[0] + r <= p[0] <= SPAWN_X[1] - r
                            and SPAWN_Y[0] + r <= p[1] <= SPAWN_Y[1] - r
                            and np.hypot(*p) <= SPAWN_REACH - r)
                       for a, b, r in start.shape(self._parts[name].part).caps for p in (a, b)):
                    raise RejectedLayout(f"{name} outline is outside the spawn area")
                if not self._reachable(start.pos + [0, 0, 0.06]):
                    raise RejectedLayout(f"{name} has no reachable approach")
        return ep, layout
