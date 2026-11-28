"""Training-only adaptation of an unmodified practice engine checkout."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import (
    FIXTURE_SPEC, SPAWN_REACH, TableTask, TabletopEnv, _load_kit, parse_clutter, seats_for,
)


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
        self.training_profile = training_profile

    @contextmanager
    def _training_options(self):
        profile = self.training_profile
        draw_fixture = variation.draw_fixture

        def checked_draw(ep, selected, shapes, clear_of, tries=60):
            def reachable(pose, part_shapes):
                if not clear_of(pose, part_shapes):
                    return False
                seats = seats_for(self.task.fixture_spec or FIXTURE_SPEC, pose)
                return all(seats[g.seat].xy[0] ** 2 + seats[g.seat].xy[1] ** 2 <= SPAWN_REACH ** 2
                           for g in self.task.goals if g.seat)

            return draw_fixture(ep, selected, shapes, reachable, tries)

        if profile is None:
            yield
        else:
            with patch.object(variation, "PUBLIC", profile), patch.object(variation, "draw_fixture", checked_draw):
                yield

    def reset(self, seed, options=None):
        with self._training_options():
            return super().reset(seed, options)
