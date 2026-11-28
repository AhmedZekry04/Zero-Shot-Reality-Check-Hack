"""Measure visible part area at reset and expert closure without exposing segmentation to a policy."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from rc_engine.tasks import builtin_catalog

from tools.independent_bc.replay import dispatch, read_trace, verify_engine


def visible_pixels(env):
    goal, = env.task.goals
    ids = np.flatnonzero(env.model.geom_bodyid == env.part_body[goal.part])
    counts = {}
    for cam in env.spec.cameras:
        renderer = env._renderer(cam.width, cam.height)
        renderer.enable_segmentation_rendering()
        try:
            labels = env._grab(env.data, cam.name, (cam.width, cam.height))
            mask = (labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(labels[..., 0], ids)
            counts[cam.name] = int(mask.sum())
        finally:
            renderer.disable_segmentation_rendering()
    return counts


def inspect(path):
    d = read_trace(path)
    seed = int(d["seed"][0])
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = False
    try:
        env.reset(seed, {"profile": "public"})
        initial = visible_pixels(env)
        for i, cmd in enumerate(d["submitted_actions"]):
            if cmd[6] < .5:
                return dict(seed=seed, kind=d["object_kind"].item(), initial=initial, close_tick=i,
                            before_close=visible_pixels(env))
            _, clipped = dispatch(env, cmd[:6], cmd[6])
            if clipped or env.state_hash() != d["state_hash"][i]:
                raise ValueError(f"{path}: exact approach diverged at {i}")
        return dict(seed=seed, kind=d["object_kind"].item(), initial=initial, close_tick=None, before_close=None)
    finally:
        env.close()


if __name__ == "__main__":
    verify_engine()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, nargs="+")
    for path in p.parse_args().trace:
        print(json.dumps(inspect(path)), flush=True)
