"""Replay successful numeric traces and render the pre-action views used to start BC chunks."""
import argparse
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from expert import CAMS, IMG_H, IMG_W, Expert
from rc_engine.schema import JointDelta, encode_policy_images
from rc_engine.tasks import builtin_catalog


def decode(views):
    frames = []
    for name in CAMS:
        image = Image.open(io.BytesIO(base64.b64decode(views[name]))).convert("RGB")
        frames.append(np.asarray(image.resize((IMG_W, IMG_H), Image.BILINEAR)))
    return np.concatenate(frames, axis=2)


def replay(env, data, stride):
    seed = int(data["seed"][0])
    raw = env.reset(seed, {"profile": "public"})
    goal = decode(env.spec.episode_goal.jpeg(90))
    indices = np.arange(0, len(data["acts"]), stride)
    frames = []
    env.render = False
    try:
        for i, row in enumerate(data["submitted_actions"]):
            np.testing.assert_array_equal(Expert.measured(raw), data["pre_state"][i])
            np.testing.assert_array_equal(env.target, data["target_before"][i])
            if i % stride == 0:
                if i == 0:
                    views = raw.images
                else:
                    env.render = True
                    views = env._obs().images
                    env.render = False
                frames.append(decode(encode_policy_images(views, 90)))
            previous = env.target.copy()
            result = env.step(JointDelta(tuple(row[:6]), float(row[6])))
            raw = result.obs
            np.testing.assert_array_equal(Expert.measured(raw), data["post_state"][i])
            np.testing.assert_array_equal(env.target - previous, data["applied_target_delta"][i])
            assert result.success == bool(data["terminal"][i])
        images = np.stack(frames)
        for cam in range(3):
            view = images[..., cam * 3:(cam + 1) * 3]
            assert np.ptp(view[0]) > 0 and np.any(view[1:] != view[:-1])
        return dict(imgs=images, image_indices=indices, episode_goal_imgs=goal[None],
                    goal_eps=np.array([seed]))
    finally:
        env.render = True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("traces", type=Path, nargs="+")
    args = ap.parse_args()
    if args.stride <= 0:
        ap.error("--stride must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    envs = {}
    try:
        for path in args.traces:
            with np.load(path) as file:
                data = dict(file)
            task = str(data["task"][0])
            if not np.all(data["outcome"] == "success"):
                raise ValueError(f"not a successful demonstration: {path}")
            if task not in envs:
                envs[task] = builtin_catalog().make(task)
                envs[task].configure_episode("three_view", 1200, None)
            rendered = replay(envs[task], data, args.stride)
            np.savez(args.out / path.name, **data, **rendered)
            print(path.name, len(data["acts"]), "actions", len(rendered["imgs"]), "images", flush=True)
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
