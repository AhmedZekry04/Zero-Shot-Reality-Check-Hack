"""Reconstruct policy-input pixels and diagnostic poses on a hash-verified tray trajectory."""
import argparse
import base64
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from rc_engine.schema import encode_policy_images
from rc_engine.tasks import builtin_catalog

from policy.net import CAMS, IMG_H, IMG_W
from tools.independent_bc.replay import dispatch, poses, read_trace, state, verify_engine


def policy_pixels(frames, size=(IMG_W, IMG_H)):
    encoded = encode_policy_images(frames, 90)
    cams = [np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded[cam]))).convert("RGB")
                       .resize(size, Image.Resampling.BILINEAR)) for cam in CAMS]
    return np.concatenate(cams, axis=2)


def save_input(dest, images, geometry, d):
    command = d["acts"] if bool(d.get("serving_guard", False)) else d["submitted_actions"]
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "prepared.npz"
        np.savez_compressed(staged, imgs=images, poses=geometry, states=d["pre_state"], eps=d["seed"],
                            instr=d["instr"], command=command, measured=d["measured_joint_delta"],
                            command_space="before_serving_guard" if bool(d.get("serving_guard", False)) else "submitted")
        dest.hardlink_to(staged)


def prepare(path, dest):
    if dest.exists():
        raise FileExistsError(f"prepared archive would overwrite {dest}")
    verify_engine()
    d = read_trace(path)
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = True
    images, geometry = [], []
    try:
        raw = env.reset(int(d["seed"][0]), {"profile": "public"})
        for i, command in enumerate(d["submitted_actions"]):
            np.testing.assert_array_equal(state(raw), d["pre_state"][i])
            geometry.append(poses(env))
            images.append(policy_pixels(raw.images))
            step, clipped = dispatch(env, command[:6], command[6])
            if clipped or env.state_hash() != d["state_hash"][i]:
                raise ValueError(f"{path}, tick {i}: exact reconstruction failed")
            raw = step.obs
        instruction = env.spec.sentence()
        if not step.success or not np.all(d["instr"] == instruction):
            raise ValueError(f"{path}: success or instruction mismatch")
        save_input(dest, images, geometry, d)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for trace in a.trace:
        prepare(trace, a.out / trace.name)
