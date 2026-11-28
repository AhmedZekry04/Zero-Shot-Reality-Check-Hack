"""Resize the accepted native pilot triplets for a controlled visual resolution ablation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.independent_bc.prepare import policy_pixels, save_input
from tools.independent_bc.replay import verify_engine


def resize(path, expected, out, size):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path}: checksum differs from the acceptance manifest")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            d = dict(archive)
    frames = [policy_pixels(dict(zip(d["camera_order"], np.split(frame, 3, axis=2), strict=True)), size)
              for frame in d.pop("imgs")]
    save_input(out / path.name, frames, np.c_[d["object_pose"], d["goal_target_pose"]], d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, nargs=2, default=(256, 144), metavar=("WIDTH", "HEIGHT"))
    a = p.parse_args()
    verify_engine()
    if tuple(a.size) not in ((96, 54), (256, 144)):
        p.error("use a resolution supported by the BC serving policy")
    a.out.mkdir(parents=True, exist_ok=True)
    for files in json.loads(a.manifest.read_text())["splits"].values():
        for row in files:
            resize(a.root / row["path"], row["sha256"], a.out, tuple(a.size))
