"""Renderer-agnostic parts of the re-render pipeline: episode listing, image post-processing exactly like
tools/expert.py, domain-randomisation helpers and the tools/train_bc.py npz writer."""
from __future__ import annotations

import glob
import io
import json
import os
import re
import time

import numpy as np
from PIL import Image

CAMS = ("wrist", "left", "right")  # tools/expert.py order -> imgs channels 0:3, 3:6, 6:9
W, H, IMG_W, IMG_H = 640, 360, 96, 54


def jpeg_small(img: np.ndarray) -> np.ndarray:
    """640x360 RGB -> JPEG q90 -> bilinear 96x54, the same path tools/expert.py uses for MuJoCo frames."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR))


def tint_rgb(rng, strength: float, hue: float = 0.08, val: float = 0.25) -> np.ndarray:
    """Random multiplicative colour tint around white."""
    g = 1.0 + rng.uniform(-val, val) * strength
    c = 1.0 + rng.uniform(-hue, hue, 3) * strength
    return np.clip(g * c, 0.2, 1.6)


def parse_seeds(s: str) -> set[int]:
    out = set()
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def list_episodes(traj: str, shard: str = "0/1", max_episodes: int = 0, seeds: str = "") -> tuple[list[str], int]:
    files = sorted(glob.glob(os.path.join(traj, "*.npz")), key=lambda p: (len(p), p))
    if seeds:
        keep = parse_seeds(seeds)
        files = [f for f in files if int(os.path.basename(f)[:-4]) in keep]
    si, sn = (int(x) for x in shard.split("/"))
    files = files[si::sn]
    return (files[:max_episodes] if max_episodes else files), si


class PartWriter:
    """Accumulates rendered episodes and writes OUT/<task>_s<shard>_partNN.npz in train_bc.py's format:
    imgs (N, 54, 96, 9) uint8, props, acts, eps, instr, plus goals (E, 54, 96, 9) / goal_eps (E,)."""

    def __init__(self, out: str, shard: str, part_size: int = 25, full_res: bool = False):
        si, sn = (int(x) for x in shard.split("/"))
        self.out, self.shard, self.part_size, self.full_res = out, si, part_size, full_res
        os.makedirs(out, exist_ok=True)
        for f in glob.glob(os.path.join(out, "*_s*_part*.npz")):  # drop parts of an earlier run of this shard layout
            j = int(re.search(r"_s(\d+)_part\d+\.npz$", f).group(1))
            if j == si or (si == 0 and j >= sn):
                os.remove(f)
        self.cols = {k: [] for k in ("imgs", "props", "acts", "eps", "instr", "goals", "goal_eps")}
        self.part, self.task = 0, None
        self.steps, self.episodes, self.t_render, self.t0 = 0, 0, 0.0, time.time()

    def full_dir(self, ep) -> str | None:
        if not self.full_res:
            return None
        d = os.path.join(self.out, "full", str(ep["task"]), str(int(ep["seed"])))
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def save_full(d: str | None, prefix: str, frames) -> None:
        if d:
            for c, f in zip(CAMS, frames):
                Image.fromarray(f).save(os.path.join(d, f"{prefix}{c}.jpg"), quality=92)

    def add(self, ep, goal_frames, step_frames, render_s: float) -> None:
        n = len(step_frames)
        seed = int(ep["seed"])
        if self.task is not None and str(ep["task"]) != self.task:
            self.flush()
        self.task = str(ep["task"])
        self.cols["goals"].append(np.concatenate([jpeg_small(f) for f in goal_frames], axis=2))
        self.cols["goal_eps"].append(seed)
        self.cols["imgs"] += [np.concatenate([jpeg_small(f) for f in fr], axis=2) for fr in step_frames]
        self.cols["props"] += list(ep["props"][:n])
        self.cols["acts"] += list(ep["acts"][:n])
        self.cols["eps"] += [seed] * n
        self.cols["instr"] += [str(ep["instr"])] * n
        self.steps += n
        self.episodes += 1
        self.t_render += render_s
        print(f"{self.task} seed {seed} steps {n} | {n / render_s:.2f} steps/s ({3 * n / render_s:.2f} camera frames/s)",
              flush=True)
        if len(self.cols["goal_eps"]) >= self.part_size:
            self.flush()

    def flush(self) -> None:
        c = self.cols
        if not c["acts"]:
            return
        name = f"{self.task}_s{self.shard}_part{self.part:02d}.npz"
        np.savez(os.path.join(self.out, name), imgs=np.stack(c["imgs"]), props=np.stack(c["props"]),
                 acts=np.stack(c["acts"]), eps=np.array(c["eps"]), instr=np.array(c["instr"]),
                 goals=np.stack(c["goals"]), goal_eps=np.array(c["goal_eps"]))
        print(f"wrote {name} ({len(c['acts'])} samples)", flush=True)
        self.part += 1
        for v in c.values():
            v.clear()

    def finish(self, **meta) -> dict:
        self.flush()
        stats = dict(episodes=self.episodes, steps=self.steps, camera_frames=3 * self.steps,
                     render_s=round(self.t_render, 1), wall_s=round(time.time() - self.t0, 1),
                     steps_per_s=round(self.steps / max(self.t_render, 1e-9), 3),
                     camera_frames_per_s=round(3 * self.steps / max(self.t_render, 1e-9), 3), **meta)
        print("STATS", json.dumps(stats), flush=True)
        with open(os.path.join(self.out, f"stats_s{self.shard}.json"), "w") as f:
            json.dump(stats, f)
        return stats
