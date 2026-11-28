"""Record tools/expert.py episodes as replayable MuJoCo state (no images) for re-rendering in Isaac Sim.

Per retained episode it writes OUT/<task>/<seed>.npz with the expert's training columns (props, acts,
instr), the world pose of every body at every recorded step (xpos, xquat: the scene the policy saw when
it chose that action), the episode's goal-view scene (goal_xpos, goal_xquat) and its visual variation
(camera jitter, light, material tints, room). The geometry goes to OUT/usd/<scene_key>/scene.usdc once
per distinct compiled scene (mj2usd.export_scene).

    PYTHONPATH=<engine>:<repo>/tools:<repo>/infra/isaac python record_states.py --task bolt_to_tray \
        --seeds 100-139 --out /data/traj [--noise 0.3] [--keep success|all]

Rendering is off (env.render = False), so this needs no GL and runs ~real-time x10 on a CPU.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import expert as expert_mod
import mujoco
import numpy as np
from expert import EpisodeDone, Expert  # noqa: F401  (tools/expert.py)
from mj2usd import POLICY_CAMERAS, export_scene, scene_key


class StateRecorder(Expert):
    """The expert, recording body poses alongside its (prop, action) labels instead of camera frames."""

    def step(self, dq, grip, noisy):
        d, raw = self.env.data, self.raw
        self.s_xpos.append(d.xpos.astype(np.float32))
        self.s_xquat.append(d.xquat.astype(np.float32))
        self.s_prop.append(np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32))
        self.s_act.append(np.concatenate([dq, [grip]]).astype(np.float32))
        return super().step(dq, grip, noisy)

    def run(self, seed):
        self.s_xpos, self.s_xquat, self.s_prop, self.s_act = [], [], [], []
        return super().run(seed)


def episode_visuals(env) -> dict:
    m = env.model
    cams = [m.camera(c).id for c in POLICY_CAMERAS]
    ep = env.episode
    return dict(
        cam_pos=m.cam_pos[cams].astype(np.float32), cam_quat=m.cam_quat[cams].astype(np.float32),
        cam_fovy=m.cam_fovy[cams].astype(np.float32),
        light_dir=m.light_dir.astype(np.float32), light_diffuse=m.light_diffuse.astype(np.float32),
        light_active=m.light_active.astype(bool), ambient=np.asarray(m.vis.headlight.ambient, np.float32),
        mat_rgba=m.mat_rgba.astype(np.float32),
        room=np.array(getattr(ep, "room", "") or ""), sky_turns=np.int32(getattr(ep, "sky_turns", 0) or 0),
    )


def parse_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", default="100-109")
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--keep", default="success", choices=["success", "all"])
    a = ap.parse_args()
    out = Path(a.out)
    (out / a.task).mkdir(parents=True, exist_ok=True)
    ex = StateRecorder(a.task, a.noise, False, False)
    ex.env.render = False
    stats: dict[str, int] = {}
    t0 = time.time()
    for seed in parse_range(a.seeds):
        result = ex.run(seed)
        env = ex.env
        m = env.model
        stats[result] = stats.get(result, 0) + 1
        met = getattr(env.last_eval, "counted", "?") if env.last_eval is not None else "?"
        keep = result == "success" or (a.keep == "all" and isinstance(met, int) and met > 0)
        print(f"{a.task} seed {seed:4d} {result:7s} steps {ex.steps:4d} met {met} keep {keep}", flush=True)
        if not (keep and ex.s_act):
            (out / a.task / f"{seed}.npz").unlink(missing_ok=True)
            continue
        key = scene_key(m)
        usd_dir = out / "usd" / key
        if not (usd_dir / "scene.usdc").exists():
            # export with the episode's start state so static bodies (fixture) sit where they belong
            sd = mujoco.MjData(m)
            sd.qpos[:] = env.data.qpos
            sd.mocap_pos[:], sd.mocap_quat[:] = env.data.mocap_pos, env.data.mocap_quat
            export_scene(m, sd, usd_dir)
            print(f"  exported scene {key}", flush=True)
        g = env._goal_data  # the episode's goal scene, staged (not rendered) by reset()
        mujoco.mj_kinematics(m, g)
        np.savez_compressed(
            out / a.task / f"{seed}.npz", scene=np.array(key), task=np.array(a.task), seed=np.int64(seed),
            instr=np.array(ex.instruction), props=np.stack(ex.s_prop), acts=np.stack(ex.s_act),
            xpos=np.stack(ex.s_xpos), xquat=np.stack(ex.s_xquat),
            goal_xpos=g.xpos.astype(np.float32), goal_xquat=g.xquat.astype(np.float32),
            body_names=np.array([m.body(b).name for b in range(m.nbody)]), **episode_visuals(env))
    print(f"{a.task}: {stats} | {time.time() - t0:.0f}s | max_steps {getattr(expert_mod, 'MAX_STEPS', '?')}", flush=True)


if __name__ == "__main__":
    main()
