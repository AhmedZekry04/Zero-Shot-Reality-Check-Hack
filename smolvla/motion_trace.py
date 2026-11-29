"""Evaluation-only observer for the attached engine's control steps."""

import json
import os
from pathlib import Path

import numpy as np
from rc_engine.__main__ import main
from rc_engine.tasks.tabletop import TabletopEnv

from smolvla.safety import joint_origins


def trace_engine(stream):
    step = TabletopEnv.step
    check = TabletopEnv._check_box
    peak = 0.0

    def observed_check(env, data):
        nonlocal peak
        peak = max(peak, env._box.speed(data))
        return check(env, data)

    def observed_step(env, action):
        nonlocal peak
        peak = 0.0
        data = env.data
        target = env.target.copy()
        q = data.qpos[:6].copy()
        qd = data.qvel[:6].copy()
        tool = env.model.body("tool0").id
        base = env.model.body("base_link").id
        flange = data.xpos[tool] - data.xpos[base]
        result = step(env, action)
        stream.write(json.dumps({
            "task": env.task.task_id, "seed": env.episode.seed, "step": env.step_count,
            "target_before": target.tolist(), "target": env.target.tolist(),
            "measured_before": q.tolist(), "measured": result.obs.joint_pos.tolist(),
            "velocity_before": qd.tolist(), "velocity": result.obs.joint_vel.tolist(),
            "command": [*action.values, action.gripper],
            "peak_speed_m_s": peak, "stop": result.limits.get("protective_stop"),
            "fk_error_m": float(np.linalg.norm(joint_origins(q)[-1] - flange)),
        }) + "\n")
        return result

    TabletopEnv.step = observed_step
    TabletopEnv._check_box = observed_check
    main()


if __name__ == "__main__":
    with Path(os.environ["SMOLVLA_MOTION_TRACE"]).open("w", buffering=1) as trace:
        trace_engine(trace)
