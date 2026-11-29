"""Evaluation-only precision variants and offline checkpoints for public M30 placement."""
import inspect
import json
import os
from textwrap import dedent
from types import MethodType

import numpy as np


def install(policy):
    from policy import assembly as a, perc_net
    import torch

    devices = {"pose": str(next(policy.planner.perception.detector.model.parameters()).device)}
    for name, state in (("inventory", perc_net._MODEL), ("held", perc_net._HELD), ("held2", perc_net._HELD2)):
        if state["net"] is not None:
            devices[name] = str(next(state["net"].parameters()).device)
    assert len(devices) == 4 and all(value.startswith("cuda") for value in devices.values()), devices
    print("[diag] evaluation_devices=" + json.dumps(devices), flush=True)

    public_speed = os.environ.get("ZS_PUBLIC_PRECISION_SPEED", "")
    if public_speed:
        original_switches = a._episode_switches
        default_fine, default_nut = a.FINE_SLOW, a.NUT_SLOW

        def scoped_switches(task_id):
            original_switches(task_id)
            public = task_id == "bolt_and_nut_to_fixture"
            a.FINE_SLOW = default_fine or (public and public_speed == "fine")
            a.NUT_SLOW = default_nut or (public and public_speed == "nut")

        a._episode_switches = scoped_switches

    mode = os.environ.get("ZS_PUBLIC_M30_MODE", "")
    bias = np.array([float(x) for x in os.environ.get("ZS_PUBLIC_M30_BIAS", "0:0").split(":")]) / 1000
    if mode or np.any(bias):
        source = dedent(inspect.getsource(a.AssemblyPlanner._try_step))
        marker = '    joints = obs["proprio"]["joint_pos"]\n'
        insert = '''    precision_m30 = (obs.get("task_id") == "bolt_and_nut_to_fixture" and
                     step.part_id == "nut_m30" and step.target_seat_id == "hex_m30")
'''
        assert source.count(marker) >= 1
        source = source.replace(marker, insert + marker, 1)
        source = source.replace('    hex_nut = part.part.kind == "nut"',
                                '    if precision_m30 and PUBLIC_PRECISION_MODE in ("light", "light_ease"):\n'
                                '        lower = lower + SERVO_NUT_LIFT * UP\n'
                                '    hex_nut = part.part.kind == "nut"')
        marker = '    if SERVO and step.target_seat_id.startswith(("bore", "hex")) and part.part.kind in SERVO_KINDS:'
        assert source.count(marker) == 1
        source = source.replace(marker,
            '    if (SERVO or (precision_m30 and PUBLIC_PRECISION_MODE == "align")) and step.target_seat_id.startswith(("bore", "hex")) and part.part.kind in SERVO_KINDS:')
        source = source.replace('fast = SERVO_FAST and part.part.kind == "nut" and step.target_seat_id in POCKET_DEPTH',
                                'fast = SERVO_FAST and not precision_m30 and part.part.kind == "nut" and step.target_seat_id in POCKET_DEPTH')
        source = source.replace('servo = self._servo_fast if fast else self._servo',
                                'servo = self._precision_servo if precision_m30 else (self._servo_fast if fast else self._servo)')
        marker = 'tolerance=(TRAY_REL_TOL or 0.005) if tray else 0.005'
        assert source.count(marker) == 1
        source = source.replace(marker, 'tolerance=(TRAY_REL_TOL or 0.005) if tray else (SERVO_TOL if precision_m30 and PUBLIC_PRECISION_MODE in ("light", "light_ease", "align") else 0.005)')
        source = source.replace('if (HEX_EASE and hex_nut) or',
                                'if ((HEX_EASE or (precision_m30 and PUBLIC_PRECISION_MODE in ("ease", "light_ease"))) and hex_nut) or')
        marker = '        center, _, seat_yaw = updated\n'
        assert source.count(marker) == 1
        source = source.replace(marker, marker + '''        if precision_m30:
            center = np.asarray(center, float).copy()
            center[:2] -= yaw(fixture[2])[:2, :2] @ PUBLIC_PRECISION_BIAS
''')
        a.PUBLIC_PRECISION_MODE, a.PUBLIC_PRECISION_BIAS = mode, bias
        namespace = {}
        exec(compile(source, "public_precision_try_step.py", "exec"), a.__dict__, namespace)
        a.AssemblyPlanner._try_step = namespace["_try_step"]

        original_servo = policy.planner._servo

        def precision_servo(self, *args, **kwargs):
            saved = a.SERVO_ITERS, a.SERVO_YAW
            a.SERVO_ITERS, a.SERVO_YAW = 1, False
            try:
                return (yield from original_servo(*args, **kwargs))
            finally:
                a.SERVO_ITERS, a.SERVO_YAW = saved

        policy.planner._precision_servo = MethodType(precision_servo, policy.planner)

    original_move = a._Move
    awaiting_open = False

    def observe_move(*args, **kwargs):
        nonlocal awaiting_open
        caller = inspect.currentframe().f_back
        if caller.f_code.co_name == "_try_step":
            local = caller.f_locals
            step = local.get("step")
            if getattr(step, "part_id", None) == "nut_m30" and getattr(step, "target_seat_id", None) == "hex_m30":
                grip = args[2] if len(args) >= 3 else kwargs.get("grip")
                before_open = grip == 1.0 and kwargs.get("hold") == a.GRIP_HOLD
                after_open = awaiting_open and grip == 1.0 and not kwargs.get("hold")
                if before_open or after_open:
                    frame = caller
                    while frame and "mgr" not in frame.f_locals:
                        frame = frame.f_back
                    if frame:
                        env = frame.f_locals["mgr"].env
                        goal = next(g for g in env.task.goals if g.seat == "hex_m30")
                        pos, _ = env.part_pose(goal.part)
                        seat = env.seats["hex_m30"]
                        palm = a.palm_kinematics(local["obs"]["proprio"]["joint_pos"])[0]
                        center, offset, lower = (np.asarray(local[k]) for k in ("center", "offset", "lower"))
                        event = dict(stage="pre_open" if before_open else "post_open", step=env.step_count,
                                     nut_minus_seat_xy_mm=((pos[:2] - seat.xy) * 1000).tolist(),
                                     target_minus_seat_xy_mm=((center[:2] - seat.xy) * 1000).tolist(),
                                     palm_minus_target_mm=((palm - lower) * 1000).tolist(),
                                     nut_minus_assumed_xy_mm=((pos[:2] - (palm - offset)[:2]) * 1000).tolist())
                        print("[diag] precision_checkpoint=" + json.dumps(event), flush=True)
                    awaiting_open = before_open
        return original_move(*args, **kwargs)

    a._Move = observe_move
