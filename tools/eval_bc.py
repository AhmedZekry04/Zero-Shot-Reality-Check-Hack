"""Evaluate a BC checkpoint using public engine observations and the local SDK /act server."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from threading import Thread
import time
from urllib.request import Request, urlopen

from policy.bc import BCPolicy
from rc_engine.episode import EpisodeManager
from rc_engine.tasks import builtin_catalog
from rc_runner.motion import clamp_action
from rc_sdk.server import PolicyServer


class LocalPolicyServer(PolicyServer):
    def server_bind(self):
        self.server_address = ("127.0.0.1", self.server_address[1])
        super().server_bind()


def step_chunk(manager, env, episode, step, action, size):
    original_step = env.step
    last = step + size

    def step_with_final_image(element):
        env.render = env.step_count + 1 == last
        result = original_step(element)
        if result.done and not env.render:
            env.render = True
            result.obs = env._obs()
        return result

    env.step = step_with_final_image
    try:
        return manager.step(dict(episode_id=episode, step=step, action=action))
    finally:
        env.render = True
        env.step = original_step


def rollout(manager, task, seed, url, max_steps):
    env = manager.envs[task]
    state = manager.reset(dict(task_id=task, seed=seed, max_steps=max_steps,
                               options={"profile": "public"}))
    _, layout = env._draw_episode(seed, "public", None)
    initial = {g.part: float(env.part_pose(g.part)[0][2]) for g in env.task.goals}
    max_z = initial.copy()
    runner_clamps, engine_clamps = Counter(), Counter()
    closed_steps, calls, policy_seconds = 0, 0, 0.0
    moved_steps = 0
    while not state["done"]:
        episode, step = state["episode_id"], state["step"]
        body = dict(state["observation"], episode_id=episode, step=step)
        request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
            if (result["episode_id"], result["step"], response.headers["X-RC-Episode-Id"],
                    response.headers["X-RC-Step"]) != (episode, step, episode, str(step)):
                raise ValueError("SDK /act response did not echo episode and step")
        policy_seconds += time.monotonic() - start
        calls += 1
        hits = []
        action, _, _ = clamp_action(result["action"], env.target.tolist(), hits=hits)
        elements = action["actions"] if action["type"] == "action_chunk" else [action]
        state = step_chunk(manager, env, episode, step, action, len(elements))
        applied = state["info"]["applied"]
        for element, limits in zip(elements[:applied], hits[:applied], strict=True):
            runner_clamps.update(limit for limit, _ in limits)
            closed_steps += element["gripper"] == 0.0
            moved_steps += max(map(abs, element["values"])) > 0.005
        engine_clamps.update(state["info"].get("speed_scaled", {}))
        for part in max_z:
            max_z[part] = max(max_z[part], float(env.part_pose(part)[0][2]))
        if policy_seconds >= 90:
            break

    ev = env.last_eval
    outcome = "success" if state["success"] else "partial" if ev.counted else "fail"
    stop = ("success_hold" if state["success"] else "protective_stop" if state["info"].get("protective_stop")
            else "step_limit" if state["done"] else "policy_time_limit")
    goals = {}
    for goal in ev.goals:
        name = goal.goal.part
        goals[name] = dict(pose=layout[name].pose, met=goal.met, pose_ok=goal.pose_ok,
                           released=goal.released, at_rest=goal.at_rest, wrong_seat=goal.wrong_seat,
                           distance_m=round(goal.distance, 4), lift_m=round(max_z[name] - initial[name], 4))
    return dict(seed=seed, outcome=outcome, score=state["score"], steps=state["step"], stop=stop,
                counted=ev.counted, goals=goals, calls=calls, closed_steps=closed_steps, moved_steps=moved_steps,
                policy_seconds=round(policy_seconds, 3), runner_clamps=dict(runner_clamps),
                engine_clamps=dict(engine_clamps))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--seeds", required=True, type=int, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-steps", type=int, default=1200)
    args = ap.parse_args()
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    env = builtin_catalog().make(args.task)
    manager = EpisodeManager({args.task: env}, jpeg_quality=90)
    with LocalPolicyServer(0, BCPolicy()) as server:
        server.start_load()
        if not server.ready.wait(30):
            raise RuntimeError("policy did not become ready") from server.load_error
        thread = Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/act"
        try:
            with args.out.open("w") as file:
                for seed in args.seeds:
                    row = rollout(manager, args.task, seed, url, args.max_steps)
                    print(json.dumps(row), file=file, flush=True)
        finally:
            server.shutdown()
            thread.join()
            env.close()


if __name__ == "__main__":
    main()
