"""Counterfactual image inputs through the shared live BC /act client."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from infra.suite import DEFAULT_SEEDS, PUBLIC
from tools.audit.phase_eval import evaluate_phases

MODES = ("normal", "black", "temporal_shuffle", "episode_shuffle", "wrong_goal")


def action_rows(action):
    actions = action["actions"] if action["type"] == "action_chunk" else [action]
    return np.asarray([[*row["values"], row["gripper"]] for row in actions])


class Ablation:
    def __init__(self, bank, mode):
        self.bank, self.mode = bank, mode
        self.episodes = {}
        self.diffs = defaultdict(list)
        self.sources = {}
        self.black = None

    def source(self, task, seed, step):
        key = task, seed
        if key not in self.sources:
            same_dir = self.bank / task / str(seed)
            same = sorted(same_dir.glob("*.json"), key=lambda p: int(p.stem))
            if self.mode == "temporal_shuffle":
                if len(same) < 2:
                    raise ValueError(f"need at least two baseline queries for {key}")
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(same))
                self.sources[key] = dict(zip((int(same[i].stem) for i in order),
                                             (same[i] for i in np.roll(order, 1)), strict=True))
            else:
                candidates = sorted(self.bank.glob("*/*") if self.mode == "wrong_goal"
                                    else (self.bank / task).glob("*"))
                source = next((p for p in candidates if p.is_dir() and
                               (p.parent.name != task if self.mode == "wrong_goal" else p != same_dir)), None)
                if source is None:
                    raise ValueError(f"no independent baseline image source for {key} ({self.mode})")
                self.sources[key] = {int(p.stem): p for p in source.glob("*.json")}
        sources = self.sources[key]
        fallback = min(sources, key=lambda candidate: (abs(step - candidate), candidate))
        return json.loads(sources.get(step, sources[fallback]).read_text())

    def observation(self, obs, task, seed, step):
        if self.mode == "black":
            if self.black is None:
                self.black = {}
                for cam, image in obs["images"].items():
                    with Image.open(io.BytesIO(base64.b64decode(image))) as original:
                        out = io.BytesIO()
                        Image.new("RGB", original.size).save(out, format="JPEG", quality=90, subsampling=0)
                        self.black[cam] = base64.b64encode(out.getvalue()).decode()
            return {**obs, "images": self.black}
        if self.mode != "normal":
            field = "goal" if self.mode == "wrong_goal" else "images"
            return {**obs, field: self.source(task, seed, step)[field]}
        return obs

    def client(self, *args, **kwargs):
        from rc_runner.policy_client import PolicyClient

        audit = self

        class AblationClient(PolicyClient):
            def act(self, body, *, episode_id, step, **options):
                key = audit.episodes.get(episode_id)
                if key is None:
                    return super().act(body, episode_id=episode_id, step=step, **options)
                task, seed = key
                obs = json.loads(body)
                modified = audit.observation(obs, task, seed, step)
                wire = body if modified is obs else json.dumps(modified, separators=(",", ":")).encode()
                result = super().act(wire, episode_id=episode_id, step=step, **options)
                path = audit.bank / task / str(seed) / f"{step}.json"
                actual = action_rows(result.action)
                if audit.mode == "normal":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({k: obs[k] for k in ("images", "goal")} |
                                               {"actions": actual.tolist()}, separators=(",", ":")))
                elif path.is_file():
                    baseline = np.asarray(json.loads(path.read_text())["actions"])
                    n = min(len(actual), len(baseline))
                    if n:
                        audit.diffs[key].append((float(np.abs(actual[:n, :6] - baseline[:n, :6]).sum()),
                                                 int((actual[:n, 6] != baseline[:n, 6]).sum()), n))
                return result

        return AblationClient(*args, **kwargs)

    def divergence(self, task, seed):
        rows = self.diffs[task, seed]
        n = sum(row[2] for row in rows)
        return {"comparison": "same task, seed and query step (closed-loop state may differ)",
                "matched_queries": len(rows), "matched_actions": n,
                "joint_mae_rad": sum(row[0] for row in rows) / (6 * n) if n else None,
                "gripper_disagreement_rate": sum(row[1] for row in rows) / n if n else None}


def main():
    from rc_runner.practice import parse_seeds

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-url", default="http://127.0.0.1:8090")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", default=",".join(PUBLIC))
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--policy-port", type=int, default=8080)
    parser.add_argument("--sdk", action="store_true")
    args = parser.parse_args()
    bank = args.out / "image-bank"
    if bank.exists():
        parser.error("choose a new output path (an image bank already exists)")
    for mode in MODES:
        out = args.out / mode
        report = evaluate_phases(args.engine_url, args.weights, args.tasks.split(","), parse_seeds(args.seeds),
                                 out, args.max_steps, args.sdk, Ablation(bank, mode), args.policy_port)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
