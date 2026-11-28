"""Recorder-v2 shard contract shared by the writer and data card."""

import json
from pathlib import Path

WIDTH, HEIGHT = 256, 144
IDLE_CAP, IDLE_RAD = 5, 0.001
PHASES = ("hover", "descend", "close", "lift", "carry", "lower", "insert", "release", "retreat", "settle")
FIELDS = ("imgs", "props", "acts", "eps", "instr", "goals", "goal_eps", "step", "chunk_start", "idle",
          "part_name", "part_id", "part_size_mm", "part_pose", "part_state", "part_clutter", "fixture_pose",
          "goal_target_pose", "goal_part", "active_goal", "phase", "camera",
          "action.submitted_delta", "action.commanded_target", "action.clean_delta", "action.measured_next",
          "replay.submitted_delta")


def archive_paths(root):
    root = Path(root)
    index = root / "dataset.json"
    if not index.exists():
        return sorted(root.glob("*.npz"))
    card = json.loads(index.read_text())
    if card.get("schema_version") != 2:
        raise ValueError(f"{index}: unsupported recorder schema")
    files = []
    for row in card["tasks"]:
        task = row["task"]
        if Path(task).name != task or len(row["files"]) != row["kept"]:
            raise ValueError(f"{index}: invalid task or file count: {task}")
        receipt = root / "receipts" / f"{task}.json"
        if row != json.loads(receipt.read_text()) or any(
                row[key] != card[key] for key in ("engine_commit", "expert_commit", "policy_image", "render_backend")):
            raise ValueError(f"{receipt}: does not match the collection card")
        for name in row["files"]:
            p = Path(name)
            if p.parent != Path("shards") / task or not p.stem.isdecimal() or p.suffix != ".npz":
                raise ValueError(f"{receipt}: invalid shard path {name}")
            path = root / p
            if not path.is_file() or not row["seed_range"][0] <= int(p.stem) < row["seed_range"][1]:
                raise ValueError(f"{receipt}: missing shard or out-of-range seed: {name}")
            files.append(path)
    if len(files) != len(set(files)):
        raise ValueError(f"{index}: duplicate shards")
    return files
