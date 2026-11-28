"""Build a dataset manifest from committed demonstration receipts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


def committed_dataset(demos: Path) -> dict:
    counts: Counter = Counter()
    files = []
    frames = 0
    for receipt in sorted(demos.glob("*.json")):
        record = json.loads(receipt.read_text())
        episodes = record["episodes"]
        shards = sorted(demos.glob(f"{receipt.stem}_part*.npz"))
        if bool(shards) != bool(episodes):
            raise ValueError(f"receipt and demonstration files disagree: {receipt}")
        counts[record["task"]] += episodes
        frames += record["frames"]
        files.extend(p.name for p in shards)
    return {"episodes": sum(counts.values()), "frames": frames, "tasks": dict(counts), "files": files}
