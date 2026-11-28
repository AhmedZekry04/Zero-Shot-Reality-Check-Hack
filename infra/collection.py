"""Build a dataset manifest from committed demonstration receipts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


def require_receipt_settings(receipt: Path, record: dict, expected: dict) -> None:
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{receipt} used different collection settings; use a fresh tag")


def committed_dataset(demos: Path, expected: dict | None = None) -> dict:
    counts: Counter = Counter()
    files = []
    frames = 0
    for receipt in sorted(demos.glob("*.json")):
        record = json.loads(receipt.read_text())
        if expected is not None:
            require_receipt_settings(receipt, record, expected)
        episodes = record["episodes"]
        shards = sorted(demos.glob(f"{receipt.stem}_part*.npz"))
        if bool(shards) != bool(episodes):
            raise ValueError(f"receipt and demonstration files disagree: {receipt}")
        counts[record["task"]] += episodes
        frames += record["frames"]
        files.extend(p.name for p in shards)
    return {"episodes": sum(counts.values()), "frames": frames, "tasks": dict(counts), "files": files}
