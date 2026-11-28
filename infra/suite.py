"""Shared task selection and reporting for the held-out evaluations."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "infra/mock_tasks"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
MOCK = tuple(task["task_id"] for task in json.loads((PACK / "suite.json").read_text())["tasks"])
DEFAULT_SEEDS = "9000-9003"


def summarize(rows: list[dict]) -> dict:
    tasks = {}
    for name in dict.fromkeys(row["task"] for row in rows):
        selected = [row for row in rows if row["task"] == name]
        points = []
        for row in selected:
            score, failure = row["score"], row.get("failure_code")
            points.append(0.0 if score is None and failure and failure != "infra_error" else score)
        tasks[name] = {
            "repetitions": len(points),
            "completion_rate": sum(row["success"] for row in selected) / len(points),
            "mean_points": statistics.mean(points) if all(p is not None for p in points) else None,
        }
    return tasks


def suite_mean(tasks: dict, names: tuple[str, ...]) -> float | None:
    points = [tasks.get(name, {}).get("mean_points") for name in names]
    return statistics.mean(points) if all(p is not None for p in points) else None
