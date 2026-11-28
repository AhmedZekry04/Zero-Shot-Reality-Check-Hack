"""Training-only scenes that broaden pose, clutter, size and symmetry coverage."""
from __future__ import annotations

import json
from pathlib import Path

from .training_pack import pack

STARTS = ((0.70, -0.14), (0.70, -0.37), (0.92, -0.25), (0.92, -0.38))


def _part(index: int, name: str, sku: str, pose: str | dict = "lying") -> dict:
    x, y = STARTS[index]
    return {
        "id": name,
        "part": sku,
        "spawn": {"xy": [x, y], "jitter": [0.012, 0.012], "pose": pose},
    }


def _coverage_tasks() -> list[dict]:
    random_pose = {"lying": 1, "standing": 1, "leaning": 1}
    nut_pose = {"lying": 1, "on_edge": 1}
    return [
        {
            "task_id": "train_pose_coverage_bolts",
            "kind": "tabletop",
            "visibility": "public",
            "instruction": "Arrange the sample fasteners on the tray.",
            "parts": [
                _part(0, "bolt16", "bolt_m16x50", random_pose),
                _part(1, "bolt24", "bolt_m24x70", random_pose),
                _part(2, "bolt30", "bolt_m30x100", random_pose),
                _part(3, "nut12", "nut_m12", nut_pose),
            ],
            "goals": [{"part": "bolt16", "seat": "tray", "pose": "standing"}],
            "clutter": [{"part": sku} for sku in (
                "nut_m16", "nut_m20", "nut_m24", "nut_m30",
            )],
        },
        {
            "task_id": "train_pose_coverage_nuts",
            "kind": "tabletop",
            "visibility": "public",
            "instruction": "Arrange the sample nuts on the tray.",
            "parts": [
                _part(0, "nut16", "nut_m16", nut_pose),
                _part(1, "nut20", "nut_m20", nut_pose),
                _part(2, "nut24", "nut_m24", nut_pose),
                _part(3, "nut30", "nut_m30", nut_pose),
            ],
            "goals": [{"part": "nut16", "seat": "tray"}],
            "clutter": [{"part": sku} for sku in (
                "washer_m12", "washer_m16", "washer_m20", "washer_m33",
            )],
        },
        {
            "task_id": "train_pose_coverage_washers",
            "kind": "tabletop",
            "visibility": "public",
            "instruction": "Arrange the sample washers on the tray.",
            "parts": [
                _part(0, "washer12", "washer_m12"),
                _part(1, "washer16", "washer_m16"),
                _part(2, "washer20", "washer_m20"),
                _part(3, "washer33", "washer_m33"),
            ],
            "goals": [{"part": "washer33", "seat": "tray"}],
            "clutter": [{"part": sku} for sku in (
                "nut_m12", "nut_m16", "nut_m20", "nut_m24",
            )],
        },
        {
            "task_id": "train_pose_coverage_multi_nut",
            "kind": "tabletop",
            "visibility": "public",
            "instruction": "Arrange the different-size nuts on the tray.",
            "parts": [
                _part(0, "nut24", "nut_m24", nut_pose),
                _part(1, "nut30", "nut_m30", nut_pose),
                _part(2, "nut36", "nut_m36", nut_pose),
                _part(3, "bolt24", "bolt_m24x70", random_pose),
            ],
            "goals": [{"part": "nut24", "seat": "tray"}],
            "clutter": [{"part": sku} for sku in (
                "washer_m12", "washer_m16", "washer_m20", "washer_m33",
            )],
        },
    ]


def write_perception_pack(directory: Path) -> tuple[Path, list[str]]:
    """Write the public training pack plus explicit pose-coverage tasks; never includes mock tasks."""
    directory.mkdir(parents=True, exist_ok=True)
    doc = pack()
    doc["tasks"].extend(_coverage_tasks())
    path = directory / "perception-train.json"
    path.write_text(json.dumps(doc, indent=2))
    return path, [task["task_id"] for task in doc["tasks"]]
