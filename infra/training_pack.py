"""Deterministic training-only compositions; never loaded by the evaluation engine."""
from __future__ import annotations

import json
from pathlib import Path
from random import Random

FIRST_SEED = 20000
LAST_SEED = 29999
SIZES = (16, 24, 30)
LENGTH = {16: 50, 24: 70, 30: 100}
STARTS = ((0.70, -0.14), (0.70, -0.37), (0.92, -0.25), (0.92, -0.46))


def pack() -> dict:
    rng = Random(217)
    tasks = []
    for family in ("stand", "washer_hole", "washer_bolt", "stack", "insert_decoy", "multi_nut"):
        for variant, size in enumerate(SIZES):
            parts, goals, phrases, decoys = [], [], [], []

            def part(name, sku, pose="lying"):
                x, y = STARTS[len(parts)]
                parts.append({"id": name, "part": sku, "spawn": {
                    "xy": [x + rng.uniform(-0.007, 0.007), y + rng.uniform(-0.007, 0.007)],
                    "jitter": [0.025, 0.024], "yaw_deg": rng.uniform(-180, 180), "pose": pose}})

            def goal(name, phrase, **kwargs):
                goals.append({"part": name, **kwargs})
                phrases.append(phrase)

            def bolt(name, diameter, pose="lying"):
                part(name, f"bolt_m{diameter}x{LENGTH[diameter]}", pose)

            if family == "stand":
                bolt("bolt", size, {"lying": 3, "standing": 1, "leaning": 1})
                goal("bolt", f"stand the M{size} bolt on its head in the tray", seat="tray", pose="standing")
            elif family == "washer_hole":
                diameter = (24, 30, 24)[variant]
                part("washer", "washer_m33")
                goal("washer", f"center the washer over the M{diameter} bore", seat=f"bore_m{diameter}")
            elif family == "washer_bolt":
                bolt("bolt", 30, "standing")
                part("washer", "washer_m33")
                goal("washer", "slide the washer down the upright bolt onto its head", on="bolt")
            elif family == "stack":
                part("washer", "washer_m33")
                bolt("bolt", 30)
                goal("washer", "lay the washer over the largest bore", seat="bore_m30")
                goal("bolt", "insert the M30 bolt through the washer and into the bore", seat="bore_m30", on="washer")
            elif family == "insert_decoy":
                target = (16, 30, 16)[variant]
                other = 30 if target == 16 else 24
                bolt("bolt", target)
                bolt("decoy", other)
                goal("bolt", f"put only the M{target} bolt in its matching bore", seat=f"bore_m{target}")
                decoys.append({"part": "decoy", "not_in": ["bore_m16", "bore_m24", "bore_m30"]})
            else:
                part("other", "nut_m30")
                goal("other", "seat the M30 nut in the matching hex pocket", seat="hex_m30")

            nut = (36, 24, 24)[variant] if family == "multi_nut" else (24, 30, 36)[variant]
            part("nut", f"nut_m{nut}")
            if family == "multi_nut" and variant == 2:
                goal("nut", "leave the M24 nut in the tray", seat="tray")
            else:
                goal("nut", f"put the M{nut} nut in its matching pocket", seat=f"hex_m{nut}")

            ordered = family == "stack" or variant % 2 == 0
            if rng.random() < 0.5:
                if family == "stack":
                    idx = rng.choice((0, 2))
                    goals.insert(idx, goals.pop())
                    phrases.insert(idx, phrases.pop())
                else:
                    goals.reverse()
                    phrases.reverse()
            joins = ("; then ", ". Next, ") if ordered else (" and ", "; also ")
            tasks.append({
                "task_id": f"train_{family}_{variant}", "kind": "tabletop", "visibility": "public",
                "instructions": [phrases[0][0].upper() + join.join(phrases)[1:] + "." for join in joins],
                "parts": parts, "goals": goals, "ordered": ordered, "decoys": decoys,
                "spawn_swap": variant % 2 == 1 and family != "stand",
                "clutter": [{"part": rng.choice(("washer_m12", "washer_m16", "nut_m16"))}],
            })
    return {"pack": "zeroshot-training-v1", "tasks": tasks}


def write_pack(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "train.json").write_text(json.dumps(pack(), indent=2))
    return directory
