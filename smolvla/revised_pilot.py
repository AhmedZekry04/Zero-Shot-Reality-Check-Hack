"""Training-only task mix for the byte-for-byte pinned team expert."""

import json
from pathlib import Path

from smolvla.final_data import sha256

EXPERT_REV = "3bb05986e12453c6eead73197c41d09140c45963"
EXPERT_SHA256 = "7c3778dc6d75a6648c5b25a254cb506597eaae890c1598ec52e0ac6dad7bc171"
DART_SIGMA_FRACTION = 0.05
FIRST_SEED = 62000
STRIPE = 200
WORKERS_PER_TASK = 2
QUOTAS = {
    "pilot_v2_bolt_tray": 29,
    "pilot_v2_washer_tray": 30,
    "pilot_v2_m16_bore": 18,
    "pilot_v2_m24_bore": 16,
    "pilot_v2_m30_bore": 12,
    "pilot_v2_m30_hex": 27,
    "pilot_v2_m36_hex": 27,
    "pilot_v2_washer_bore": 12,
    "pilot_v2_sequence": 17,
    "pilot_v2_grasp_recovery": 6,
    "pilot_v2_alignment_recovery": 6,
}
LAST_SEED = FIRST_SEED + STRIPE * len(QUOTAS) * WORKERS_PER_TASK - 1


def tasks():
    def definition(task, prompt, parts, seats):
        def part(name, sku, xy):
            pose = ({"lying": 5, "standing": 1} if sku.startswith("bolt") else
                    {"lying": 5, "on_edge": 1} if sku.startswith("nut") else "lying")
            return {"id": name, "part": sku, "spawn": {
                "xy": xy, "jitter": [0.035, 0.035], "yaw_deg": 0, "yaw_jitter_deg": 90, "pose": pose}}

        return {"task_id": task, "kind": "tabletop", "visibility": "public",
                "instructions": [prompt], "ordered": len(parts) > 1,
                "parts": [part(name, sku, xy) for (name, sku), xy in
                          zip(parts, ([0.72, -0.16], [0.73, -0.34]))],
                "goals": [{"part": name, "seat": seat} for (name, _), seat in zip(parts, seats, strict=True)]}

    variants = {
        "pilot_v2_bolt_tray": ("Put the M24 bolt in the tray.", [("bolt", "bolt_m24x70")], ["tray"]),
        "pilot_v2_washer_tray": ("Put the small washer in the tray.", [("washer", "washer_m20")], ["tray"]),
        "pilot_v2_washer_bore": ("Center the washer over the M24 bore.", [("washer", "washer_m33")], ["bore_m24"]),
        "pilot_v2_sequence": ("Put the washer in the tray, then seat the M30 nut in its hex pocket.",
                              [("washer", "washer_m33"), ("nut", "nut_m30")], ["tray", "hex_m30"]),
        "pilot_v2_grasp_recovery": ("Put the M24 bolt in the tray.", [("bolt", "bolt_m24x70")], ["tray"]),
        "pilot_v2_alignment_recovery": (
            "Insert the M16 bolt into its round hole.", [("bolt", "bolt_m16x50")], ["bore_m16"]),
    }
    for size, length in ((16, 50), (24, 70), (30, 100)):
        variants[f"pilot_v2_m{size}_bore"] = (
            f"Insert the M{size} bolt into its round hole.", [("bolt", f"bolt_m{size}x{length}")], [f"bore_m{size}"])
    for size in (30, 36):
        variants[f"pilot_v2_m{size}_hex"] = (
            f"Seat the M{size} nut in its hex pocket.", [("nut", f"nut_m{size}")], [f"hex_m{size}"])
    return {task: definition(task, *spec) for task, spec in variants.items()}


def benchmark_tasks(mocks):
    from rc_engine.tasks.tabletop import TASK_DIR

    public = []
    for name in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        task = json.loads((TASK_DIR / f"{name}.json").read_text())
        public.extend({**variant, "task_id": name} for variant in task.get("variants", [task]))
    return [*mocks, *public]


def make_expert(task, catalog, size):
    from smolvla import rl_ground_zero_expert as pinned

    if sha256(Path(pinned.__file__)) != EXPERT_SHA256:
        raise ValueError("modified RL-ground-zero expert")
    return pinned.Expert(task, DART_SIGMA_FRACTION, catalog=catalog, headless=True,
                         render_width=size, square_frames=size, max_steps=1200,
                         noise_all_moves=True, goal_attempts=2, safe_path_ik=True)
