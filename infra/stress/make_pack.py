"""Write the stress pack (infra/stress_tasks): an organizer-style eval profile wider than public.json, and
wide-spawn copies (w_*) of the public and hidden-style tasks. Evaluation only; judging never imports this.

    python infra/stress/make_pack.py   # then: modal run infra/stress_e2e.py --profile eval ...
"""
from __future__ import annotations

import copy
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
ENGINE_TASKS = pathlib.Path("/home/user/reality-check/reality-check-practice/engine/rc_engine/assets/tasks")
OUT = REPO / "infra" / "stress_tasks"

# Wider than public.json in every mechanism the engine lets a profile widen (engine caps: fixture ±6 cm / ±35°,
# camera ±5 cm, clutter <= 4). Extra clutter per task is kit nuts/washers that never make the instruction ambiguous.
EVAL = {
    "profile": "eval",
    "light": {"azimuth_deg": 70, "elevation_deg": [42, 85], "intensity": [0.65, 1.35], "kelvin": [3800, 7800],
              "ambient": [0.7, 1.3]},
    "table_tint": 0.12,
    "fixture_shade": 0.12,
    "part_shade": 0.10,
    "camera_jitter": {"pos_m": 0.03, "rot_deg": 3.0},
    "sky_rotation": True,
    "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
    "fixture_pose": {"xy_m": 0.06, "yaw_deg": 30},
    "clutter": {"max": 4, "touching": True},
    "clutter_parts": {
        "bolt_to_tray": [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}],
        "bolt_and_nut_to_fixture": [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}],
        "w_bolt_to_tray": [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}],
        "w_bolt_and_nut_to_fixture": [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}],
        "h_bolt_tray": [{"part": "nut_m12"}, {"part": "washer_m12"}, {"part": "nut_m30"}],
        "h_bolt_hole": [{"part": "nut_m12"}, {"part": "washer_m12"}],
        "h_nut_tray": [{"part": "nut_m12"}, {"part": "washer_m12"}],
        "h_nut_pocket": [{"part": "nut_m12"}, {"part": "washer_m12"}],
        "h_two_nuts_ordered": [{"part": "nut_m12"}, {"part": "washer_m12"}],
        "h_bolt_and_nut": [{"part": "nut_m12"}, {"part": "washer_m12"}],
    },
    "notes": "stress lane: wider than public in light, tints, camera jitter (2x), fixture (±6 cm, ±30°), clutter (4, touching).",
}

# Wide-spawn centres (task-file frame, fixture reference at 0.66, 0.15): near the robot, far out, deep on the -y
# side, and in front of the fixture. Each w_* single-part task gets one variant per centre (seed % 4).
CENTRES = ([0.50, -0.22], [0.94, -0.24], [0.70, -0.36], [0.92, -0.06])


def _wide_single(task: dict, new_id: str) -> dict:
    """Single-part task -> 4 variants, one per centre, max jitter, any yaw; variant i of the source cycles."""
    t = copy.deepcopy(task)
    src = t.pop("variants", None) or [{"instructions": t.pop("instructions"), "parts": t.pop("parts"),
                                        "goals": t.pop("goals"), **({"decoys": t.pop("decoys")} if "decoys" in t else {})}]
    t.pop("instructions", None)
    variants = []
    for i, centre in enumerate(CENTRES):
        v = copy.deepcopy(src[i % len(src)])
        for p in v["parts"]:
            p["spawn"].update(xy=centre, jitter=[0.04, 0.04], yaw_deg=0, yaw_jitter_deg=180)
        variants.append(v)
    t.update(task_id=new_id, visibility="public", variants=variants)
    t.pop("wire_id", None)
    t.pop("description", None)
    t.pop("notes", None)
    return t


def _wide_multi(task: dict, new_id: str) -> dict:
    """Multi-part task: each part's region grown to the largest jitter the engine's layout check allows, any yaw."""
    import sys
    sys.path.insert(0, "/home/user/reality-check/reality-check-practice/engine")
    from rc_engine.tasks.tabletop import TableTask
    for grow in (1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0):
        t = copy.deepcopy(task)
        parts = t.get("parts") or [p for v in t.get("variants", []) for p in v["parts"]]
        for p in parts:
            p["spawn"]["jitter"] = [min(0.06, grow * j) for j in p["spawn"]["jitter"]]
            p["spawn"]["yaw_jitter_deg"] = 180 if p["part"].startswith("bolt") else 60
        try:
            TableTask.from_json({**t, "task_id": "probe", "visibility": "public"}, default_visibility="public")
            break
        except ValueError:
            continue
    print(new_id, "jitter x", grow)
    t.update(task_id=new_id, visibility="public")
    t.pop("wire_id", None)
    t.pop("description", None)
    t.pop("notes", None)
    return t


def main():
    suite = {t["task_id"]: t for t in json.loads((REPO / "infra" / "mock_tasks" / "suite.json").read_text())["tasks"]}
    public = {p.stem: json.loads(p.read_text()) for p in ENGINE_TASKS.glob("*.json")}
    tasks = [
        _wide_single(public["bolt_to_tray"], "w_bolt_to_tray"),
        _wide_single(suite["h_bolt_tray"], "w_h_bolt_tray"),
        _wide_single(suite["h_nut_tray"], "w_h_nut_tray"),
        _wide_single(suite["h_nut_pocket"], "w_h_nut_pocket"),
        _wide_multi(public["bolt_and_nut_to_fixture"], "w_bolt_and_nut_to_fixture"),
        _wide_multi(suite["h_bolt_and_nut"], "w_h_bolt_and_nut"),
        _wide_multi(suite["h_bolt_hole"], "w_h_bolt_hole"),
        _wide_multi(suite["h_two_nuts_ordered"], "w_h_two_nuts_ordered"),
    ]
    EVAL["clutter_parts"].update({f"w_{k}": v for k, v in EVAL["clutter_parts"].items() if k.startswith("h_")})
    (OUT / "profiles").mkdir(parents=True, exist_ok=True)
    (OUT / "profiles" / "eval.json").write_text(json.dumps(EVAL, indent=1))
    (OUT / "wide.json").write_text(json.dumps({"pack": "stress-wide", "tasks": tasks}, indent=1))
    print("wrote", OUT, [t["task_id"] for t in tasks])


if __name__ == "__main__":
    main()
