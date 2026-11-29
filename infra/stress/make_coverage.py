"""Write infra/mock_tasks/coverage.json: c_* tasks covering every package part alone to its own seat, every part to
the tray, and two/three-step combos, in RULES.md phrasing style (size-only and position referents). Evaluation only.

    python infra/stress/make_coverage.py   # validates every task against the local engine
"""
from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "infra" / "mock_tasks" / "coverage.json"
CLUTTER_SMALL = [{"part": "washer_m16"}, {"part": "washer_m20"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
CLUTTER_WASHERS = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
CLUTTER_NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]

A = {"xy": [0.7, -0.15], "jitter": [0.045, 0.028]}        # first part (bolt side)
B = {"xy": [0.7, -0.34], "jitter": [0.045, 0.028]}        # second part
N = {"xy": [0.87, -0.07], "jitter": [0.03, 0.04]}         # nut in front of the fixture
T = {"xy": [0.72, -0.22], "jitter": [0.06, 0.06]}         # single part, tray tasks
A30 = {"xy": [0.72, -0.12], "jitter": [0.03, 0.018]}      # pairs with an M30 bolt (h_bolt_hole's regions)
B30 = {"xy": [0.62, -0.36], "jitter": [0.03, 0.018]}
BOLT = {16: "bolt_m16x50", 24: "bolt_m24x70", 30: "bolt_m30x100"}
NUT = {24: "nut_m24", 30: "nut_m30", 36: "nut_m36"}
BOLT_POSES = {"lying": 2, "leaning": 1, "standing": 1}
HOLE_POSES = {"lying": 6, "leaning": 3, "standing": 1}
NUT_POSES = {"lying": 6, "on_edge": 4}


def part(pid, kind, region, poses=None, yaw_jitter=30):
    spawn = {**region, "yaw_deg": 0, "yaw_jitter_deg": yaw_jitter}
    if poses:
        spawn["pose"] = poses
    return {"id": pid, "part": kind, "spawn": spawn}


def task(tid, clutter, variants=None, **flat):
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "clutter": clutter}
    if variants:
        t["variants"] = variants
    t.update(flat)
    return t


def tasks():
    out = []
    # --- bolt alone / with a decoy bolt -> own hole
    for size, decoy, rel in ((16, 30, "smaller"), (24, 16, "larger"), (30, 24, "larger")):
        alone = {"instructions": ["Insert the bolt into the hole that matches its size.",
                                  "Put the bolt in its matching hole.",
                                  f"Seat the M{size} bolt in the M{size} hole.",
                                  "Place the bolt in the hole that fits it."],
                 "parts": [part("target", BOLT[size], T, HOLE_POSES, 180)],
                 "goals": [{"part": "target", "seat": f"bore_m{size}"}]}
        other = "shorter" if rel == "smaller" else "longer"
        with_decoy = {"instructions": [f"Insert the {rel} bolt into the hole that matches its size.",
                                       f"Put the {other} bolt in its matching hole.",
                                       f"Seat the {rel} bolt in its hole and leave the other bolt where it is.",
                                       {"text": "Insert the bolt nearer the tray into its matching hole.",
                                        "when": ["nearest:target:tray"]},
                                       {"text": "Put the bolt nearer the robot in the hole that matches its size.",
                                        "when": ["nearest:target:robot"]}],
                      "parts": [part("target", BOLT[size], A30 if 30 in (size, decoy) else A, {"lying": 6, "leaning": 4}),
                                part("decoy", BOLT[decoy], B30 if 30 in (size, decoy) else B)],
                      "goals": [{"part": "target", "seat": f"bore_m{size}"}],
                      "decoys": [{"part": "decoy", "not_in": ["bore_m16", "bore_m24", "bore_m30"]}]}
        out.append(task(f"c_hole_m{size}", CLUTTER_SMALL[:2] + CLUTTER_SMALL[2:], variants=[alone, with_decoy]))
    # --- nut alone -> own pocket
    for size in (24, 30, 36):
        out.append(task(f"c_pocket_m{size}", [{"part": "washer_m16"}, {"part": "washer_m20"}, {"part": "nut_m12"}],
                        instructions=["Seat the nut in its hex pocket.",
                                      "Put the nut in the hex pocket that matches its size.",
                                      f"Place the M{size} nut in the M{size} hex pocket.",
                                      "Seat the nut flat in the pocket that fits it."],
                        parts=[part("nut", NUT[size], N, NUT_POSES)],
                        goals=[{"part": "nut", "seat": f"hex_m{size}"}]))
    # --- M33 washer over each hole
    out.append(task("c_washer_hole", CLUTTER_NUTS, variants=[
        {"instructions": [f"Lay the washer flat and centered over the M{s} hole.",
                          f"Center the M33 washer on the M{s} hole.",
                          f"Place the washer over the {name} hole."],
         "parts": [part("washer", "washer_m33", T)],
         "goals": [{"part": "washer", "seat": f"bore_m{s}"}]}
        for s, name in ((16, "smallest"), (24, "middle"), (30, "largest"))]))
    # --- washer onto a standing bolt
    out.append(task("c_washer_on_bolt", CLUTTER_NUTS, variants=[
        {"instructions": ["Slide the washer down the standing bolt until it rests on the bolt head.",
                          f"Put the washer onto the upright M{s} bolt.",
                          "Drop the washer over the standing bolt."],
         "parts": [part("bolt", BOLT[s], A30, "standing"), part("washer", "washer_m33", B30)],
         "goals": [{"part": "washer", "on": "bolt"}]}
        for s in (24, 30)]))
    # --- each part to the tray
    out.append(task("c_tray_bolt", CLUTTER_NUTS + [{"part": "washer_m20"}], variants=[
        {"instructions": ["Put the bolt in the tray.", f"Move the M{s} bolt to the tray.", "Drop the bolt into the tray.",
                          "Pick up the bolt and place it in the tray."],
         "parts": [part("bolt", BOLT[s], T, BOLT_POSES, 180)], "goals": [{"part": "bolt", "seat": "tray"}]}
        for s in (16, 24, 30)]))
    out.append(task("c_tray_nut", CLUTTER_WASHERS + [{"part": "nut_m12"}], variants=[
        {"instructions": ["Put the nut in the tray.", f"Move the M{s} nut to the tray.", "Set the nut down in the tray."],
         "parts": [part("nut", NUT[s], T, NUT_POSES, 180)], "goals": [{"part": "nut", "seat": "tray"}]}
        for s in (24, 30, 36)]))
    # --- one of two same-kind parts to the tray, by size / position
    out.append(task("c_tray_bolt_of_two", CLUTTER_NUTS, variants=[
        {"instructions": ["Put the larger bolt in the tray.", "Move the longer bolt to the tray.",
                          {"text": "Put the bolt nearer the robot in the tray.", "when": ["nearest:target:robot"]}],
         "parts": [part("target", BOLT[30], A30, {"lying": 3, "leaning": 1}), part("other", BOLT[16], B30)],
         "goals": [{"part": "target", "seat": "tray"}],
         "decoys": [{"part": "other", "not_in": ["tray"]}]},
        {"instructions": ["Put the smaller bolt in the tray.", "Move the shorter bolt to the tray.",
                          {"text": "Put the bolt nearer the tray in the tray.", "when": ["nearest:target:tray"]}],
         "parts": [part("target", BOLT[16], A, {"lying": 3, "leaning": 1}), part("other", BOLT[24], B)],
         "goals": [{"part": "target", "seat": "tray"}],
         "decoys": [{"part": "other", "not_in": ["tray"]}]}]))
    out.append(task("c_tray_nut_of_two", CLUTTER_WASHERS, variants=[
        {"instructions": ["Put the larger nut in the tray.", "Move the bigger nut to the tray."],
         "parts": [part("target", NUT[36], A, NUT_POSES), part("other", NUT[24], B, NUT_POSES)],
         "goals": [{"part": "target", "seat": "tray"}], "decoys": [{"part": "other", "not_in": ["tray"]}]},
        {"instructions": ["Put the smaller nut in the tray.", "Move the smallest nut to the tray."],
         "parts": [part("target", NUT[24], A, NUT_POSES), part("other", NUT[30], B, NUT_POSES)],
         "goals": [{"part": "target", "seat": "tray"}], "decoys": [{"part": "other", "not_in": ["tray"]}]}]))
    # --- two-step combos
    out.append(task("c_two_bolts", CLUTTER_SMALL, spawn_swap=True, ordered=False,
                    instructions=["Insert both bolts into their matching holes.",
                                  "Put each bolt in the hole that matches its size.",
                                  "Seat the smaller bolt in its hole and the larger bolt in its hole."],
                    parts=[part("small", BOLT[16], A, {"lying": 7, "leaning": 3}), part("large", BOLT[24], B)],
                    goals=[{"part": "small", "seat": "bore_m16"}, {"part": "large", "seat": "bore_m24"}]))
    for bs, ns in ((24, 24), (30, 36), (30, 24), (16, 36)):
        out.append(task(f"c_bolt{bs}_nut{ns}", CLUTTER_WASHERS, spawn_swap=bs != 30,
                        instructions=["Insert the bolt into its matching hole, then seat the nut in its matching hex pocket.",
                                      "Seat the nut in the hex pocket that matches its size and the bolt in the hole that matches its size.",
                                      "Put the bolt in its hole and the nut in its hex pocket.",
                                      f"Place the M{bs} bolt in the M{bs} hole and the M{ns} nut in the M{ns} hex pocket."],
                        parts=[part("bolt", BOLT[bs], B30 if bs == 30 else A, {"lying": 6, "leaning": 4}),
                               part("nut", NUT[ns], N, NUT_POSES)],
                        goals=[{"part": "bolt", "seat": f"bore_m{bs}"}, {"part": "nut", "seat": f"hex_m{ns}"}]))
    out.append(task("c_nut_pocket_bolt_tray", CLUTTER_WASHERS, spawn_swap=True,
                    instructions=["Seat the nut in its hex pocket and put the bolt in the tray.",
                                  "Put the bolt in the tray, then seat the nut in the hex pocket that matches its size.",
                                  "Move the bolt to the tray and place the nut in its matching pocket."],
                    parts=[part("bolt", BOLT[24], A, {"lying": 2, "leaning": 1, "standing": 1}),
                           part("nut", NUT[30], N, NUT_POSES)],
                    goals=[{"part": "nut", "seat": "hex_m30"}, {"part": "bolt", "seat": "tray"}]))
    out.append(task("c_washer_hole_nut_pocket", [{"part": "nut_m12"}, {"part": "nut_m16"}], spawn_swap=True,
                    instructions=["Center the washer over the smallest hole, then seat the nut in its hex pocket.",
                                  "Lay the M33 washer flat over the M16 hole and put the nut in the pocket that matches its size.",
                                  "Seat the nut in its hex pocket and center the washer on the M16 hole."],
                    parts=[part("washer", "washer_m33", A), part("nut", NUT[24], N, NUT_POSES)],
                    goals=[{"part": "washer", "seat": "bore_m16"}, {"part": "nut", "seat": "hex_m24"}]))
    out.append(task("c_two_nuts_small_first", CLUTTER_WASHERS, spawn_swap=True, ordered=True,
                    instructions=["Seat the smaller nut in its matching hex pocket, then the larger nut in its own pocket.",
                                  "First put the smaller nut in the pocket that matches its size, then the larger nut.",
                                  "Seat the larger nut in its hex pocket after seating the smaller nut in its hex pocket."],
                    parts=[part("small", NUT[24], A, NUT_POSES), part("large", NUT[30], B, NUT_POSES)],
                    goals=[{"part": "small", "seat": "hex_m24"}, {"part": "large", "seat": "hex_m30"}]))
    out.append(task("c_three_step", [{"part": "washer_m12"}, {"part": "washer_m16"}], spawn_swap=True,
                    instructions=["Seat the M30 nut in its hex pocket, put the smaller bolt into the M16 hole, then move the larger bolt to the tray.",
                                  "Seat the nut in its hex pocket, insert the shorter bolt in its matching hole, then put the other bolt in the tray.",
                                  {"text": "Seat the M30 nut in its hex pocket, put the bolt nearer the robot into the M16 hole, then move the other bolt to the tray.",
                                   "when": ["nearest:small:robot"]}],
                    ordered=True,
                    parts=[part("small", BOLT[16], A, {"lying": 7, "leaning": 3}), part("large", BOLT[24], B),
                           part("nut", NUT[30], N, NUT_POSES)],
                    goals=[{"part": "nut", "seat": "hex_m30"}, {"part": "small", "seat": "bore_m16"},
                           {"part": "large", "seat": "tray"}]))
    return out


def main():
    sys.path.insert(0, "/home/user/reality-check/reality-check-practice/engine")
    from rc_engine.tasks.tabletop import TableTask
    ok = []
    for t in tasks():
        try:
            TableTask.from_json(t, default_visibility="public")
            ok.append(t)
        except ValueError as exc:
            print("INVALID", t["task_id"], exc)
    OUT.write_text(json.dumps({"pack": "coverage", "tasks": ok}, indent=1))
    print("wrote", OUT, len(ok), [t["task_id"] for t in ok])


if __name__ == "__main__":
    main()
