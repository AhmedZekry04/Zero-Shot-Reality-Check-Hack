"""Team-authored compositions using only the public kit. Freeze these splits before fitting."""
import json
from pathlib import Path


DISCOVERY = {
    "d_bolt_then_nut_tray": (["bolt_m24x70", "nut_m36"], ["bore_m24", "tray"],
                             ["Insert the bolt into its matching hole, then put the nut in the tray.",
                              "The bolt goes in its matching hole first, and the nut goes in the tray second."]),
    "d_nut_then_washer": (["nut_m30", "washer_m33"], ["hex_m30", "bore_m16"],
                          ["Place the nut in its pocket before laying the washer over the M16 hole.",
                           "First pocket the nut. Next put the washer over the M16 hole."]),
    "d_exclude_nut": (["nut_m24", "nut_m36"], ["", "tray"],
                      ["Put the nut that is not the M24 in the tray.",
                       "Put the larger nut in the tray and leave the smaller one alone."]),
    "d_tray_then_insert": (["nut_m24", "bolt_m30x100"], ["tray", "bore_m30"],
                           ["Move the nut to the tray, then insert the bolt into its matching hole.",
                            "Tray the nut before seating the M30 bolt in its hole."]),
}
GATE = {
    "g_washer_then_pocket": (["washer_m33", "nut_m36"], ["bore_m24", "hex_m36"],
                             ["Cover the M24 hole with the washer, then pocket the nut.",
                              "First set the washer over the M24 bore; next fit the nut into its matching recess."]),
    "g_pocket_then_insert": (["nut_m24", "bolt_m16x50"], ["hex_m24", "bore_m16"],
                             ["Seat the nut in its pocket and afterwards insert the bolt into its hole.",
                              "Begin with the nut in its matching pocket; finish with the bolt in the matching hole."]),
    "g_exclude_bolt": (["bolt_m16x50", "bolt_m24x70"], ["tray", ""],
                       ["Of the two bolts, move the one that isn't the M24 to the tray.",
                        "Leave the longer bolt alone and put the shorter one in the tray."]),
    "g_bolt_then_washer_tray": (["bolt_m30x100", "washer_m33"], ["bore_m30", "tray"],
                                ["The bolt should be inserted in the matching bore first and the washer placed in the tray second.",
                                 "Insert the M30 bolt into its hole before moving the washer to the tray."]),
}
CONTROLS = ("bolt_to_tray", "bolt_and_nut_to_fixture")

# Separate family check with affirmative public-style language. The gate deliberately stresses
# unusual phrasing; it alone cannot tell whether gains transfer or normal instructions regress.
CONFIRM = {
    "c_small_bolt_tray": (["bolt_m16x50", "bolt_m30x100"], ["tray", ""],
                          ["Put the shorter bolt in the tray.", "Place the M16 bolt in the tray."]),
    "c_two_nuts_pocket_tray": (["nut_m24", "nut_m36"], ["hex_m24", "tray"],
                               ["Seat the smaller nut in its pocket, then place the larger nut in the tray.",
                                "Place the M24 nut in its matching pocket before putting the M36 nut in the tray."]),
    "c_tray_then_pocket": (["bolt_m24x70", "nut_m30"], ["tray", "hex_m30"],
                           ["Place the bolt in the tray, then seat the nut in its matching hex pocket.",
                            "Put the M24 bolt in the tray before placing the M30 nut in its pocket."]),
    "c_larger_nut_tray": (["nut_m30", "nut_m36"], ["", "tray"],
                          ["Put the larger nut in the tray.", "Move the M36 nut to the tray."]),
}

ALIGN_GATE = (*CONTROLS, "g_bolt_then_washer_tray", "c_two_nuts_pocket_tray", "c_tray_then_pocket", "c_larger_nut_tray")


def pack():
    tasks = []
    for name, (skus, targets, instructions) in (DISCOVERY | GATE | CONFIRM).items():
        parts, goals, decoys = [], [], []
        for i, (sku, seat) in enumerate(zip(skus, targets)):
            kind = sku.split("_")[0]
            spawn = {"xy": [[.70, -.23], [.86, -.10]][i], "jitter": [.018, .018], "yaw_jitter_deg": 100}
            if kind == "bolt":
                spawn["pose"] = {"lying": 6, "leaning": 2, "standing": 2}
            if kind == "nut":
                spawn["pose"] = {"lying": 7, "on_edge": 3}
            part = f"piece{i}"
            parts.append({"id": part, "part": sku, "spawn": spawn})
            if seat:
                goals.append({"part": part, "seat": seat})
            else:
                decoys.append({"part": part, "not_in": ["tray"]})
        tasks.append(dict(task_id=name, kind="tabletop", visibility="public", parts=parts, goals=goals,
                          ordered=len(goals) > 1, spawn_swap=True, instructions=instructions, decoys=decoys,
                          clutter=[{"part": "washer_m12"}, {"part": "nut_m16"}]))
    return {"pack": "composition-v18", "tasks": tasks}


if __name__ == "__main__":
    import sys
    Path(sys.argv[1]).write_text(json.dumps(pack(), indent=2))
