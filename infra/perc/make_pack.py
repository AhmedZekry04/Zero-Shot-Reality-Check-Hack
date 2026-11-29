"""Generate the perception data-generation task pack (infra/perc/pack): random part mixes over the spawn area,
every start pose, a full clutter pool, plus a wider-than-public variation profile mounted as `eval`.
Not part of the policy."""
import json
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parent / "pack"
BOLTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"]
NUTS = ["nut_m24", "nut_m30", "nut_m36"]
WASHERS = ["washer_m33"]
CLUTTER = ["nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20"]
# spawn region centres (reference layout frame, as the hidden-style tasks use) and jitters
REGIONS = [((0.70, -0.15), (0.045, 0.028)), ((0.70, -0.34), (0.045, 0.028)), ((0.87, -0.07), (0.03, 0.04)),
           ((0.72, -0.22), (0.06, 0.06)), ((0.62, -0.36), (0.03, 0.018)), ((0.72, -0.12), (0.03, 0.018)),
           ((0.80, -0.30), (0.04, 0.04)), ((0.64, -0.24), (0.03, 0.04)), ((0.85, -0.20), (0.04, 0.04))]
POSES = {"bolt": {"lying": 2, "standing": 1.5, "leaning": 2}, "nut": {"lying": 1, "on_edge": 1.2}, "washer": None}


def kind(sku):
    return sku.split("_")[0]


def task(i, rng):
    n = rng.choice([1, 2, 2, 3, 3, 4])
    pool = BOLTS + NUTS + WASHERS
    skus = rng.sample(pool, n)
    regions = []
    for _ in range(200):
        regions = rng.sample(REGIONS, n)
        ok = all(((a[0][0] - b[0][0]) ** 2 + (a[0][1] - b[0][1]) ** 2) ** 0.5 >= 0.17
                 for j, a in enumerate(regions) for b in regions[j + 1:])
        if ok:
            break
    parts = []
    for j, (sku, (xy, jit)) in enumerate(zip(skus, regions)):
        spawn = {"xy": list(xy), "jitter": list(jit), "yaw_deg": 0, "yaw_jitter_deg": 180}
        if POSES[kind(sku)]:
            spawn["pose"] = POSES[kind(sku)]
        parts.append({"id": f"p{j}", "part": sku, "spawn": spawn})
    clutter = [{"part": c} for c in rng.sample(CLUTTER, 4)]
    return {"task_id": f"perc_gen_{i:02d}", "kind": "tabletop", "visibility": "public",
            "instructions": ["Put the part in the tray."], "parts": parts, "clutter": clutter,
            "spawn_swap": n >= 2, "goals": [{"part": "p0", "seat": "tray"}]}


def main(n_tasks=64, seed=7):
    from rc_engine.tasks.tabletop import TableTask
    rng = random.Random(seed)
    cands = []
    while len(cands) < 500:
        t = task(len(cands), rng)
        try:
            TableTask.from_pack(t, OUT)
        except ValueError:
            continue
        cands.append(t)
    # greedy balance: each pick adds the parts least represented so far (bolts count double: three start poses)
    from collections import Counter
    count, tasks = Counter(), []
    weight = lambda sku: 0.5 if sku.startswith("bolt") else 1.0
    while len(tasks) < n_tasks:
        best = min(cands, key=lambda t: (sum(count[p["part"]] * weight(p["part"]) for p in t["parts"]) / len(t["parts"])
                                         - 0.3 * len(t["parts"]), rng.random()))
        cands.remove(best)
        best["task_id"] = f"perc_gen_{len(tasks):02d}"
        tasks.append(best)
        count.update(p["part"] for p in best["parts"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "perc_gen.json").write_text(json.dumps({"pack": "perc-gen-v1", "tasks": tasks}, indent=1))
    profile = {
        "profile": "eval",
        "light": {"azimuth_deg": 60, "elevation_deg": [45, 85], "intensity": [0.7, 1.3], "kelvin": [4000, 7500],
                  "ambient": [0.75, 1.25]},
        "table_tint": 0.10, "fixture_shade": 0.10, "part_shade": 0.08,
        "camera_jitter": {"pos_m": 0.015, "rot_deg": 1.5}, "sky_rotation": True,
        "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
        "fixture_pose": {"xy_m": 0.06, "yaw_deg": 25},
        "clutter": {"max": 4, "touching": True},
        "notes": "perception data generation: wider than public",
    }
    (OUT / "profiles").mkdir(exist_ok=True)
    (OUT / "profiles" / "eval.json").write_text(json.dumps(profile, indent=1))
    print("wrote", len(tasks), "tasks")


if __name__ == "__main__":
    main()
