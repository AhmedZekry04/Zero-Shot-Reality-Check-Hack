"""Recompute the fixture pose and every hole/pocket mouth (base frame) for (task, seed) episodes -> JSON table.
Used to add seat labels to in-hand frames collected before the collector recorded them. Not part of the policy."""
import json, sys
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from rc_engine import cell

out = sys.argv[1]
specs = [a.split(":") for a in sys.argv[2:]]  # task1,task2:seed0-seed1
cat = builtin_catalog(); load_packs("/home/user/reality-check/perception/infra/mock_tasks", cat)
table, envs = {}, {}
for tasks, seeds in specs:
    a, b = seeds.split("-")
    for t in tasks.split(","):
        if t not in envs:
            env = cat.make(t); env.configure_episode("three_view", 1200, None); env.render = False; envs[t] = env
        env = envs[t]
        for s in range(int(a), int(b) + 1):
            env.reset(s)
            table[f"{t}|{s}"] = {"fixture": [env.fixture_pose.x, env.fixture_pose.y, env.fixture_pose.yaw],
                                 "seats": [{"id": sid, "kind": st.kind,
                                            "point": [float(st.xy[0]), float(st.xy[1]), float(st.top_z) - cell.BASE_Z]}
                                           for sid, st in env.seats.items() if st.kind in ("hole_vertical", "hex_pocket")]}
        print(t, "done", flush=True)
json.dump(table, open(out, "w"))
print("entries", len(table))
