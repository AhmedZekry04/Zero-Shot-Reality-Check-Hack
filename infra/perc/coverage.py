"""Label coverage of a dataset directory (visible instances per SKU and pose). Not part of the policy."""
import pathlib
import modal

app = modal.App("perc-coverage", image=modal.Image.debian_slim().pip_install("numpy"))
artifacts = modal.Volume.from_name("zeroshot-eval-artifacts")


@app.function(volumes={"/artifacts": artifacts}, timeout=1800, cpu=4)
def coverage(data: str) -> dict:
    import collections, json
    import numpy as np
    c, views, rooms, profiles, n = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for f in sorted(pathlib.Path(f"/artifacts/{data}").glob("shard_*.npz")):
        z = np.load(f)
        for r in json.loads(bytes(z["labels"]).decode()):
            n += 1
            views[r["view"]] += 1
            rooms[r["room"]] += 1
            profiles[r["profile"]] += 1
            for p, v in zip(r["parts"], r["vis"]):
                if v["px"] >= 40:
                    c[f'{p["sku"]} {p["pose"]}'] += 1
    return {"frames": n, "views": dict(views), "rooms": dict(rooms), "profiles": dict(profiles), "instances": dict(sorted(c.items()))}


@app.local_entrypoint()
def main(data: str = "perc/data/v1"):
    import json
    print(json.dumps(coverage.remote(data), indent=1))
