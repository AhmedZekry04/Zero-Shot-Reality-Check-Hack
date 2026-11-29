"""Read selected existing recorder-v2 episodes; return compact training labels, never render new demos."""
import json
from pathlib import Path
import modal
from experiments.composition.evaluate import image

app = modal.App("devin-composition-demo-evidence", image=image)
vol = modal.Volume.from_name("zeroshot-lerobot-demos")
DATA = Path("/demos/pack2-exact-production-5k-036a9ad")


@app.function(cpu=1.0, memory=2048, volumes={"/demos": vol}, timeout=300, max_containers=12)
def extract(shard, variant):
    from policy.goal_appearance import features
    import numpy as np
    rows = []
    path = DATA / "shards" / shard / "recorder-v2" / "shards" / variant
    files = sorted(path.glob("*.npz"))
    if not files:
        raise ValueError(f"no demos in {shard}")
    for f in files[:1]:
        with np.load(f, allow_pickle=False) as ep:
            ims, target, cams = ep["imgs"], ep["goals"][0], ep["camera"][:, 1:3]
            poses, names, skus = ep["part_pose"], ep["part_name"][0], ep["part_id"][0]
            targets, gids = ep["goal_target_pose"], ep["goal_part"][0]
            common = dict(variant=variant, seed=int(ep["eps"][0]), text=str(ep["instr"][0]))
            goal_sides = [target[..., 3:6], target[..., 6:9]]
            def sample(stage, t, point, radius, label, sku):
                feat = features([ims[t,...,3:6], ims[t,...,6:9]], goal_sides, cams[t], point, radius)
                if feat is not None:
                    rows.append(dict(**common, stage=stage, t=int(t), x=feat, y=int(label), sku=str(sku)))
            for i, (name, sku) in enumerate(zip(names, skus)):
                kind = str(sku).split("_")[0]
                radius = {"bolt": .027, "nut": .019, "washer": .020}[kind]
                sample("source", 0, poses[0,i,:3], radius, name in gids, sku)
            # The bolt head at the bore mouth is visible; the centre of the shaft isn't.
            for i, g in enumerate(gids):
                j = list(names).index(g)
                sku = str(skus[j])
                if not (sku.startswith("bolt_") and ("bore" in variant or "then_nut" in variant)):
                    continue
                delta = np.linalg.norm(poses[:,j,:3] - targets[:,i,:3], axis=1)
                near = np.flatnonzero((delta < .003) & (ep["props"][:,-1] > .65))
                far = np.flatnonzero(delta > .07)
                for subset, label in [(near, 1), (far, 0)]:
                    for t in np.unique(subset[np.linspace(0, len(subset)-1, 3).astype(int)]) if len(subset) else []:
                        xyz = targets[t,i,:3].copy()
                        xyz[2] = .115
                        sample("seat", t, xyz, .024, label, sku)
    return rows


@app.local_entrypoint()
def main(manifest: str, out: str, per_variant: int = 6):
    from collections import defaultdict
    import random
    if modal.Workspace.from_context().hydrate().name != "ahmedzekry04":
        raise ValueError("incorrect workspace")
    groups = defaultdict(list)
    for r in json.loads(Path(manifest).read_text())["shard_offsets"]:
        groups[r["variant"]].append(r["shard"])
    rng = random.Random(280123)
    jobs = [(s, v) for v, group in sorted(groups.items()) for s in rng.sample(group, min(len(group), per_variant))]
    with open(out, "x") as f:
        for rows in extract.starmap(jobs, order_outputs=False):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
