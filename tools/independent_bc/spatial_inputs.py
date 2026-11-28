"""Extract BCNet features and separate replay-derived labels for private, offline spatial diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from rc_engine.embodiment import ARM_JOINTS
from rc_engine.tasks import builtin_catalog
from safetensors.torch import load_file

from policy.net import BCNet, CAMS, PROP_DIM, make_prop
from tools.independent_bc.replay import dispatch, read_trace, verify_engine


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_labels(d):
    """World-frame vector from the pre-action pad midpoint to the part body origin, in mm."""
    env = builtin_catalog().make("bolt_to_tray")
    env.configure_episode("three_view", 1200, None)
    env.render = False
    relative = []
    try:
        env.reset(int(d["seed"][0]), {"profile": "public"})
        pads = [env.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")]
        dofs = [env.model.jnt_dofadr[env.model.joint(j).id] for j in ARM_JOINTS]
        jac = np.zeros((3, env.model.nv))
        reset_jac = np.zeros((3, 6))
        for pad in pads:
            mujoco.mj_jacGeom(env.model, env.data, jac, None, pad)
            reset_jac += jac[:, dofs] / len(pads)
        for i, cmd in enumerate(d["submitted_actions"]):
            xyz = env.part_pose(env.task.goals[0].part)[0]
            np.testing.assert_array_equal(xyz, d["object_pose"][i, :3])
            relative.append(1000 * (xyz - env.data.geom_xpos[pads].mean(axis=0)))
            _, clipped = dispatch(env, cmd[:6], cmd[6])
            if clipped or env.state_hash() != d["state_hash"][i]:
                raise ValueError(f"label replay diverged at {i}")
        return np.array(relative), reset_jac
    finally:
        env.close()


@torch.inference_mode()
def trace_shapes(net, width, height):
    shapes = {}
    hooks = []
    def record(name):
        def hook(module, inputs, output):
            shapes[name] = dict(input=list(inputs[0].shape), output=list(output.shape))
            if isinstance(module, torch.nn.Conv2d):
                shapes[name].update(kernel=list(module.kernel_size), stride=list(module.stride))
        return hook
    for name, module in net.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)) or name in ("enc", "enc.ss"):
            hooks.append(module.register_forward_hook(record(name)))
    try:
        out = net(torch.zeros(1, 9, height, width), torch.zeros(1, PROP_DIM))
        shapes["chunk"] = list(out.shape)
    finally:
        for hook in hooks:
            hook.remove()
    return shapes


@torch.inference_mode()
def encode(net, images, prop):
    """Extract the exact fused visual portion of the action head's actual input."""
    features = []
    def capture(module, inputs):
        features.append(inputs[0][:, :-PROP_DIM].clone())
    hook = net.head.register_forward_pre_hook(capture)
    try:
        preds = []
        for start in range(0, len(prop), 8):
            sl = slice(start, start + 8)
            rgb = torch.from_numpy(images[sl]).permute(0, 3, 1, 2).float() / 255
            preds.append(net(rgb, torch.from_numpy(prop[sl]))[:, 0])
    finally:
        hook.remove()
    return torch.cat(features).numpy(), torch.cat(preds).numpy()


def main(root, manifest, out):
    verify_engine()
    splits = json.loads(manifest.read_text())["splits"]
    seeds = {split: [r["seed"] for r in rows] for split, rows in splits.items()}
    if len(set(seeds["train"] + seeds["dev"])) != 18 or [len(seeds[k]) for k in ("train", "dev")] != [10, 8]:
        raise ValueError("expected the fixed 10/8 disjoint pilot split")
    out.mkdir(parents=True, exist_ok=False)
    models = {}
    audit = {}
    for size in (96, 256):
        weights = root / "h100" / f"visual-{size}"
        cfg = json.loads((weights / "config.json").read_text())
        assert sorted(cfg["train_seeds"]) == sorted(seeds["train"])
        assert sorted(cfg["heldout_seeds"]) == sorted(seeds["dev"])
        width, height = cfg["bc_image_size"]
        assert width == size and cfg["command_space"] == "before_serving_guard"
        torch.manual_seed(0)
        random = BCNet().eval()
        trained = BCNet().eval()
        trained.load_state_dict(load_file(str(weights / "model.safetensors")))
        models[size] = trained, random
        audit[size] = dict(shapes=trace_shapes(trained, width, height), width=width, height=height,
                           checkpoint_sha256=digest(weights / "model.safetensors"))
    (out / "architecture.json").write_text(json.dumps(audit, indent=2) + "\n")
    for split, rows in splits.items():
        for row in rows:
            path = root / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"{path}: native archive checksum mismatch")
            d = read_trace(path)
            relative, jac = replay_labels(d)
            prop = np.array([make_prop(s[:6], s[6], t) for s, t in zip(d["pre_state"], d["instr"], strict=True)], np.float32)
            episode = dict(seed=d["seed"], split=split, kind=d["object_kind"], phase=d["phase"],
                           command=d["acts"], relative_mm=relative, reset_jac=jac, prop=prop,
                           approach=np.arange(len(prop)) < np.flatnonzero(d["submitted_actions"][:, 6] < .5)[0])
            for size, (trained, random) in models.items():
                with np.load(root / ("input" if size == 96 else "input256") / path.name) as prepared:
                    for key, ref in (("eps", "seed"), ("states", "pre_state"), ("instr", "instr"), ("command", "acts")):
                        np.testing.assert_array_equal(prepared[key], d[ref])
                    imgs = prepared["imgs"]
                assert imgs.shape == (len(prop), audit[size]["height"], size, 3 * len(CAMS))
                episode[f"visual{size}"], episode[f"raw{size}"] = encode(trained, imgs, prop)
                episode[f"random{size}"], _ = encode(random, imgs, prop)
                gray = np.full_like(imgs[:1], 128)
                episode[f"gray{size}"], _ = encode(trained, gray, prop[:1])
            np.savez_compressed(out / path.name, **episode)
            print(split, path.name, len(prop), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    main(a.root, a.manifest, a.out)
