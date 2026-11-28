"""Validate lossless no-DART demonstrations and require exact closed-loop oracle parity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.independent_bc.replay import ENGINE, replay
from tools.independent_bc.collect import EXPERT_REV


def check(path, prepared_dir=None):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files if k != "imgs"}
        images = archive["imgs"]
        n = len(d["step"])
        if not n or images.dtype != np.uint8 or images.shape != (n, 360, 640, 9):
            raise ValueError(f"{path}: expected one native triplet per tick")
        if d["goals"].shape != (360, 640, 9) or d["goals"].dtype != np.uint8:
            raise ValueError(f"{path}: missing native goal triplet")
        for i in (0, 3, 6):
            view = images[..., i:i+3]
            if np.ptp(view[0]) == 0 or np.array_equal(view[0], view[-1]):
                raise ValueError(f"{path}: empty or static camera {i//3}")
    if (d["engine_revision"].item() != ENGINE or d["expert_revision"].item() != EXPERT_REV
            or d["safety"].item() != "enforce"
            or d["fps"].item() != 20 or d["noise"].item() != 0
            or set(d["task"]) != {"bolt_to_tray"} or set(d["outcome"]) != {"success"}
            or d["protective_stop"].any() or d["end_reason"].item() != "success_hold"
            or len(set(d["seed"])) != 1 or len(set(d["instr"])) != 1 or not d["instr"][0]):
        raise ValueError(f"{path}: invalid collection metadata")
    np.testing.assert_array_equal(d["camera_order"], ["wrist", "left", "right"])
    np.testing.assert_array_equal(d["step"], np.arange(n))
    for key, width in (("acts", 7), ("submitted_actions", 7), ("pre_state", 20), ("post_state", 20),
                       ("object_pose", 7), ("goal_target_pose", 7), ("target_before", 6),
                       ("applied_target_delta", 6), ("measured_joint_delta", 6), ("clean_next_q", 6)):
        if d[key].shape != (n, width) or not np.isfinite(d[key]).all():
            raise ValueError(f"{path}: invalid {key}")
    if len(d["phase"]) != n or not all(d["phase"]):
        raise ValueError(f"{path}: missing expert phase")
    uses_guard = bool(d.get("serving_guard", False))
    np.testing.assert_array_equal(d["acts"][:, 6] if uses_guard else d["acts"],
                                  d["submitted_actions"][:, 6] if uses_guard else d["submitted_actions"])
    for key in ("acts", "submitted_actions"):
        if abs(d[key][:, :6]).max() > .050000000001 or not np.isin(d[key][:, 6], (0, 1)).all():
            raise ValueError(f"{path}: invalid {key}")
    np.testing.assert_array_equal(d["pre_state"][1:], d["post_state"][:-1])
    np.testing.assert_array_equal(d["measured_joint_delta"], d["post_state"][:,:6]-d["pre_state"][:,:6])
    np.testing.assert_allclose(d["clean_next_q"], d["post_state"][:,:6], atol=3e-7, rtol=0)
    np.testing.assert_allclose(d["target_before"][1:],
                               (d["target_before"]+d["applied_target_delta"])[:-1], atol=1e-14, rtol=0)
    for key in ("seed", "task", "outcome", "instr", "state_hash", "score", "protective_stop"):
        if d[key].shape != (n,):
            raise ValueError(f"{path}: wrong tick count for {key}")
    d["imgs"] = images
    oracle = replay(d, "exact", verify_frames=True)
    if not oracle["exact_match"] or not oracle["success"] or oracle["runner_clamp_steps"]:
        raise ValueError(f"{path}: failed exact replay {oracle}")
    for key, value in json.loads(d["milestones"].item()).items():
        if value != oracle[key]:
            raise ValueError(f"{path}: pickup milestone mismatch for {key}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    guarded_oracle = replay(d, "guarded") if uses_guard else None
    if uses_guard and not guarded_oracle["exact_match"]:
        raise ValueError(f"{path}: serving guard failed to reproduce submitted commands")
    if prepared_dir is not None:
        from tools.independent_bc.prepare import policy_pixels, save_input
        inputs = [policy_pixels(dict(zip(d["camera_order"], np.split(frame, 3, axis=2), strict=True)))
                  for frame in images]
        save_input(prepared_dir / path.name, inputs, np.c_[d["object_pose"], d["goal_target_pose"]], d)
    return dict(file=path.name, sha256=digest, seed=int(d["seed"][0]), object_kind=d["object_kind"].item(),
                initial_xyz=d["object_pose"][0, :3].tolist(), guarded_oracle=guarded_oracle,
                rows=n, expert_revision=d["expert_revision"].item(), render_backend=d["render_backend"].item(),
                exact_oracle=oracle)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, nargs="+")
    p.add_argument("--prepared-dir", type=Path, help="write policy inputs after exact and guarded acceptance")
    p.add_argument("--seed-range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="check against the inclusive team allocation for this split")
    args = p.parse_args()
    seen = set()
    for path in args.trace:
        with np.load(path, allow_pickle=False) as d:
            seeds = np.unique(d["seed"])
        if len(seeds) != 1 or seeds[0] in seen:
            p.error(f"{path}: repeated or non-unique seed")
        seen.add(seeds[0])
        if args.seed_range and not args.seed_range[0] <= seeds[0] <= args.seed_range[1]:
            p.error(f"{path}: seed outside the supplied allocation")
    if args.prepared_dir is not None:
        args.prepared_dir.mkdir(exist_ok=True, parents=True)
    rows = [check(path, args.prepared_dir) for path in args.trace]
    print(json.dumps(dict(engine=ENGINE, safety="enforce", noise=0, seed_range=args.seed_range, files=rows), indent=2))
