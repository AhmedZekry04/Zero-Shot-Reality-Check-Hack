"""Adapt the released LeRobot trajectories without re-encoding camera streams."""

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ID = "w3joe/reality-check-dataset"
REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
CAMERA_KEYS = tuple(f"observation.images.{view}" for view in ("wrist", "left", "right"))


def achieved_commands(state, raw_action, episodes):
    if state.shape != raw_action.shape or state.shape != (len(episodes), 7):
        raise ValueError("expected seven measured state and action columns per frame")
    if (not np.isfinite(state).all() or not np.isfinite(raw_action).all()
            or np.any((raw_action[:, 6] < 0) | (raw_action[:, 6] > 1))):
        raise ValueError("invalid measurements or gripper target")
    same_episode = episodes[:-1] == episodes[1:]
    mismatch = float(np.max(np.abs(raw_action[:-1, :6][same_episode] - state[1:, :6][same_episode]), initial=0))
    if mismatch > 1e-6:
        raise ValueError(f"source joint labels do not match the next measurement: {mismatch}")
    delta = np.zeros_like(state[:, :6])
    delta[:-1] = np.where(same_episode[:, None], state[1:, :6] - state[:-1, :6], 0)
    clipped = np.abs(delta) > 0.05
    labels = np.column_stack((np.clip(delta, -0.05, 0.05), raw_action[:, 6])).astype(np.float32)
    return labels, {"clipped_frames": int(clipped.any(axis=1).sum()), "clipped_joints": int(clipped.sum()),
                    "terminal_joint_holds": int((~same_episode).sum()) + 1,
                    "max_raw_delta_rad": float(np.abs(delta).max()), "max_next_q_mismatch_rad": mismatch}


def stats(values):
    values = values.astype(np.float64)
    return {"count": [len(values)], "mean": values.mean(axis=0).tolist(), "std": values.std(axis=0).tolist(),
            "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            **{f"q{q:02d}": np.percentile(values, q, axis=0).tolist() for q in (1, 10, 50, 90, 99)}}


def adapt(root: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    if info["codebase_version"] != "v3.0" or info["fps"] != 20:
        raise ValueError("expected LeRobot v3.0 at 20 Hz")
    if any(info["features"][key]["shape"] != [360, 640, 3] for key in CAMERA_KEYS):
        raise ValueError("expected 360×640 RGB at the wrist, left and right views")
    paths = sorted((root / "data").glob("*/*.parquet"))
    tables = [pq.read_table(path) for path in paths]
    combined = pa.concat_tables(tables)
    indexes = combined["index"].to_numpy()
    episodes = combined["episode_index"].to_numpy()
    if not np.array_equal(indexes, np.arange(info["total_frames"])) or not np.array_equal(
            np.unique(episodes), np.arange(info["total_episodes"])):
        raise ValueError("source rows or episode indexes are incomplete")
    state = np.asarray(combined["observation.state"].to_pylist(), dtype=np.float32)
    raw_action = np.asarray(combined["action"].to_pylist(), dtype=np.float32)
    labels, audit = achieved_commands(state, raw_action, episodes)
    offset = 0
    for path, table in zip(paths, tables, strict=True):
        index = table.schema.get_field_index("action")
        field = table.schema.field(index)
        converted = pa.array(labels[offset:offset + len(table)].tolist(), type=field.type)
        pq.write_table(table.set_column(index, field, converted), path)
        offset += len(table)
    info["features"]["action"]["names"] = [
        *(f"{joint}_delta" for joint in info["features"]["action"]["names"][:6]), "gripper_target"]
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    stats_path = root / "meta/stats.json"
    normalization = json.loads(stats_path.read_text())
    normalization.update({"observation.state": stats(state), "action": stats(labels)})
    stats_path.write_text(json.dumps(normalization, indent=2) + "\n")
    report = {"repo_id": REPO_ID, "revision": REVISION, "version": "v3.0", "fps": info["fps"],
              "episodes": info["total_episodes"], "frames": info["total_frames"],
              "labels": "clipped achieved joint deltas plus source gripper target", **audit}
    (root / "real_conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(adapt(parser.parse_args().root)), flush=True)
