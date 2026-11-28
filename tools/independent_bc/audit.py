"""Summarize downloaded recorder-v2 receipts, sampled NPZs, LeRobot reports and videos."""
import argparse
from collections import Counter
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def summary(values):
    return np.quantile(values, [0, .5, .95, 1]).tolist()


def v2(root, examples):
    card = json.loads((root / "dataset.json").read_text())
    phases, starts, values, gaps, closes = Counter(), Counter(), [], [], []
    xyz = []
    for path in sorted(root.glob("shards/*/*.npz")):
        with np.load(path) as d:
            tick, acts, phase = d["step"], d["acts"], d["phase"]
            expected = np.r_[True, np.diff(tick) != 1]
            np.testing.assert_array_equal(expected, d["chunk_start"])
            receipt = next(r for r in card["tasks"] if r["task"] == path.parent.name)
            if path.relative_to(root).as_posix() != receipt["files"][0]:
                raise ValueError("expected first listed shard per sampled task")
            phases.update(card["phase_ids"][i] for i in phase)
            starts.update(d["part_state"][0][~d["part_clutter"][0]].tolist())
            xyz.extend(d["part_pose"][0][~d["part_clutter"][0], :3])
            gaps.extend((np.diff(tick)[expected[1:]] - 1).tolist())
            values.extend(np.abs(acts[:, :6]).max(1))
            transitions = np.flatnonzero(np.diff(acts[:, 6]) < 0) + 1
            closes.extend(tick[transitions].tolist())
            if path.parent.name == "train_washer_hole_0":
                row = int(transitions[0])
                frame = d["imgs"][row]
                examples.append((f"Recorder v2 | {path.parent.name} | seed {path.stem} | close tick {tick[row]}",
                                 [frame[..., i:i+3] for i in (0, 3, 6)]))
    return dict(receipts=card["totals"], phase_rows=phases, initial_object_states=starts,
                initial_xyz_min=np.min(xyz, axis=0).tolist(), initial_xyz_max=np.max(xyz, axis=0).tolist(),
                command_max_abs_rad_quantiles=summary(values), sampled_rows=len(values),
                gaps=len(gaps), missing_internal_ticks=sum(gaps), gap_sizes=summary(gaps),
                close_transitions=len(closes))


def lerobot(root, examples):
    variants, statuses, rooms = Counter(), Counter(), Counter()
    accepted, ids = set(), set()
    for path in sorted(root.glob("shards/*/report.json")):
        record = json.loads(path.read_text())
        for ep in record["episodes"]:
            key = (record["variant"], ep["seed"])
            if key in ids:
                raise ValueError(f"duplicate {key}")
            ids.add(key)
            statuses[ep["status"]] += 1
            if ep["success"]:
                accepted.add(key)
                variants[record["variant"]] += 1
                rooms[ep["room"]] += 1
    rows = []
    for path in sorted(root.glob("shards/*/dataset/data/*/*.parquet")):
        data = pq.read_table(path).to_pydict()
        action, state = (np.asarray(data[k]) for k in ("action", "observation.state"))
        ep = np.asarray(data["episode_index"])
        delta = action[:, :6] - state[:, :6]
        adjacent = ep[1:] == ep[:-1]
        diff = action[:-1, :6][adjacent] - state[1:, :6][adjacent]
        ts = np.asarray(data["timestamp"])
        np.testing.assert_allclose(np.diff(ts)[adjacent], .05, atol=1e-6)
        folder = path.parents[2]
        close = np.flatnonzero((np.diff(action[:, 6]) < 0) & adjacent) + 1
        views = []
        stamps = []
        for cam in ("wrist", "left", "right"):
            mp4, = (folder / "videos" / f"observation.images.{cam}").glob("*/*.mp4")
            with av.open(str(mp4)) as movie:
                pts = []
                for i, frame in enumerate(movie.decode(video=0)):
                    if i == close[0]:
                        views.append(frame.to_ndarray(format="rgb24"))
                    pts.append(float(frame.pts * frame.time_base))
            np.testing.assert_allclose(pts, np.arange(len(ep)) / 20., atol=1e-5)
            stamps.append(pts)
        variant = folder.parent.name
        examples.append((f"RL-ground-zero | {variant.split('-')[0]} | seed 40000 | close tick {close[0]}",
                         views))
        rows.append(dict(shard=variant, rows=len(ep), episodes=len(set(ep)), adjacent=int(adjacent.sum()),
                         next_measured_equal=int((diff == 0).all(axis=1).sum()),
                         clean_next_vs_observed_mae_mrad=float(np.abs(diff).mean()*1000),
                         delta_max_abs_rad_quantiles=summary(np.abs(delta).max(axis=1)),
                         close_ticks=np.asarray(data["frame_index"])[close].tolist(),
                         all_camera_pts_match=stamps[0] == stamps[1] == stamps[2],
                         resolution=list(views[0].shape[:2]), idle_rows=int(((np.abs(delta).max(1) <= .001)
                         & np.r_[False, adjacent & (np.diff(action[:,6]) == 0)]).sum())))
    return dict(variants=variants, statuses=statuses, rooms=rooms, unique_accepted_seeds=len({s for _,s in accepted}),
                accepted_seed_range=[min(s for _,s in accepted), max(s for _,s in accepted)], samples=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", type=Path)
    p.add_argument("--examples", required=True, type=Path)
    args = p.parse_args()
    examples = []
    result = dict(v2=v2(args.samples/"v2", examples), rl=lerobot(args.samples/"rl", examples))
    canvas = Image.new("RGB", (3*256, len(examples)*169), "white")
    for row, (title, views) in enumerate(examples):
        ImageDraw.Draw(canvas).text((5, row*169+5), title+"  |  wrist, left, right", fill="black")
        for col, view in enumerate(views):
            canvas.paste(Image.fromarray(view).resize((256,144), Image.Resampling.BILINEAR), (col*256,row*169+25))
    canvas.save(args.examples)
    print(json.dumps(result, indent=2))
