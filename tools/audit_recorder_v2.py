"""Validate a recorder-v2 dataset and render sample part-label overlays."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from infra.recording_schema import FIELDS, HEIGHT, PHASES, WIDTH, archive_paths
from policy.camera_geometry import project


def overlay(image, camera, poses, names, step, path):
    canvas = Image.new("RGB", (3 * WIDTH, HEIGHT + 16))
    visible = {}
    for view, name in enumerate(("wrist", "left", "right")):
        frame = Image.fromarray(image[..., 3 * view:3 * view + 3])
        xy, mask = project(poses[:, :3], camera[view])
        draw = ImageDraw.Draw(frame)
        for part, point in zip(names[mask], xy[mask], strict=True):
            x, y = point * [WIDTH, HEIGHT] - 0.5
            draw.line((x - 4, y, x + 4, y), fill="lime")
            draw.line((x, y - 4, x, y + 4), fill="lime")
            draw.text((x + 5, y - 9), str(part), fill="white", stroke_width=1, stroke_fill="black")
        canvas.paste(frame, (view * WIDTH, 0))
        ImageDraw.Draw(canvas).text((view * WIDTH + 3, HEIGHT), f"{name} | step {step}", fill="white")
        visible[name] = int(mask.sum())
    canvas.save(path)
    return visible


def audit_shard(path, output=None):
    seed = int(path.stem)
    with ZipFile(path) as archive, np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(FIELDS):
            raise ValueError(f"{path}: invalid fields")
        steps, idle = data["step"], data["idle"]
        n = len(steps)
        if steps.shape != (n,) or not n or steps[0] < 0 or steps[-1] >= 1200:
            raise ValueError(f"{path}: invalid step range")
        for key, rows in (("imgs", n), ("goals", 1)):
            with archive.open(f"{key}.npy") as array:
                version = np.lib.format.read_magic(array)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(array)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(array)
                else:
                    raise ValueError(f"{path}: unexpected NPY version for {key}: {version}")
            if shape != (rows, HEIGHT, WIDTH, 9) or dtype != np.uint8:
                raise ValueError(f"{path}: unexpected RGB layout for {key}")
        if (not np.all(data["eps"] == seed) or data["goal_eps"].tolist() != [seed]
                or not np.array_equal(data["chunk_start"], np.r_[True, np.diff(steps) != 1])
                or not np.all(np.diff(steps) > 0)):
            raise ValueError(f"{path}: inconsistent seed or chunk boundaries")
        if idle.shape != (n,) or idle.dtype != np.bool_:
            raise ValueError(f"{path}: invalid idle labels")
        camera, poses, names = data["camera"], data["part_pose"], data["part_name"]
        goals = data["goal_part"]
        if names.ndim != 2 or goals.ndim != 2 or names.shape[0] != n or goals.shape[0] != n:
            raise ValueError(f"{path}: invalid part or goal indices")
        shapes = dict(props=(n, 7), acts=(n, 7), eps=(n,), instr=(n,), part_id=names.shape,
                      part_size_mm=names.shape, part_pose=(*names.shape, 7), part_state=names.shape,
                      part_clutter=names.shape, fixture_pose=(n, 3), goal_target_pose=(*goals.shape, 7),
                      active_goal=(n,), phase=(n,), camera=(n, 3, 13))
        for key, shape in shapes.items():
            values = poses if key == "part_pose" else camera if key == "camera" else data[key]
            if values.shape != shape or (values.dtype.kind == "f" and not np.isfinite(values).all()):
                raise ValueError(f"{path}: invalid {key} labels")
        if not np.all((0 <= data["phase"]) & (data["phase"] < len(PHASES))):
            raise ValueError(f"{path}: invalid phase IDs")
        overlays = {}
        if output is not None:
            images = data["imgs"]
            for i in sorted({0, n // 2, n - 1}):
                png = output / f"{path.parent.name}-{seed}-step{steps[i]}.png"
                overlays[png.name] = overlay(images[i], camera[i], poses[i], names[i], steps[i], png)
    return dict(seed=seed, frames=n, idle=int(idle.sum()), overlays=overlays)


def audit(root, output):
    card = json.loads((root / "dataset.json").read_text())
    paths = archive_paths(root)
    totals = Counter()
    counts = defaultdict(Counter)
    fields = ("attempted", "kept", "failed", "stops", "raw_frames", "raw_idle", "kept_frames", "kept_idle")
    for row in card["tasks"]:
        counters = {key: row[key] for key in fields}
        totals.update(counters)
        counts[row["family"]].update(counters)
    if len(paths) != totals["kept"] or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Mismatch in kept count or duplicate episode seeds")
    if any(totals[key] != value for key, value in card.get("totals", {}).items() if key in fields):
        raise ValueError("Totals do not match the receipts")
    intervals = sorted(interval for row in card["tasks"]
                       for interval in row.get("seed_intervals", [row["seed_range"]]))
    if any(lo >= hi for lo, hi in intervals) or any(b[0] < a[1] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("Invalid or overlapping seed intervals")
    samples = {}
    output.mkdir(parents=True, exist_ok=True)
    for row in card["tasks"]:
        windows = row.get("seed_intervals", [row["seed_range"]])
        if (row["attempted"] != row["kept"] + row["failed"] + row["stops"]
                or row["stops"] != len(row["stop_rows"])
                or row["attempted"] > sum(hi - lo for lo, hi in windows)
                or not 0 <= row["raw_idle"] <= row["raw_frames"]
                or not 0 <= row["kept_idle"] <= min(row["kept_frames"], row["raw_idle"])
                or row["kept_frames"] > row["raw_frames"]):
            raise ValueError(f"{row['task']}: inconsistent attempt or stop counts")
        stopped = {str(stop["seed"]) for stop in row["stop_rows"]}
        kept = {Path(name).stem for name in row["files"]}
        if stopped.intersection(kept):
            raise ValueError(f"{row['task']}: stopped episode is included")
        if any(not any(lo <= int(seed) < hi for lo, hi in windows) for seed in kept | stopped):
            raise ValueError(f"{row['task']}: episode outside its receipt seed intervals")
        frames = idle = 0
        for file in row["files"]:
            family = row["family"]
            sample = family not in samples
            shard = audit_shard(root / file, output if sample else None)
            frames += shard["frames"]
            idle += shard["idle"]
            if sample:
                samples[family] = shard
        if (frames, idle) != (row["kept_frames"], row["kept_idle"]):
            raise ValueError(f"{row['task']}: shard frame and idle counts do not match the receipt")
    return dict(episodes=len(paths), kept_stops=0, discarded_stops=totals["stops"],
                frames=totals["kept_frames"], shard_bytes=sum(path.stat().st_size for path in paths),
                raw_idle_fraction=totals["raw_idle"] / max(1, totals["raw_frames"]),
                kept_idle_fraction=totals["kept_idle"] / max(1, totals["kept_frames"]),
                families={name: dict(row, keep_rate=row["kept"] / max(1, row["attempted"]))
                          for name, row in counts.items()}, samples=samples)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.dataset, args.output)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['episodes']} receipt-listed episodes; {result['kept_stops']} retained stops; "
          f"{len(result['samples'])} sampled families")


if __name__ == "__main__":
    main()
