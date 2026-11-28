"""Build a complete, budgeted LeRobot subset without publishing the full Modal dataset."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tools.generate_demos import verify_merged


def episode_video_bytes(dataset):
    import av

    episodes = dataset.meta.episodes
    sizes = [0] * dataset.num_episodes
    for key in dataset.meta.video_keys:
        prefix = f"videos/{key}/"
        files = defaultdict(list)
        for index, ep in enumerate(episodes):
            files[ep[prefix + "chunk_index"], ep[prefix + "file_index"]].append(
                (round(ep[prefix + "from_timestamp"] * dataset.fps), index))
        for (chunk, file), offsets in files.items():
            offsets.sort()
            begins, indices = zip(*offsets)
            path = dataset.root / dataset.meta.video_path.format(video_key=key, chunk_index=chunk, file_index=file)
            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                for packet in video.demux(stream):
                    if packet.pts is not None:
                        frame = round(packet.pts * stream.time_base * dataset.fps)
                        pos = bisect_right(begins, frame) - 1
                        if pos >= 0:
                            sizes[indices[pos]] += packet.size
    if min(sizes) <= 0:
        raise ValueError("missing video data for an episode")
    return sizes


def subset_order(provenance, sizes):
    by_size = sorted(range(len(sizes)), key=sizes.__getitem__)
    seen = set()
    first, rest = [], []
    for index in by_size:
        variant = provenance[index]["variant"]
        (rest if variant in seen else first).append(index)
        seen.add(variant)
    return first + rest


def build_subset(source, out, budget, volume_path):
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise FileExistsError(out)
    dataset = LeRobotDataset("training/merged", root=source, video_backend="pyav")
    provenance = json.loads((source / "dart_provenance.json").read_text())
    revision = (source / "engine_revision.txt").read_text()
    sizes = episode_video_bytes(dataset)
    order = subset_order(provenance, sizes)
    count = 0
    estimate = 0
    for index in order:
        if estimate + sizes[index] + 5_000_000 > budget:
            break
        count += 1
        estimate += sizes[index]

    while count:
        selected = sorted(order[:count])
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)
            result = split_dataset(dataset, {"subset": selected}, output_dir=stage)["subset"].root
            rows = [{**provenance[original], "episode_index": i, "baseline_episode_index": original}
                    for i, original in enumerate(selected)]
            (result / "dart_provenance.json").write_text(json.dumps(rows, indent=2) + "\n")
            (result / "engine_revision.txt").write_text(revision)
            report = verify_merged(result)
            report.update(full_episode_count=dataset.num_episodes, full_modal_volume_path=volume_path,
                          budget_bytes=budget, selection="one lowest-byte episode per variant first, then lowest-byte episodes")
            manifest = result / "manifest.json"
            manifest.write_text(json.dumps(report, indent=2) + "\n")
            size = report["dataset_bytes"] + manifest.stat().st_size
            if size <= budget:
                shutil.move(result, out)
                return {**report, "total_bytes_with_manifest": size}
            count = min(count - 1, int(count * budget / size))
    raise ValueError("the byte budget cannot fit a complete episode")
