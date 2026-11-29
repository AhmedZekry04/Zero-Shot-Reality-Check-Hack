"""Verify the producer's pinned, canonical LeRobot v3 training export."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

MANIFEST = "smolvla-manifest.json"
AUDIT_FIELDS = {"task": "source_task", "seed": "seed", "step": "source_step",
                "submitted": "submitted_action"}
SEMANTICS = {"delta": "submitted_target_relative_delta", "abs": "absolute_controller_target"}
EQUIVALENT_PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
COMPARISON_SEEDS = range(9000, 9004)
SELECTION_SEEDS = range(9100, 9104)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_uri(uri):
    if uri.startswith("hf://"):
        match = re.fullmatch(r"hf://([\w.-]+/[\w.-]+)@([a-f0-9]{40})", uri)
        require(match, "HF URI must pin the full dataset commit")
        return "hf", *match.groups()
    match = re.fullmatch(r"([\w-]+):/([\w./-]+)", uri)
    require(match and all(p not in {"", ".", ".."} for p in match[2].split("/")),
            "expected volume:/safe/path or hf://owner/repo@commit")
    return "volume", *match.groups()


def pinned_manifest(root, uri, digest, mode):
    from smolvla.data import JOINTS, PACK_REVISION

    source_uri(uri)
    require(re.fullmatch(r"[a-f0-9]{64}", digest), "expected a manifest SHA-256")
    raw = (root / MANIFEST).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "manifest hash mismatch")
    manifest = json.loads(raw)
    require(manifest["schema_version"] == 1 and manifest["dataset_uri"] == uri
            and manifest["contestant_pack"] in {PACK_REVISION, EQUIVALENT_PACK}, "export provenance mismatch")
    require(mode in SEMANTICS and manifest["action_semantics"] == SEMANTICS[mode], "action semantics mismatch")
    require(manifest["joint_order"] == list(JOINTS), "unexpected joint order")
    for name, checksum in manifest["files"].items():
        parts = name.split("/")
        require(len(parts) >= 2 and parts[0] in {"meta", "data", "videos"}
                and all(re.fullmatch(r"[\w.-]+", p) and p not in {".", ".."} for p in parts)
                and re.fullmatch(r"[a-f0-9]{64}", checksum), f"invalid file entry: {name}")
    return manifest


def copy_export(source, target, manifest):
    verify_file_set(source, manifest)
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / MANIFEST, target / MANIFEST)
    for name in manifest["files"]:
        output = target / name
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, output)


def verify_file_set(root, manifest):
    files = {p.relative_to(root).as_posix() for directory in ("meta", "data", "videos")
             for p in (root / directory).rglob("*") if p.is_file()}
    require(files == set(manifest["files"]), "manifest does not cover the dataset file set")


def verify_files(root, manifest):
    verify_file_set(root, manifest)
    for name, checksum in manifest["files"].items():
        require(sha256(root / name) == checksum, f"file hash mismatch: {name}")


def task_signature(task):
    parts = {part["id"]: part["part"] for part in task["parts"]}
    require(parts and len(parts) == len(task["parts"]) and task["goals"], "invalid task definition")

    def canonical(spec):
        return json.dumps({k: parts[v] if k in {"part", "on"} else v
                           for k, v in spec.items()}, sort_keys=True)

    # Compare the physical composition, not the producer's names, prompts or spawn coordinates.
    goals = sorted(canonical(goal) for goal in task["goals"])
    return tuple(sorted(parts.values())), tuple(goals)


def validate_task_definitions(tasks, mocks):
    signatures = {task_signature(mock) for mock in mocks}
    ids = {mock["task_id"] for mock in mocks}
    for task_id, task in tasks.items():
        require(task_id == task["task_id"] and task_id not in ids and not task_id.startswith("mock_")
                and task_signature(task) not in signatures, f"mock benchmark task match: {task_id}")


def validate_layout(root, info):
    import numpy as np
    from av import open as open_video

    from smolvla.data import FPS, GOAL_KEYS, LIVE_KEYS, SIZE

    require(info["fps"] == FPS and info["codebase_version"] == "v3.0", "expected 20 Hz LeRobot v3.0")
    require(info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            and info["video_path"] == "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "expected canonical LeRobot data/video paths")
    features = info["features"]
    stats = read_json(root / "meta/stats.json")
    vectors = ("observation.state", "action")
    if "adapter_intent" in features:
        vectors += ("adapter_intent",)
    for key in vectors:
        require(features[key]["shape"] == [7] and features[key]["dtype"] == "float32",
                f"expected float32 seven-vector: {key}")
        for field in ("mean", "std"):
            values = np.asarray(stats[key][field])
            require(values.shape == (7,) and np.isfinite(values).all()
                    and (field != "std" or np.all(values >= 0)), f"invalid {key} {field} statistics")
    cameras = {key for key, value in features.items() if value["dtype"] == "video"}
    require(cameras in (set(LIVE_KEYS), set(LIVE_KEYS + GOAL_KEYS)), "unexpected camera set")
    videos = {}
    for key in sorted(cameras):
        require(features[key]["dtype"] == "video" and features[key]["shape"] == [SIZE, SIZE, 3],
                f"invalid camera feature: {key}")
        paths = sorted((root / "videos" / key).glob("chunk-*/file-*.mp4"))
        require(paths, f"missing video for {key}")
        for path in paths:
            with open_video(str(path)) as video:
                stream = video.streams.video[0]
                frame = next(video.decode(stream), None)
                require(frame is not None and (frame.width, frame.height) == (SIZE, SIZE)
                        and stream.average_rate == FPS and stream.frames > 0, f"invalid camera frames: {path}")
                videos[path.relative_to(root).as_posix()] = stream.frames
    return sorted(cameras), videos


def validate_rows(rows, fields, tasks, task_indices, mode, feedback_prefix=0, tracking_error_input=False):
    import numpy as np

    from smolvla.data import FPS

    previous = None
    episodes = {}
    seen = set()
    total = 0
    for shard, row in rows:
        seed, task, step = (row[fields[k]] for k in ("seed", "task", "step"))
        ep, frame, index = (row[k] for k in ("episode_index", "frame_index", "index"))
        require(all(type(n) is int and n >= 0 for n in (seed, step, ep, frame, index, row["task_index"])),
                "invalid episode, index, step or seed")
        require(seed not in COMPARISON_SEEDS and seed not in SELECTION_SEEDS, f"benchmark seed: {seed}")
        require(task in tasks and row["task_index"] in task_indices, f"unknown task: {task}")
        prompt = task_indices[row["task_index"]]
        require(prompt in [p if isinstance(p, str) else p["text"] for p in tasks[task]["instructions"]],
                f"task/prompt mismatch for {task}")
        if previous is None or ep != previous[0]:
            require(ep == len(episodes) and frame == step == 0 and (task, seed) not in seen,
                    "nonconsecutive episode or duplicate task/seed")
            episodes[ep] = (shard, total, 0)
            seen.add((task, seed))
        else:
            require((task, seed, row["task_index"]) == previous[1:], "episode task, seed or prompt changed")
        ts = row["timestamp"]
        start_shard, start, length = episodes[ep]
        require(shard == start_shard and frame == step == length and index == total and np.isfinite(ts)
                and abs(ts - frame / FPS) <= 1e-5, "nonconsecutive frame/step/index or invalid 20 Hz timestamp")
        state, action = (np.asarray(row[key]) for key in ("observation.state", "action"))
        require(all(v.shape == (7,) and np.isfinite(v).all() for v in (state, action)), "invalid state/action vector")
        require(0 <= action[6] <= 1, "gripper command outside [0, 1]")
        if mode == "delta":
            require(np.all(np.abs(action[:6]) <= np.float32(0.05)), "arm delta exceeds ±0.05 rad")
            submitted = np.asarray(row[fields["submitted"]])
            require(submitted.shape == (7,) and np.isfinite(submitted).all()
                    and np.array_equal(action.astype(np.float32), submitted.astype(np.float32)),
                    "action differs from submitted command")
        if feedback_prefix:
            intent = np.asarray(row["adapter_intent"])
            require(intent.shape == (7,) and np.isfinite(intent).all()
                    and np.all(np.abs(intent[:6]) <= np.float32(0.05)) and intent[6] == action[6],
                    "invalid pre-adapter intent or gripper mismatch")
        if tracking_error_input:
            target = np.asarray(row["target_before"])
            require(target.shape == (6,) and np.isfinite(target).all(), "invalid tracking-error target_before")
        episodes[ep] = (shard, start, length + 1)
        total += 1
        previous = (ep, task, seed, row["task_index"])
    require(total > 0, "empty training export")
    return episodes, total


def validate(root, uri, digest, mode, mocks, *, tracking_error_input=False):
    import pyarrow.parquet as pq

    from smolvla.data import FPS

    manifest = pinned_manifest(root, uri, digest, mode)
    feedback_prefix = manifest.get("generation", {}).get("feedback_prefix", 0)
    require(type(feedback_prefix) is int and 0 <= feedback_prefix <= 16
            and (not feedback_prefix or mode == "delta"), "invalid feedback demonstration prefix")
    require(not tracking_error_input or feedback_prefix,
            "tracking error input requires feedback-aligned demonstrations")
    verify_files(root, manifest)
    info = read_json(root / "meta/info.json")
    if tracking_error_input:
        target = info["features"].get("target_before", {})
        require(target.get("dtype") == "float32" and target.get("shape") == [6],
                "tracking error input requires float32 six-vector target_before")
    cameras, videos = validate_layout(root, info)
    tasks = manifest["tasks"]
    validate_task_definitions(tasks, mocks)
    names = manifest.get("fields", {})
    require(set(names) <= AUDIT_FIELDS.keys(), "unknown audit field mapping")
    fields = {**AUDIT_FIELDS, **names}
    audit_specs = {"task": ("string", [1]), "seed": ("int64", [1]), "step": ("int64", [1]),
                   **({"submitted": ("float32", [7])} if mode == "delta" else {})}
    audit = [fields[key] for key in audit_specs]
    columns = ["episode_index", "frame_index", "index", "timestamp", "task_index", "observation.state", "action"]
    if feedback_prefix:
        columns.append("adapter_intent")
    if tracking_error_input:
        columns.append("target_before")
    require(len(set(audit + columns)) == len(audit + columns), "audit columns must be distinct from training columns")
    features = info["features"]
    require(("adapter_intent" in features) == bool(feedback_prefix), "feedback prefix/intent feature mismatch")
    for key, (dtype, shape) in audit_specs.items():
        spec = features.get(fields[key], {})
        require(spec.get("dtype") == dtype and spec.get("shape") == shape,
                f"undeclared or invalid audit feature: {fields[key]}")
    expected_columns = {name for name, spec in features.items() if spec["dtype"] != "video"}

    def read_frames(shard):
        parquet = pq.ParquetFile(shard)
        require(set(parquet.schema_arrow.names) == expected_columns, f"Parquet feature mismatch: {shard.name}")
        for batch in parquet.iter_batches(columns=columns + audit):
            yield from batch.to_pylist()

    task_rows = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    task_indices = dict(zip(task_rows["task_index"], task_rows.index))
    shards = sorted((root / "data").rglob("*.parquet"))
    require(all(re.fullmatch(r"data/chunk-\d{3,}/file-\d{3,}\.parquet", path.relative_to(root).as_posix())
                for path in shards), "unexpected Parquet shard path")
    rows = ((shard.relative_to(root).as_posix(), row)
            for shard in shards for row in read_frames(shard))
    episodes, frames = validate_rows(rows, fields, tasks, task_indices, mode, feedback_prefix, tracking_error_input)
    episode_rows = pq.read_table(root / "meta/episodes").to_pylist()
    require(len(episode_rows) == info["total_episodes"] == len(episodes)
            and frames == info["total_frames"], "episode metadata/counts do not match frame rows")
    ranges_by_video = {}
    for ep, row in enumerate(episode_rows):
        shard, start, length = episodes[ep]
        data_path = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        require((row["episode_index"], data_path, row["dataset_from_index"], row["dataset_to_index"], row["length"])
                == (ep, shard, start, start + length, length), f"invalid episode metadata for {ep}")
        for key in cameras:
            prefix = f"videos/{key}/"
            path = info["video_path"].format(video_key=key, chunk_index=row[prefix + "chunk_index"],
                                             file_index=row[prefix + "file_index"])
            first = row[prefix + "from_timestamp"] * FPS
            end = row[prefix + "to_timestamp"] * FPS
            require(path in videos and 0 <= first < end <= videos[path] + 1e-3
                    and abs(first - round(first)) <= 1e-3 and abs(end - first - length) <= 1e-3,
                    f"invalid video locator for episode {ep}: {key}")
            start_frame = round(first)
            ranges_by_video.setdefault(path, []).append((start_frame, start_frame + length, ep))
    for path, ranges in ranges_by_video.items():
        ranges.sort()
        for (_, previous_end, previous_ep), (start_frame, _, ep) in zip(ranges, ranges[1:]):
            require(previous_end <= start_frame,
                    f"overlapping video ranges for episodes {previous_ep} and {ep}: {path}")
    return {"ok": True, "dataset_uri": uri, "manifest_sha256": digest, "action_mode": mode,
            "contestant_pack": manifest["contestant_pack"], "episodes": len(episodes), "frames": frames,
            **({"feedback_prefix": feedback_prefix} if feedback_prefix else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset-uri", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--action-mode", choices=SEMANTICS, required=True)
    parser.add_argument("--mock-suite", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = validate(args.root, args.dataset_uri, args.manifest_sha256, args.action_mode,
                          read_json(args.mock_suite)["tasks"])
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        raise SystemExit(1) from None
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
