"""Stage the pinned policy, team harness, and official practice bundle for Modal."""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

POLICY = "ab7b0306e385c6bed990dbf2ae44159b96706557"
HARNESS = "c6012d0756bb3b9195fb6d65c7e333869eae689b"
MODEL = "Dyst0/zero-shot-rc-perception"
WEIGHTS = "4c3ec10da45221edd914dddee27243423cf53e50"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
SYNTHETIC = (
    "mock_m24_hole_decoy",
    "mock_m36_then_m24",
    "mock_washer_over_hole",
    "mock_washer_on_standing_bolt",
    "mock_bolt_on_washer",
    "mock_bolt_standing_tray",
)
HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, prefixes, output):
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        for prefix, directory in prefixes.items():
            if not entry.filename.startswith(prefix):
                continue
            relative = PurePosixPath(entry.filename[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unexpected archive path {entry.filename}")
            target = output / directory / Path(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def detached_checkout(repo, checkout, revision):
    if not checkout.exists():
        subprocess.run(
            ["git", "clone", "--shared", "--no-checkout", str(repo), str(checkout)], check=True,
        )
        subprocess.run(
            ["git", "-C", str(checkout), "-c", "core.autocrlf=false", "checkout", "--detach", revision],
            check=True,
        )
    args = ["git", "-C", str(checkout)]
    head = subprocess.check_output([*args, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*args, "status", "--porcelain"], text=True).strip()
    if head != revision or status:
        raise RuntimeError(f"Expected a clean detached checkout at {revision} in {checkout}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--stage", type=Path, default=Path(tempfile.gettempdir()) / "demi-v223-person-b")
    args = parser.parse_args()
    root = args.stage.resolve()
    root.mkdir(parents=True, exist_ok=True)
    policy, harness, payload = root / "policy", root / "harness", root / "payload"
    detached_checkout(args.repo.resolve(), policy, POLICY)
    detached_checkout(args.repo.resolve(), harness, HARNESS)

    snapshot = subprocess.check_output(
        ["git", "-C", str(policy), "archive", "--format=zip", POLICY, "policy", "manifest.json"],
    )
    submission = payload / "submission"
    with ZipFile(io.BytesIO(snapshot)) as archive:
        extract(archive, {"": ""}, submission)
    source_hash = sha256(submission / "policy" / "assembly.py")
    raw_manifest = json.loads((submission / "manifest.json").read_text(encoding="utf-8"))
    if raw_manifest.get("entry_point") != "policy.assembly:Policy":
        raise RuntimeError("Unexpected v22.3 policy entry point")
    eval_manifest = {**raw_manifest, "entry_point": "v223_cuda_override:Policy"}
    (submission / "manifest.json").write_text(json.dumps(eval_manifest, indent=2), encoding="utf-8")
    shutil.copy2(HERE / "v223_cuda_override.py", submission)

    harness_infra = harness / "infra"
    harness_payload = payload / "team" / "infra"
    packs = harness_payload / "mock_tasks"
    packs.mkdir(parents=True, exist_ok=True)
    for name in ("eval.py", "suite.py"):
        shutil.copy2(harness_infra / name, harness_payload / name)
    source_suite = harness_infra / "mock_tasks" / "suite.json"
    suite = json.loads(source_suite.read_text(encoding="utf-8"))
    task_map = {task["task_id"]: task for task in suite["tasks"]}
    selected = [task_map[name] for name in SYNTHETIC]
    if any(task.get("visibility") != "public" for task in selected):
        raise ValueError("The six canonical synthetic scenes must use public visibility")
    pack_file = packs / "suite.json"
    pack_file.write_text(json.dumps({**suite, "tasks": selected}, indent=2), encoding="utf-8")

    bundle_root = "reality-check-practice/"
    with ZipFile(args.pack) as archive:
        release = json.loads(archive.read(bundle_root + "runtime/release.json"))
        extract(archive, {
            bundle_root + "engine/rc_engine/": "rc_engine",
            bundle_root + "runner/rc_runner/": "rc_runner",
            bundle_root + "checks/rc_checks/rc_checks/": "rc_checks",
        }, payload / "bundle")
    engine = payload / "bundle" / "rc_engine"
    tree = hashlib.sha256()
    for path in sorted(engine.rglob("*")):
        if path.is_file():
            tree.update(path.relative_to(engine).as_posix().encode() + b"\0" + bytes.fromhex(sha256(path)))
    image = release["image"]
    metadata = {
        "policy_commit": POLICY,
        "harness_commit": HARNESS,
        "model_repository": MODEL,
        "model_revision": WEIGHTS,
        "image": f"{image['repository']}@{image['platform_digests']['linux/amd64']}",
        "image_tag": image["tag"],
        "contestant_bundle_sha256": sha256(args.pack),
        "engine_tree_sha256": tree.hexdigest(),
        "original_policy_entry_point": raw_manifest["entry_point"],
        "evaluation_entry_point": eval_manifest["entry_point"],
        "assembly_py_sha256": source_hash,
        "cuda_override_sha256": sha256(submission / "v223_cuda_override.py"),
        "harness_eval_sha256": sha256(harness_payload / "eval.py"),
        "original_synthetic_suite_sha256": sha256(source_suite),
        "selected_synthetic_suite_sha256": sha256(pack_file),
        "task_groups": {"public": list(PUBLIC), "synthetic": list(SYNTHETIC)},
        "task_definitions": {
            "public": [json.loads((engine / "assets" / "tasks" / f"{name}.json").read_text(encoding="utf-8"))
                       for name in PUBLIC],
            "synthetic": selected,
        },
        "synthetic_selection": "The pinned suite has 12 definitions. The harness README identifies the six mock_* tasks as the canonical held-out suite.",
    }
    (payload / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified policy {POLICY}")
    print(f"Verified harness {HARNESS}")
    print(f"Staged {metadata['image']} at {payload}")


if __name__ == "__main__":
    main()
