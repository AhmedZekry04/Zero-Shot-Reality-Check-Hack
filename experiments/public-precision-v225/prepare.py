"""Rebuild both policy trees for one paired Modal evaluation."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"


def prepare(phase):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if phase not in manifest["phases"]:
        raise ValueError(f"Unknown phase: {phase}")
    variant = phase.removesuffix("_holdout")
    archive = subprocess.check_output(
        ["git", "-C", str(ROOT.parents[1]), "archive", "--format=zip", manifest["policy"]]
    )
    marker = BUILD / "phase"
    marker.unlink(missing_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as snapshot:
        for arm in ("baseline", "candidate"):
            target = BUILD / arm
            snapshot.extractall(target)
            patches = ["cuda-eval"] if arm == "baseline" else (
                ["cuda-eval", "screen"] if variant == "screen" else [variant, "cuda-eval"]
            )
            for name in patches:
                subprocess.run(
                    ["git", "apply", "--no-index", str(ROOT / "patches" / (name + ".patch"))],
                    cwd=target, check=True,
                    env={**os.environ, "GIT_CEILING_DIRECTORIES": str(BUILD)},
                )
    marker.write_text(phase, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    prepare(parser.parse_args().phase)
