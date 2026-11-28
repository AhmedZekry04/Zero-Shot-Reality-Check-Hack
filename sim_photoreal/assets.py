"""Fetch only the USD surface definitions; the engine already vendors the matching meshes."""

from dataclasses import dataclass
from pathlib import Path
import re


DATASET = "projectsim/simready-hardware"
REVISION = "827f45cdffe63ae699351fdba58c50de73e4d40a"
PROBE_PACKAGE = "bolt_iso4017_m16x2_l50"
FINISHES = ("stainless_steel", "aluminum", "brass", "nylon")


@dataclass(frozen=True)
class Surface:
    rgb: tuple[float, float, float]
    metallic: float
    roughness: float


def material_path(finish):
    # Each package repeats the same material shader for a given finish.
    return f"packages/{PROBE_PACKAGE}_{finish}/simready_usd/materials/{finish}.usda"


def fetch(root):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET, repo_type="dataset", revision=REVISION, local_dir=root,
        allow_patterns=[material_path(finish) for finish in FINISHES],
    )


def surfaces(root):
    result = {}
    for finish in FINISHES:
        source = (Path(root) / material_path(finish)).read_text()
        rgb = re.search(r"inputs:diffuseColor\s*=\s*\(([^)]+)\)", source)
        metallic = re.search(r"inputs:metallic\s*=\s*(\S+)", source)
        roughness = re.search(r"inputs:roughness\s*=\s*(\S+)", source)
        if not rgb or not metallic or not roughness:
            raise ValueError(f"{finish}: expected UsdPreviewSurface metallic-roughness parameters")
        result[finish] = Surface(
            tuple(float(value) for value in rgb[1].split(",")), float(metallic[1]), float(roughness[1]),
        )
    return result
