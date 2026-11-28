"""Convert SimReady Hardware nuts and washers to the practice engine's clutter format."""
import argparse
import json
from pathlib import Path

import fast_simplification
import numpy as np
from pxr import Usd, UsdGeom

STEMS = (
    "nut_iso4032_m10x1p5", "nut_iso4032_m14x2", "nut_iso4032_m18x2p5",
    "nut_iso4032_m22x2p5", "nut_iso4032_m27x3", "nut_iso4032_m33x3p5",
    "washer_iso7089_m10", "washer_din125a_m14", "washer_din125a_m18",
    "washer_din125a_m22", "washer_iso7089_m24", "washer_din125a_m27",
)
REVISION = "827f45cdffe63ae699351fdba58c50de73e4d40a"


def convert(source, stem, output):
    package = f"{stem}_stainless_steel"
    root = source / "packages" / package / "simready_usd"
    doc = json.loads((root / f"{package}.json").read_text())
    p = doc["part"]
    stage = Usd.Stage.Open(str(root / f"{package}.usd"))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError(f"{stem}: expected metres and Z-up")
    mesh = UsdGeom.Mesh.Get(stage, "/part/visual")
    transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    points = np.array([tuple(transform.Transform(v)) for v in mesh.GetPointsAttr().Get()])
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    faces = []
    i = 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        faces.extend((indices[i], indices[i + j], indices[i + j + 1]) for j in range(1, n - 1))
        i += n
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        faces = [(a, c, b) for a, b, c in faces]
    thickness = p["height_mm"] / 1000
    middle = float((points[:, 2].min() + points[:, 2].max()) / 2)
    if abs(float(np.ptp(points[:, 2])) - thickness) > 0.0005:
        raise ValueError(f"{stem}: unexpected mesh thickness")
    points[:, 2] -= middle
    faces = np.array(faces, dtype=np.int32)
    if len(faces) > 2500:
        points, faces = fast_simplification.simplify(points, faces, target_count=2500)
    filename = f"distractor_{stem}.obj"
    with (output / filename).open("w") as obj:
        obj.write("# SimReady Hardware by projectsim, CC BY 4.0; see training/README.md\n")
        obj.writelines(f"v {x:.8g} {y:.8g} {z:.8g}\n" for x, y, z in points)
        obj.writelines(f"f {a+1} {b+1} {c+1}\n" for a, b, c in faces)
    kind = p["kind"]
    width = p["outside_mm" if kind == "washer" else "flats_mm"] / 1000
    shape = ({"inner_diameter": p["bore_mm"] / 1000, "outer_diameter": width}
             if kind == "washer" else {"across_flats": width, "hole": p["diameter_mm"] / 1000})
    return {
        "file": filename, "kind": kind, "source": package, "thickness": thickness,
        "standard": p["standard"], "triangles": len(faces), **shape,
        "colliders": [{"radius": width / 2, "half_height": thickness / 2, "pos": [0, 0, 0],
                       "axis": [0, 0, 1]}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    parts = [convert(args.source, stem, args.out) for stem in STEMS]
    (args.out / "manifest.json").write_text(json.dumps({
        "source": "https://huggingface.co/datasets/projectsim/simready-hardware",
        "revision": REVISION, "license": "CC-BY-4.0", "parts": parts,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
