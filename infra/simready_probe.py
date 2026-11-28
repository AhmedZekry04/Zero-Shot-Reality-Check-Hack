"""Compare a SimReady M30 bolt in MuJoCo and a CPU path tracer, outside judging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def export(usd: Path, out: Path) -> None:
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(usd))
    visual = UsdGeom.Mesh(stage.GetPrimAtPath("/part/visual"))
    xform = UsdGeom.XformCache().GetLocalToWorldTransform(visual.GetPrim())
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    vertices = [xform.Transform(p) * scale for p in visual.GetPointsAttr().Get()]
    if set(visual.GetFaceVertexCountsAttr().Get()) != {3}:
        raise ValueError("expected a triangulated SimReady visual mesh")
    indices = visual.GetFaceVertexIndicesAttr().Get()
    y_mid = (min(p[2] for p in vertices) + max(p[2] for p in vertices)) / 2
    floor = min(p[1] for p in vertices)
    with (out / "bolt.obj").open("w") as obj:
        for x, y, z in vertices:
            obj.write(f"v {x:.8f} {y_mid-z:.8f} {y-floor:.8f}\n")
        for a, b, c in zip(indices[::3], indices[1::3], indices[2::3], strict=True):
            obj.write(f"f {a + 1} {b + 1} {c + 1}\n")
    preview = UsdShade.Shader(stage.GetPrimAtPath("/part/looks/stainless_steel/preview"))
    material = {prop: preview.GetInput(prop).Get() for prop in ("diffuseColor", "metallic", "roughness")}
    material["diffuseColor"] = list(material["diffuseColor"])
    (out / "material.json").write_text(json.dumps(material, indent=2))
    print(f"Exported {len(vertices)} vertices and {len(indices) // 3} triangles in metres")


def raster(out: Path) -> None:
    import mujoco
    from PIL import Image

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <visual><global offwidth="640" offheight="480"/><quality shadowsize="1024"/></visual>
      <asset>
        <mesh name="bolt" file="bolt.obj"/>
        <material name="steel" rgba=".54 .57 .59 1" shininess=".7" specular=".8"/>
      </asset>
      <worldbody>
        <geom type="plane" size="1 1 .1" rgba=".22 .24 .25 1"/>
        <geom type="mesh" mesh="bolt" material="steel"/>
        <camera name="probe" pos=".18 -.25 .155" xyaxes=".81 .58 0 -.25 .35 .90" fovy="31"/>
        <light pos="-.12 -.10 .28" dir=".12 .10 -.28" diffuse=".85 .83 .80"/>
        <light pos=".18 .12 .20" dir="-.18 -.12 -.20" diffuse=".4 .46 .51"/>
      </worldbody>
    </mujoco>
    """, {"bolt.obj": (out / "bolt.obj").read_bytes()})
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 480, 640) as renderer:
        renderer.update_scene(data, camera="probe")
        Image.fromarray(renderer.render()).save(out / "mujoco.png")
    print(f"MuJoCo {mujoco.__version__} rendered {out / 'mujoco.png'}")


def pathtrace(out: Path, spp: int) -> None:
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    transform = mi.ScalarTransform4f
    material = json.loads((out / "material.json").read_text())
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6},
        "sensor": {
            "type": "perspective", "fov": 40,
            "to_world": transform.look_at(origin=[.18, -.25, .155], target=[0, 0, .02], up=[0, 0, 1]),
            "film": {"type": "hdrfilm", "width": 640, "height": 480},
        },
        "bolt": {
            "type": "obj", "filename": str(out / "bolt.obj"),
            "bsdf": {"type": "principled", "metallic": material["metallic"],
                     "roughness": material["roughness"],
                     "base_color": {"type": "rgb", "value": material["diffuseColor"]}},
        },
        "bench": {
            "type": "rectangle", "to_world": transform.scale([1, 1, 1]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [.22, .24, .25]}},
        },
        "light": {
            "type": "rectangle",
            "to_world": transform.translate([-.14, -.10, .24]) @ transform.rotate([1, 0, 0], 165)
                        @ transform.scale([.13, .08, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [12, 11, 10]}},
        },
        "fill": {"type": "constant", "radiance": {"type": "rgb", "value": [.34, .42, .52]}},
    })
    mi.util.write_bitmap(str(out / "pathtrace.png"), mi.render(scene, spp=spp, seed=0))
    print(f"Mitsuba {mi.__version__} rendered {out / 'pathtrace.png'} at {spp} samples/pixel")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "raster", "pathtrace"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--spp", type=int, default=64)
    args = parser.parse_args()
    if args.mode == "export":
        if args.usd is None:
            parser.error("export requires --usd")
        args.out.mkdir(parents=True, exist_ok=True)
        export(args.usd, args.out)
    elif args.mode == "raster":
        raster(args.out)
    else:
        pathtrace(args.out, args.spp)


if __name__ == "__main__":
    main()
