"""Stage the practice cell's static geometry into an external policy weights bundle."""
import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sys
from xml.etree import ElementTree as ET


def stage(pack: Path, destination: Path) -> None:
    sys.path.insert(0, str(pack / "engine"))
    from rc_engine import embodiment
    from rc_engine.tasks import tabletop

    from policy.scene_model import PARTS

    spec = embodiment.robot_spec()
    tabletop._room(spec)
    tabletop.add_fixture(spec)
    spec.body("fixture").pos = [10, 0, 0]
    for i, sku in enumerate(PARTS, 1):
        part = tabletop.TaskPart(sku, tabletop.KIT[sku], tabletop.Spawn((10, i)))
        tabletop._add_part(spec, part)
        body = spec.body(part.body)
        spec.delete(spec.joint(f"{part.body}_free"))
        body.name = sku
        body.mocap = True
        body.pos = [10, i, 0]

    xml = ET.fromstring(spec.to_xml())
    compiler = xml.find("compiler")
    meshdir = compiler.attrib.pop("meshdir", "")
    texturedir = compiler.attrib.pop("texturedir", "")
    assets = destination / "assets"
    assets.mkdir(parents=True, exist_ok=False)
    for item in xml.findall("./asset/*[@file]"):
        source = Path(item.attrib["file"])
        if not source.is_absolute():
            if item.attrib["name"].startswith(embodiment.GRIPPER_PREFIX):
                source = Path(embodiment.GRIPPER_XML).parent / meshdir / source
            else:
                folder = meshdir if item.tag == "mesh" else texturedir
                source = Path(embodiment.UR12E_XML).parent / folder / source
        digest = sha256(source.read_bytes()).hexdigest()[:16]
        name = f"{digest}-{source.name}"
        copyfile(source, assets / name)
        item.set("file", f"assets/{name}")

    for robot, path in (("ur12e", embodiment.UR12E_XML), ("robotiq_2f140", embodiment.GRIPPER_XML)):
        for notice in Path(path).parent.glob("LICENSE*"):
            copyfile(notice, destination / f"{robot}-{notice.name}")
    ET.ElementTree(xml).write(destination / "scene.xml", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    stage(args.pack.resolve(), args.weights_dir.resolve() / "scene")


if __name__ == "__main__":
    main()
