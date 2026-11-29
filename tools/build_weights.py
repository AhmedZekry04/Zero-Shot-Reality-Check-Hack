"""Assemble local perception and robot-kinematics weights for policy testing."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE_ROOT = ROOT.parent / "reality-check-contestants" / "engine"
ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def minimal_robot_xml(engine_root: Path) -> tuple[str, dict, list[tuple[Path, Path]]]:
    sys.path.insert(0, str(engine_root))
    import mujoco
    from rc_engine.cell import BASE_Z
    from rc_engine.embodiment import GRIPPERFRAME, WRIST_CAMERA, robot_spec

    spec = robot_spec()
    root = ET.fromstring(spec.to_xml())
    assets_root = engine_root / "rc_engine" / "assets"
    meshes = []
    for mesh in spec.meshes:
        if mesh.name == "wrist_mount":
            source = Path(mesh.file)
            folder = "wrist_mount"
        elif mesh.name.startswith("gripper/"):
            source = assets_root / "robotiq_2f140" / "assets" / mesh.file
            folder = "robotiq_2f140"
        else:
            source = assets_root / "ur12e" / "assets" / mesh.file
            folder = "ur12e"
        if not source.is_file():
            raise FileNotFoundError(f"robot mesh missing: {source}")
        meshes.append((source, Path("kinematics") / "meshes" / folder / source.name))
    root.set("model", "ur12e_robotiq_2f140_kinematics")
    base_link = root.find(".//body[@name='base_link']")
    if base_link is None:
        raise RuntimeError("robot specification is missing base_link")
    base_link.set("pos", f"0 0 {BASE_Z:.12g}")
    for child in list(root):
        if child.tag in {"asset", "contact", "equality", "tendon", "actuator", "keyframe"}:
            root.remove(child)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom":
                parent.remove(child)
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    for body in root.iter("body"):
        moving = any(child.tag in {"joint", "freejoint"} for child in body)
        has_inertial = any(child.tag == "inertial" for child in body)
        if moving and not has_inertial:
            body.insert(0, ET.Element("inertial", {
                "pos": "0 0 0",
                "mass": "1",
                "diaginertia": "0.001 0.001 0.001",
            }))
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    if model.site(GRIPPERFRAME).id < 0 or model.camera(WRIST_CAMERA).id < 0:
        raise RuntimeError("minimal kinematics model is missing the palm site or wrist camera")
    metadata = {
        "source": "official rc_engine.embodiment.robot_spec()",
        "arm_joints": list(ARM_JOINTS),
        "palm_site": GRIPPERFRAME,
        "wrist_camera": WRIST_CAMERA,
        "base_position_world_m": [0.0, 0.0, BASE_Z],
        "fk_only": True,
        "meshes": [str(destination) for _, destination in meshes],
    }
    return xml, metadata, meshes


def verify_fk(xml_path: Path, engine_root: Path, samples: int = 1000,
              seed: int = 202607) -> dict:
    sys.path.insert(0, str(engine_root))
    import mujoco
    from rc_engine.cell import BASE_Z
    from rc_engine.embodiment import GRIPPERFRAME, WRIST_CAMERA, robot_spec

    reference_spec = robot_spec()
    reference_spec.body("base_link").pos = [0.0, 0.0, BASE_Z]
    reference = reference_spec.compile()
    candidate = mujoco.MjModel.from_xml_path(str(xml_path))
    reference_data = mujoco.MjData(reference)
    candidate_data = mujoco.MjData(candidate)
    arm = [(int(reference.joint(name).id), int(candidate.joint(name).id)) for name in ARM_JOINTS]
    reference_palm = reference.site(GRIPPERFRAME).id
    candidate_palm = candidate.site(GRIPPERFRAME).id
    reference_camera = reference.camera(WRIST_CAMERA).id
    candidate_camera = candidate.camera(WRIST_CAMERA).id
    reference_qpos = [int(reference.jnt_qposadr[joint]) for joint, _ in arm]
    candidate_qpos = [int(candidate.jnt_qposadr[joint]) for _, joint in arm]
    joint_ranges = np.asarray([reference.jnt_range[joint] for joint, _ in arm])
    rng = np.random.default_rng(seed)
    maximum = {"palm_position_m": 0.0, "palm_angle_deg": 0.0,
               "wrist_position_m": 0.0, "wrist_angle_deg": 0.0}

    def angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
        relative = first.reshape(3, 3).T @ second.reshape(3, 3)
        cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    for _ in range(samples):
        joints = rng.uniform(joint_ranges[:, 0], joint_ranges[:, 1])
        reference_data.qpos[reference_qpos] = joints
        candidate_data.qpos[candidate_qpos] = joints
        mujoco.mj_forward(reference, reference_data)
        mujoco.mj_forward(candidate, candidate_data)
        maximum["palm_position_m"] = max(
            maximum["palm_position_m"],
            float(np.linalg.norm(reference_data.site_xpos[reference_palm]
                                 - candidate_data.site_xpos[candidate_palm])),
        )
        maximum["palm_angle_deg"] = max(
            maximum["palm_angle_deg"],
            angle_degrees(reference_data.site_xmat[reference_palm],
                          candidate_data.site_xmat[candidate_palm]),
        )
        maximum["wrist_position_m"] = max(
            maximum["wrist_position_m"],
            float(np.linalg.norm(reference_data.cam_xpos[reference_camera]
                                 - candidate_data.cam_xpos[candidate_camera])),
        )
        maximum["wrist_angle_deg"] = max(
            maximum["wrist_angle_deg"],
            angle_degrees(reference_data.cam_xmat[reference_camera],
                          candidate_data.cam_xmat[candidate_camera]),
        )
    result = {"samples": samples, "seed": seed, "max_error": maximum}
    if maximum["palm_position_m"] > 1e-6 or maximum["wrist_position_m"] > 1e-6:
        raise RuntimeError(f"position FK tolerance failed: {result}")
    if maximum["palm_angle_deg"] > 1e-4 or maximum["wrist_angle_deg"] > 1e-4:
        raise RuntimeError(f"orientation FK tolerance failed: {result}")
    return result


def camera_geometry(engine_root: Path) -> dict:
    sys.path.insert(0, str(engine_root))
    from rc_engine.cell import side_cameras

    cameras = {}
    for name, (position, axes, fovy) in side_cameras().items():
        x = np.asarray(axes[:3], dtype=np.float64)
        x /= np.linalg.norm(x)
        y = np.asarray(axes[3:], dtype=np.float64)
        y -= x * float(x @ y)
        y /= np.linalg.norm(y)
        rotation = np.column_stack((x, y, np.cross(x, y)))
        focal = 360.0 / (2.0 * np.tan(np.radians(fovy) / 2.0))
        cameras[name] = {
            "position": position,
            "rotation": rotation.tolist(),
            "intrinsics": [focal, focal, 320.0, 180.0],
            "fovy": fovy,
            "resolution": [640, 360],
        }
    return {"source": "official rc_engine.cell.side_cameras()", "cameras": cameras}


def build(output: Path, checkpoint: Path, engine_root: Path, samples: int) -> dict:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"keypoint checkpoint not found: {checkpoint}")
    perception_dir = output / "perception"
    kinematics_dir = output / "kinematics"
    perception_dir.mkdir(parents=True, exist_ok=True)
    kinematics_dir.mkdir(parents=True, exist_ok=True)
    staged_checkpoint = perception_dir / "keypoint_model.pt"
    if checkpoint.resolve() != staged_checkpoint.resolve():
        shutil.copy2(checkpoint, staged_checkpoint)
    for name in ("fixture_geometry.json", "part_geometry.json"):
        shutil.copy2(ROOT / "perception" / name, perception_dir / name)
    shutil.copy2(engine_root / "rc_engine" / "assets" / "fasteners" / "manifest.json",
                 perception_dir / "fastener_manifest.json")
    camera_path = perception_dir / "camera_geometry.json"
    camera_path.write_text(json.dumps(camera_geometry(engine_root), indent=2))
    xml, metadata, meshes = minimal_robot_xml(engine_root)
    for source, destination in meshes:
        target = output / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    model_path = kinematics_dir / "robot.xml"
    model_path.write_text(xml)
    (kinematics_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    fk = verify_fk(model_path, engine_root, samples=samples)
    (kinematics_dir / "fk_check.json").write_text(json.dumps(fk, indent=2))
    (output / "README.md").write_text(
        "# Private perception-expert model snapshot\n\n"
        "This local snapshot is private team material. Do not publish or upload it to a public "
        "model repository without authorization.\n\n"
        "- `kinematics/`: FK-only UR12e, wrist-mount, and Robotiq model metadata, the 1,000-sample "
        "FK check, and source meshes grouped by component. The runtime MJCF omits visual and "
        "collision geoms; the meshes are included for package completeness and are not loaded by FK.\n"
        "- `perception/`: keypoint checkpoint, camera calibration, fixture/part geometry, and "
        "fastener metadata used by the policy.\n"
    )
    return {"weights": str(output), "checkpoint": str(checkpoint), "camera_geometry": str(camera_path), "fk": fk}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "weights_stage")
    parser.add_argument("--engine-root", type=Path, default=Path(
        os.environ.get("RC_ENGINE_ROOT", DEFAULT_ENGINE_ROOT)))
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    print(json.dumps(build(args.output.resolve(), args.checkpoint.resolve(),
                           args.engine_root.resolve(), args.samples), indent=2))


if __name__ == "__main__":
    main()
