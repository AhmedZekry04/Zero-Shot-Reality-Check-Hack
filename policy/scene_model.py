"""Collision-only UR12e cell in a table-height world frame."""
import os
from pathlib import Path

import mujoco
import numpy as np

from .skills import JOINT_LIMITS, JOINT_OFFSETS, JOINT_ROTATIONS, TABLE_Z, TOOL_MOUNT_YAW, yaw

ASSETS = Path(__file__).with_name("scene_assets")
WORLD_FROM_BASE = np.array([0., 0., -TABLE_Z])  # table is 187 mm below base_link
BOX = mujoco.mjtGeom.mjGEOM_BOX
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
BORES = {"bore_m16": (.0072, .0035, .010, .060),
         "bore_m24": (.0072, .086, .014, .040),
         "bore_m30": (.0072, -.0825, .0175, .010)}
POCKETS = {"hex_m24": (.07735, -.0825, .041, .105),
           "hex_m30": (.07735, .0775, .051, .102),
           "hex_m36": (.07735, -.005, .060, .100)}
PARTS = {
    "bolt_m16x50": (.016, .050, .010, .024),
    "bolt_m24x70": (.024, .070, .015, .036),
    "bolt_m30x100": (.030, .100, .0187, .046),
    "nut_m24": (.036, .0215),
    "nut_m30": (.046, .0256),
    "nut_m36": (.055, .031),
    "washer_m33": (.060, .005),
}


def quaternion(rotation):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=float).ravel())
    return quat


def _box(body, name, x, y, z, **kwargs):
    intervals = np.array([x, y, z])
    return body.add_geom(name=name, type=BOX, pos=intervals.mean(axis=1),
                         size=np.diff(intervals, axis=1)[:, 0] / 2, **kwargs)


def _fixture(fixture):
    _box(fixture, "tray_floor", (-.125, -.026), (-.115, .115), (0, .004))
    _box(fixture, "tray_end", (-.125, -.121), (-.115, .115), (.004, .022))
    for i, y in enumerate(((-.115, -.111), (.111, .115))):
        _box(fixture, f"tray_wall_{i}", (-.121, -.026), y, (.004, .022))
    # Rectangular approximations to the recesses; exact seat centres and floors are independent.
    recess = [(x, y, r, floor) for x, y, r, floor in BORES.values()]
    recess.extend((x, y, width / np.sqrt(3), floor) for x, y, width, floor in POCKETS.values())
    xs = sorted({-.026, .125, *(x + s * r for x, _, r, _ in recess for s in (-1, 1))})
    ys = sorted({-.115, .115, *(y + s * r for _, y, r, _ in recess for s in (-1, 1))})
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
            top = min((floor for x, y, r, floor in recess
                       if abs((x0 + x1) / 2 - x) < r and abs((y0 + y1) / 2 - y) < r), default=.115)
            _box(fixture, f"fixture_{i}_{j}", (x0, x1), (y0, y1), (0, top))


def _fastener(body, sku, dims):
    if sku.startswith("bolt_"):
        diameter, length, head, flats = dims
        orient = quaternion(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
        body.add_geom(name=f"{sku}_shank", type=CYLINDER, size=[diameter / 2, length / 2, 0],
                      pos=[-head / 2, 0, 0], quat=orient)
        body.add_geom(name=f"{sku}_head", type=CYLINDER, size=[flats / np.sqrt(3), head / 2, 0],
                      pos=[length / 2, 0, 0], quat=orient)
    else:
        width, height = dims
        radius = width / np.sqrt(3) if sku.startswith("nut_") else width / 2
        body.add_geom(name=f"{sku}_body", type=CYLINDER, size=[radius, height / 2, 0])


def load_scene_model():
    """Load the optional weights-side scene, or build the independent collision model."""
    scene = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "scene" / "scene.xml"
    if scene.exists():
        model = mujoco.MjModel.from_xml_path(str(scene))
        if not np.allclose(model.body("base_link").pos, WORLD_FROM_BASE, atol=1e-8, rtol=0):
            raise ValueError(f"{scene}: expected base_link 187 mm above the table frame")
        if (not np.array_equal(model.jnt_qposadr[:6], np.arange(6))
                or not np.array_equal(model.jnt_dofadr[:6], np.arange(6))
                or not np.allclose(model.jnt_range[:6, 1], JOINT_LIMITS)):
            raise ValueError(f"{scene}: unexpected UR12e arm joint layout")
        model.site("gripper/grasp_site")
        for name in ("forearm_collision", "wrist_3_collision"):
            model.geom(name)
        for name in ("fixture", *PARTS):
            if model.body_mocapid[model.body(name).id] < 0:
                raise ValueError(f"{scene}: {name} must be a mocap body")
        print("[scene_model] weights organizer scene", flush=True)
        return model
    print("[scene_model] independent primitive scene", flush=True)
    return _primitive_model()


def _primitive_model():
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    world = spec.worldbody
    world.add_geom(name="table", type=BOX, pos=[.621, .0361, -.1597 / 2],
                   size=[1.0639 / 2, 2.5473 / 2, .1597 / 2])
    height = WORLD_FROM_BASE[2] + .802
    world.add_geom(name="pedestal_column", type=BOX, pos=[0., 0., height / 2 - .802],
                   size=[.076, .076, height / 2])
    world.add_geom(name="pedestal_disc", type=CYLINDER, pos=[.0537, -.0214, -.802 + .135 / 2],
                   size=[.4053, .135 / 2, 0])
    body = world.add_body(name="base_link", pos=WORLD_FROM_BASE, quat=quaternion(yaw(np.pi)))
    meshes = ("base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3")
    geometry = (
        ([0, 0, 0], [0, 0, 0, 1]), ([0, 0, 0], [0, 0, 0, 1]),
        ([0, 0, .1762], [.5, .5, -.5, -.5]), ([0, 0, .0393], [.5, .5, -.5, -.5]),
        ([0, 0, -.135], [.7071, .7071, 0, 0]), ([0, 0, -.12], [1, 0, 0, 0]),
        ([0, -.0005, -.1168], [.7071, .7071, 0, 0]),
    )
    for j, (mesh, (position, rotation)) in enumerate(zip(meshes, geometry, strict=True)):
        spec.add_mesh(name=mesh, file=str(ASSETS / "ur12e" / f"{mesh}.stl"))
        if j:
            body = body.add_body(name=mesh, pos=JOINT_OFFSETS[j - 1],
                                 quat=quaternion(JOINT_ROTATIONS[j - 1]))
            limit = JOINT_LIMITS[j - 1]
            body.add_joint(name=f"arm_{j}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                           range=[-limit, limit])
        body.add_geom(name=f"{mesh}_shell", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                      pos=position, quat=rotation, contype=int(mesh not in ("forearm", "wrist3")),
                      conaffinity=int(mesh not in ("forearm", "wrist3")))
    spec.body("forearm").add_geom(name="forearm_collision", type=CAPSULE,
        fromto=[-.08, 0, .04, -.48, 0, .04], size=[.048, 0, 0], mass=0.)
    body.add_geom(name="wrist_3_collision", type=CYLINDER, pos=[0, 0, -.025],
                  size=[.045, .025, 0], mass=0.)
    spacer = .0244
    body.add_geom(name="coupling", type=CYLINDER, pos=[0, 0, spacer / 2],
                  size=[.0315, spacer / 2, 0], mass=0.)
    mount = body.add_frame(pos=[0, 0, spacer], quat=quaternion(yaw(TOOL_MOUNT_YAW)))
    gripper = mujoco.MjSpec.from_file(str(ASSETS / "robotiq_2f140" / "2f140.xml"))
    spec.attach(gripper, prefix="gripper/", frame=mount)
    _fixture(world.add_body(name="fixture", mocap=True, pos=[10, 0, 0]))
    for i, (sku, dims) in enumerate(PARTS.items(), 1):
        _fastener(world.add_body(name=sku, mocap=True, pos=[10, i, 0]), sku, dims)
    return spec.compile()
