"""Path-traced re-render of recorded MuJoCo expert episodes with Blender Cycles (OptiX on RTX GPUs).

Same inputs/outputs as render_isaac.py (scene USD from mj2usd.py + episode npz from record_states.py ->
tools/train_bc.py npz), for hosts where Isaac Sim's Vulkan RTX renderer cannot run (e.g. Modal's gVisor
sandbox). Cycles is a unidirectional path tracer; OptiX uses the GPU's RT cores.

    python render_cycles.py --traj /data/traj/bolt_to_tray --usd-root /data/traj/usd --out /data/render/v1 \
        [--spp 32 --bounces 4 --device gpu] [--dr 1.0] [--full-res] [--max-episodes N] [--shard i/n]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_common import CAMS, H, PartWriter, W, list_episodes, tint_rgb

ap = argparse.ArgumentParser()
ap.add_argument("--traj", required=True)
ap.add_argument("--usd-root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--spp", type=int, default=32)
ap.add_argument("--bounces", type=int, default=4)
ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
ap.add_argument("--denoise", type=int, default=1)
ap.add_argument("--dr", type=float, default=1.0, help="domain-randomisation strength (0 = MuJoCo's own look)")
ap.add_argument("--dr-seed", type=int, default=0)
ap.add_argument("--full-res", action="store_true")
ap.add_argument("--max-episodes", type=int, default=0)
ap.add_argument("--seeds", default="", help="only these seeds, e.g. 100-139")
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--part-size", type=int, default=25)
ap.add_argument("--shard", default="0/1")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])

# MuJoCo light units -> Cycles: sun W/m^2 per unit diffuse, world strength per unit headlight ambient.
SUN_K, WORLD_K = 4.2, 1.6
TMP = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"


def setup_cycles():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    backend = "CPU"
    if a.device == "gpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == kind]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    backend = kind
                    break
            except TypeError:
                continue
        cy.device = "GPU" if backend != "CPU" else "CPU"
    cy.samples = a.spp
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = bool(a.denoise)
    cy.denoiser = "OPTIX" if backend == "OPTIX" else "OPENIMAGEDENOISE"
    if backend == "CUDA" and hasattr(cy, "denoising_use_gpu"):
        cy.denoising_use_gpu = True
    cy.max_bounces = a.bounces
    cy.diffuse_bounces = min(3, a.bounces)
    cy.glossy_bounces = a.bounces
    cy.transmission_bounces = a.bounces
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.sample_clamp_indirect = 10.0
    cy.use_light_tree = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.render.use_persistent_data = True  # keep BVH/shaders between frames: only transforms change
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 0
    sc.view_settings.view_transform = "Standard"  # MuJoCo writes display-referred colours; no AgX/Filmic curve
    sc.render.film_transparent = False
    return backend


class Scene:
    def __init__(self, usd_dir: str):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.backend = setup_cycles()
        bpy.ops.wm.usd_import(filepath=os.path.join(usd_dir, "scene.usdc"), import_lights=False)
        objs = bpy.data.objects
        self.bodies = {int(o.name[1:4]): o for o in objs
                       if o.type == "EMPTY" and o.name[:1] == "b" and o.name[1:4].isdigit()}
        for o in self.bodies.values():
            o.rotation_mode = "QUATERNION"
        self.cams = {o.name[4:]: o for o in objs if o.type == "CAMERA" and o.name.startswith("cam_")}
        for o in self.cams.values():
            o.data.sensor_fit = "VERTICAL"
            o.data.clip_start = 0.01
        rooms = objs.get("Rooms")
        self.rooms = {c.name: [c, *c.children_recursive] for c in (rooms.children if rooms else [])}
        for objs_ in self.rooms.values():  # rooms are closed boxes: like MuJoCo, let sun/sky light through them
            for o in objs_:
                o.visible_shadow = o.visible_diffuse = o.visible_glossy = o.visible_transmission = False
        self.mats = {}
        for m in bpy.data.materials:
            nt = m.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
            if bsdf is None:
                continue
            base = bsdf.inputs["Base Color"]
            tint = None
            if base.is_linked:  # textured: texture * tint (MuJoCo multiplies texture by material rgba)
                img = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
                src = img.outputs["Color"] if img else base.links[0].from_socket
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
                mix.inputs["Factor"].default_value = 1.0
                nt.links.new(src, mix.inputs["A"])
                nt.links.new(mix.outputs["Result"], base)
                tint = mix.inputs["B"]
            self.mats[m.name] = (bsdf, tint, tuple(base.default_value), bsdf.inputs["Roughness"].default_value)
        self.suns = []
        self.world = bpy.data.worlds.new("sky")
        bpy.context.scene.world = self.world
        nt = self.world.node_tree
        nt.nodes.clear()
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(os.path.join(usd_dir, "sky.png"))
        mapping = nt.nodes.new("ShaderNodeMapping")
        coord = nt.nodes.new("ShaderNodeTexCoord")
        self.bg = nt.nodes.new("ShaderNodeBackground")
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], self.bg.inputs["Color"])
        nt.links.new(self.bg.outputs["Background"], out.inputs["Surface"])
        mapping.inputs["Scale"].default_value = (1.0, -1.0, 1.0)
        self.sky_rot = mapping.inputs["Rotation"]

    def set_bodies(self, xpos, xquat):
        for i, o in self.bodies.items():
            o.matrix_world = Matrix.LocRotScale(Vector(xpos[i].tolist()), Quaternion(xquat[i].tolist()), None)

    def render(self) -> list[np.ndarray]:
        sc = bpy.context.scene
        frames = []
        for c in CAMS:
            sc.camera = self.cams[c]
            sc.render.filepath = os.path.join(TMP, f"rc_{os.getpid()}_{c}.png")
            bpy.ops.render.render(write_still=True)
            frames.append(np.asarray(Image.open(sc.render.filepath).convert("RGB")))
        return frames


def apply_episode(sc: Scene, ep, rng, dr: float):
    """Recorded MuJoCo per-episode variation, then renderer-side randomisation scaled by `dr`."""
    mat_rgba = ep["mat_rgba"]
    for name, (bsdf, tint, base0, rough0) in sc.mats.items():
        if name[:1] == "m" and name[1:4].isdigit():
            rgba = mat_rgba[int(name[1:4])].astype(float)
        else:
            rgba = np.array(base0, float)
        big = "table" in name or "room_" in name
        col = np.clip(rgba[:3] * tint_rgb(rng, dr, 0.15 if big else 0.05, 0.35 if big else 0.12), 0, 1)
        (tint if tint is not None else bsdf.inputs["Base Color"]).default_value = (*col.tolist(), 1.0)
        bsdf.inputs["Roughness"].default_value = float(np.clip(rough0 + rng.uniform(-0.2, 0.2) * dr, 0.05, 1.0))
    for o in sc.suns:
        bpy.data.objects.remove(o, do_unlink=True)
    sc.suns = []
    for i in range(len(ep["light_dir"])):
        if not bool(ep["light_active"][i]):
            continue
        d = ep["light_dir"][i].astype(float)
        strength = SUN_K * float(np.mean(ep["light_diffuse"][i]))
        color = (1.0, 1.0, 1.0)
        if dr > 0 and i == 0:
            d = d + rng.normal(0, 0.25 * dr, 3)
            d[2] = -abs(d[2]) - 0.3
            strength *= float(np.exp(rng.uniform(-0.6, 0.5) * dr))
            color = tuple(np.clip(tint_rgb(rng, dr, 0.12, 0.0), 0, 1).tolist())
        lt = bpy.data.lights.new(f"sun{i}", "SUN")
        lt.energy, lt.color, lt.angle = strength, color, math.radians(3.0 + 10.0 * rng.random() * dr)
        o = bpy.data.objects.new(f"sun{i}", lt)
        bpy.context.scene.collection.objects.link(o)
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Vector(d.tolist()).normalized().to_track_quat("-Z", "Y")
        sc.suns.append(o)
    sc.bg.inputs["Strength"].default_value = WORLD_K * float(np.mean(ep["ambient"])) * float(
        np.exp(rng.uniform(-0.8, 0.6) * dr))
    sc.sky_rot.default_value[2] = -math.radians(90.0 * int(ep["sky_turns"]) + rng.uniform(0, 360) * min(dr, 1.0))
    room = str(ep["room"])
    if dr > 0 and sc.rooms and rng.random() < 0.3 * dr:
        room = str(rng.choice(sorted(sc.rooms)))
    for name, objs in sc.rooms.items():
        for o in objs:
            o.hide_render = name != room
    for i, c in enumerate(CAMS):
        o = sc.cams[c]
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.rotation_mode = "QUATERNION"
        o.location = Vector(ep["cam_pos"][i].tolist())
        o.rotation_quaternion = Quaternion(ep["cam_quat"][i].tolist())
        o.data.angle_y = math.radians(float(ep["cam_fovy"][i]))


def main():
    files, _ = list_episodes(a.traj, a.shard, a.max_episodes, a.seeds)
    writer = PartWriter(a.out, a.shard, a.part_size, a.full_res)
    rng = np.random.default_rng([a.dr_seed, writer.shard])
    scene, key = None, None
    for k, path in enumerate(files):
        ep = dict(np.load(path))
        if str(ep["scene"]) != key:
            key = str(ep["scene"])
            scene = Scene(os.path.join(a.usd_root, key))
            print(f"scene {key}: backend {scene.backend}", flush=True)
        apply_episode(scene, ep, rng, a.dr)
        n = len(ep["acts"]) if not a.max_steps else min(a.max_steps, len(ep["acts"]))
        full = writer.full_dir(ep)
        scene.set_bodies(ep["goal_xpos"], ep["goal_xquat"])
        goal = scene.render()
        writer.save_full(full, "goal_", goal)
        te = time.time()
        steps = []
        for t in range(n):
            scene.set_bodies(ep["xpos"][t], ep["xquat"][t])
            steps.append(scene.render())
            writer.save_full(full, f"{t:04d}_", steps[-1])
        print(f"[{k + 1}/{len(files)}]", end=" ")
        writer.add(ep, goal, steps, time.time() - te)
    writer.finish(renderer="cycles", backend=scene.backend if scene else None, spp=a.spp, bounces=a.bounces,
                  dr=a.dr, denoise=a.denoise)


main()
