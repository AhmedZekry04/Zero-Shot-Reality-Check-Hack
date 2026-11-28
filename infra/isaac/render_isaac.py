"""Re-render recorded MuJoCo expert episodes (record_states.py) in Isaac Sim RTX, with domain randomisation.

Runs inside Isaac Sim's Python (the Modal image in modal_isaac.py). For each episode it opens the
episode's scene USD, replays every recorded step by setting each body's world pose, renders the three
policy cameras (640x360) path-traced (or real-time ray-traced with --mode rt), and writes the frames in
tools/train_bc.py's format: OUT/<task>_partNN.npz with imgs (N, 54, 96, 9) uint8 (wrist|left|right, each
JPEG q90 at 640x360 then bilinear 96x54 exactly like tools/expert.py), props, acts, eps, instr, plus
goals / goal_eps (one goal-view triplet per episode, for the goal-conditioned arches).

    python render_isaac.py --traj /data/traj/bolt_to_tray --usd-root /data/traj/usd --out /data/render/run1 \
        [--mode pt --spp 64 --subframes 4] [--dr 1.0] [--full-res] [--max-episodes N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_common import CAMS, H, PartWriter, W, list_episodes, tint_rgb

ap = argparse.ArgumentParser()
ap.add_argument("--traj", required=True, help="directory of record_states.py episode .npz files")
ap.add_argument("--usd-root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="pt", choices=["pt", "rt"], help="pt: interactive path tracing; rt: real-time RTX")
ap.add_argument("--spp", type=int, default=32, help="path-tracing samples per pixel per subframe")
ap.add_argument("--subframes", type=int, default=2, help="rt_subframes per captured frame")
ap.add_argument("--bounces", type=int, default=4)
ap.add_argument("--dr", type=float, default=1.0, help="domain-randomisation strength (0 = MuJoCo's own look)")
ap.add_argument("--dr-seed", type=int, default=0)
ap.add_argument("--full-res", action="store_true", help="also write 640x360 JPEGs under OUT/full/")
ap.add_argument("--max-episodes", type=int, default=0)
ap.add_argument("--seeds", default="", help="only these seeds, e.g. 100-139")
ap.add_argument("--max-steps", type=int, default=0, help="cap steps per episode (benchmarking)")
ap.add_argument("--part-size", type=int, default=25, help="episodes per output npz")
ap.add_argument("--shard", default="0/1", help="i/n: render every n-th episode starting at i")
a = ap.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "PathTracing" if a.mode == "pt" else "RaytracedLighting",
                     "width": 640, "height": 360, "anti_aliasing": 3 if a.mode == "rt" else 0})

import carb
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

s = carb.settings.get_settings()
if a.mode == "pt":
    s.set("/rtx/rendermode", "PathTracing")
    s.set("/rtx/pathtracing/spp", a.spp)
    s.set("/rtx/pathtracing/totalSpp", a.spp * a.subframes)
    s.set("/rtx/pathtracing/maxBounces", a.bounces)
    s.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", a.bounces)
    s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    s.set("/rtx/pathtracing/adaptiveSampling/enabled", False)
else:
    s.set("/rtx/rendermode", "RaytracedLighting")
s.set("/rtx/post/aa/op", 3)
s.set("/omni/replicator/RTSubframes", a.subframes)
s.set("/app/asyncRendering", False)
s.set("/rtx/post/tonemap/op", 2)  # ACES-ish; neutral exposure
s.set("/rtx/post/histogram/enabled", False)


class Scene:
    def __init__(self, usd_path: str):
        ctx = omni.usd.get_context()
        ctx.open_stage(usd_path)
        while ctx.get_stage_loading_status()[2] > 0:
            app.update()
        for _ in range(5):
            app.update()
        self.stage = ctx.get_stage()
        self.body_ops = {}
        for prim in self.stage.GetPrimAtPath("/World/Bodies").GetChildren():
            ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
            self.body_ops[int(prim.GetName()[1:4])] = (ops[0].GetAttr(), ops[1].GetAttr())
        self.cams = {}
        for prim in self.stage.Traverse():
            if prim.IsA(UsdGeom.Camera) and prim.GetName().startswith("cam_"):
                self.cams[prim.GetName()[4:]] = prim
        self.rps = [rep.create.render_product(str(self.cams[c].GetPath()), (W, H)) for c in CAMS]
        self.anns = []
        for rp in self.rps:
            ann = rep.AnnotatorRegistry.get_annotator("rgb")
            ann.attach([rp])
            self.anns.append(ann)
        self.mats = {}
        for prim in self.stage.GetPrimAtPath("/World/Looks").GetChildren():
            sh = UsdShade.Shader(self.stage.GetPrimAtPath(f"{prim.GetPath()}/Surface"))
            tx = self.stage.GetPrimAtPath(f"{prim.GetPath()}/Tex")
            self.mats[prim.GetName()] = (sh, UsdShade.Shader(tx) if tx else None, sh.GetInput("roughness").Get())
        self.lights = sorted((p for p in self.stage.GetPrimAtPath("/World/Lights").GetChildren()
                              if p.IsA(UsdLux.DistantLight)), key=lambda p: p.GetName())
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Lights/dome"))
        self.dome_xf = UsdGeom.Xformable(self.dome.GetPrim())
        self.dome_rot = self.dome_xf.AddRotateZOp()
        self.rooms = {p.GetName(): p for p in self.stage.GetPrimAtPath("/World/Rooms").GetChildren()}

    def close(self):
        for ann, rp in zip(self.anns, self.rps):
            ann.detach([rp])
            rp.destroy()

    def set_bodies(self, xpos, xquat):
        with Sdf.ChangeBlock():
            for i, (t, o) in self.body_ops.items():
                t.Set(Gf.Vec3d(*map(float, xpos[i])))
                o.Set(Gf.Quatd(*map(float, xquat[i])))

    def render(self) -> list[np.ndarray]:
        rep.orchestrator.step(rt_subframes=a.subframes, delta_time=0.0, pause_timeline=True)
        return [np.asarray(ann.get_data())[..., :3].copy() for ann in self.anns]


def apply_episode(sc: Scene, ep, rng, dr: float):
    """The episode's recorded MuJoCo variation, then Isaac-side randomisation scaled by `dr`."""
    import mj2usd

    mat_rgba = ep["mat_rgba"]
    for name, (sh, tx, rough0) in sc.mats.items():
        if not name.startswith("m"):
            continue
        mid = int(name[1:4])
        rgba = mat_rgba[mid].astype(float).copy()
        big = "table" in name or "room_" in name
        rgba[:3] = np.clip(rgba[:3] * tint_rgb(rng, dr, 0.15 if big else 0.05, 0.35 if big else 0.12), 0, 1)
        col = Gf.Vec3f(*rgba[:3].tolist())
        if tx is not None:
            tx.GetInput("scale").Set(Gf.Vec4f(*rgba[:3].tolist(), 1.0))
        else:
            sh.GetInput("diffuseColor").Set(col)
        sh.GetInput("roughness").Set(float(np.clip(rough0 + rng.uniform(-0.2, 0.2) * dr, 0.05, 1.0)))
    for i, prim in enumerate(sc.lights):
        lt = UsdLux.DistantLight(prim)
        d = ep["light_dir"][i].astype(float)
        if dr > 0 and i == 0:
            d = d + rng.normal(0, 0.25 * dr, 3)
            d[2] = -abs(d[2]) - 0.3
        mj2usd.set_distant(lt, d, ep["light_diffuse"][i], bool(ep["light_active"][i]))
        if i == 0 and dr > 0:
            lt.GetIntensityAttr().Set(lt.GetIntensityAttr().Get() * float(np.exp(rng.uniform(-0.6, 0.5) * dr)))
            lt.GetColorAttr().Set(Gf.Vec3f(*np.clip(tint_rgb(rng, dr, 0.12, 0.0), 0, 1).tolist()))
    amb = float(np.mean(ep["ambient"]))
    sc.dome.GetIntensityAttr().Set(mj2usd.DOME_SCALE * 1000.0 * amb * float(np.exp(rng.uniform(-0.8, 0.6) * dr)))
    sc.dome_rot.Set(float(90.0 * int(ep["sky_turns"]) + rng.uniform(0, 360) * min(dr, 1.0)))
    room = str(ep["room"])
    if dr > 0 and rng.random() < 0.3 * dr:
        room = str(rng.choice(sorted(sc.rooms)))
    for name, prim in sc.rooms.items():
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("inherited" if name == room else "invisible")
    for i, c in enumerate(CAMS):
        prim = sc.cams[c]
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        ops[0].GetAttr().Set(Gf.Vec3d(*map(float, ep["cam_pos"][i])))
        ops[1].GetAttr().Set(Gf.Quatd(*map(float, ep["cam_quat"][i])))
        mj2usd.set_intrinsics(UsdGeom.Camera(prim), float(ep["cam_fovy"][i]))


def main():
    files, _ = list_episodes(a.traj, a.shard, a.max_episodes, a.seeds)
    writer = PartWriter(a.out, a.shard, a.part_size, a.full_res)
    rng = np.random.default_rng([a.dr_seed, writer.shard])
    scene, key = None, None
    for k, path in enumerate(files):
        ep = dict(np.load(path))
        if str(ep["scene"]) != key:
            if scene is not None:
                scene.close()
            key = str(ep["scene"])
            scene = Scene(os.path.join(a.usd_root, key, "scene.usdc"))
            for _ in range(3):  # warm up (shader compile, BVH)
                scene.render()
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
    writer.finish(renderer="isaac", mode=a.mode, spp=a.spp, subframes=a.subframes, dr=a.dr)
    if scene is not None:
        scene.close()


try:
    main()
finally:
    app.close()
