"""Export a compiled MuJoCo scene (the rc_engine cell) to USD for RTX rendering in Isaac Sim.

Only what the cameras see is exported: geoms in groups 0-2 (and the hidden rooms, group 5), with their
materials and textures, the lights, the three policy cameras and the sky. Every MuJoCo body becomes one
flat Xform under /World/Bodies whose world pose is overwritten per step from recorded xpos/xquat, so no
physics or articulation runs in Isaac: it is a kinematic replay of the MuJoCo state.

    export_scene(model, data, "/out/scene_abc/")   # writes scene.usdc + textures/*.png

Needs mujoco, numpy, pillow and usd-core (pxr); not Isaac.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

POLICY_CAMERAS = ("wrist", "left", "right")
ROOM_NAMES = ("workshop", "office", "industrial_bay", "real_cell")
VISIBLE_GROUPS = (0, 1, 2)
HIDDEN_ROOM_GROUP = 5
IMG_W, IMG_H = 640, 360
# MuJoCo light diffuse (0-1, no exposure) -> RTX intensity. Tuned so the path-traced cell has roughly the
# brightness of the MuJoCo frames; the renderer randomises around these.
DISTANT_SCALE = 3.0
DOME_SCALE = 1.2


def safe(name: str, fallback: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name or "")
    return (s if s and not s[0].isdigit() else f"_{s}") if s else fallback


def body_path(m: mujoco.MjModel, b: int) -> str:
    return f"/World/Bodies/b{b:03d}_{safe(m.body(b).name, 'world' if b == 0 else 'body')}"


def room_of(name: str) -> str | None:
    for room in ROOM_NAMES:
        if name.startswith(f"room_{room}_"):
            return room
    return None


def scene_key(m: mujoco.MjModel) -> str:
    """Identifies the geometry: the same key means the same USD can replay the episode."""
    h = hashlib.sha1()
    for arr in (m.geom_type, m.geom_dataid, m.geom_bodyid, m.geom_size, m.geom_pos, m.geom_quat, m.mesh_vertnum,
                m.cam_bodyid):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("|".join(m.body(b).name for b in range(m.nbody)).encode())
    return h.hexdigest()[:12]


def visible_geoms(m: mujoco.MjModel) -> list[int]:
    out = []
    for g in range(m.ngeom):
        grp = int(m.geom_group[g])
        name = m.geom(g).name
        if grp in VISIBLE_GROUPS or (grp == HIDDEN_ROOM_GROUP and room_of(name)):
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            if rgba[3] > 0.01 and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                out.append(g)
    return out


# ----------------------------------------------------------------------------------------- geometry
def _box_mesh(size, repeat, uniform):
    """24-vertex box with per-face UVs (MuJoCo-style: uniform -> metres x repeat, else 0..1 x repeat)."""
    sx, sy, sz = size
    faces = [  # (normal axis, sign, u axis, v axis)
        (0, 1, 1, 2), (0, -1, 1, 2), (1, 1, 0, 2), (1, -1, 0, 2), (2, 1, 0, 1), (2, -1, 0, 1)]
    pts, uvs, nrm, idx = [], [], [], []
    half = np.array([sx, sy, sz])
    for ax, sgn, ua, va in faces:
        base = len(pts)
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        if sgn < 0:
            corners = corners[::-1]
        for cu, cv in corners:
            p = np.zeros(3)
            p[ax], p[ua], p[va] = sgn * half[ax], cu * half[ua], cv * half[va]
            if ax == 1:  # keep counter-clockwise winding seen from outside
                p[ua] = -p[ua]
            pts.append(p)
            n = np.zeros(3)
            n[ax] = sgn
            nrm.append(n)
            if uniform:
                uvs.append((p[ua] * repeat[0], p[va] * repeat[1]))
            else:
                uvs.append(((cu + 1) / 2 * repeat[0], (cv + 1) / 2 * repeat[1]))
        idx += [base, base + 1, base + 2, base + 3]
    return np.array(pts), [4] * 6, idx, np.array(nrm), np.array(uvs)


def _define_mesh(stage, path, points, counts, indices, normals=None, normal_interp="faceVarying", st=None,
                 st_interp="faceVarying", st_indices=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([int(c) for c in counts]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in indices]))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
        mesh.SetNormalsInterpolation(normal_interp)
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, st_interp)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
        if st_indices is not None:
            pv.SetIndices(Vt.IntArray([int(i) for i in st_indices]))
    pts = np.asarray(points)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())])
    return mesh


def _mjmesh(stage, path, m, mid, repeat):
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    verts = m.mesh_vert[va:va + vn]
    faces = m.mesh_face[fa:fa + fn]
    na, nn = m.mesh_normaladr[mid], m.mesh_normalnum[mid]
    normals = None
    if nn > 0:
        fnrm = m.mesh_facenormal[fa:fa + fn]
        normals = m.mesh_normal[na:na + nn][fnrm.reshape(-1)]
    st = None
    ta = m.mesh_texcoordadr[mid]
    if ta >= 0 and m.mesh_texcoordnum[mid] > 0:
        tc = m.mesh_texcoord[ta:ta + m.mesh_texcoordnum[mid]].copy()
        tc[:, 1] = 1.0 - tc[:, 1]  # MuJoCo stores v flipped (image row order)
        tc *= np.asarray(repeat, np.float32)
        st = tc[m.mesh_facetexcoord[fa:fa + fn].reshape(-1)]
    return _define_mesh(stage, path, verts, [3] * fn, faces.reshape(-1), normals, "faceVarying", st, "faceVarying")


def _set_local(prim, pos, quat_wxyz):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, pos)))
    w, x, y, z = map(float, quat_wxyz)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))


# ----------------------------------------------------------------------------------------- materials
def _write_texture(m, tid, tex_dir: Path) -> str:
    w, h, c = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid])
    adr = int(m.tex_adr[tid])
    img = m.tex_data[adr:adr + w * h * c].reshape(h, w, c)
    name = f"{safe(m.texture(tid).name, f'tex{tid}')}.png"
    Image.fromarray(img[..., :3] if c >= 3 else img[..., 0]).save(tex_dir / name)
    return f"./textures/{name}"


def _material(stage, path, rgba, roughness, metallic, tex_rel: str | None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgba[:3])))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if rgba[3] < 0.999:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
    if tex_rel:
        st = UsdShade.Shader.Define(stage, f"{path}/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, f"{path}/Tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_rel)
        tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, rgba[:3]), 1.0))
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def roughness_of(shininess: float, reflectance: float) -> float:
    return float(np.clip(1.0 - 0.75 * shininess - 0.5 * reflectance, 0.08, 1.0))


# ----------------------------------------------------------------------------------------- sky
def cubemap_to_latlong(faces: np.ndarray, height: int = 512) -> np.ndarray:
    """MuJoCo skybox faces (6, w, w, 3; +X -X +Y -Y +Z -Z, cube +Y = world up) -> equirectangular image."""
    w = faces.shape[1]
    hh, ww = height, 2 * height
    lon = (np.arange(ww) + 0.5) / ww * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(hh) + 0.5) / hh * np.pi
    lon, lat = np.meshgrid(lon, lat)
    wx, wy, wz = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    cx, cy, cz = wx, wz, -wy
    ax, ay, az = np.abs(cx), np.abs(cy), np.abs(cz)
    out = np.zeros((hh, ww, 3), np.uint8)
    sel = [
        (0, (ax >= ay) & (ax >= az) & (cx > 0), -cz, -cy, ax),
        (1, (ax >= ay) & (ax >= az) & (cx <= 0), cz, -cy, ax),
        (2, (ay > ax) & (ay >= az) & (cy > 0), cx, cz, ay),
        (3, (ay > ax) & (ay >= az) & (cy <= 0), cx, -cz, ay),
        (4, (az > ax) & (az > ay) & (cz > 0), cx, -cy, az),
        (5, (az > ax) & (az > ay) & (cz <= 0), -cx, -cy, az),
    ]
    for f, mask, sc, tc, ma in sel:
        u = ((sc[mask] / ma[mask] + 1) / 2 * (w - 1)).round().astype(int)
        v = ((tc[mask] / ma[mask] + 1) / 2 * (w - 1)).round().astype(int)
        out[mask] = faces[f][v, u]
    return out


def sky_faces(m: mujoco.MjModel) -> np.ndarray:
    tid = m.texture("sky").id
    w, adr = int(m.tex_width[tid]), int(m.tex_adr[tid])
    return m.tex_data[adr:adr + 6 * w * w * 3].reshape(6, w, w, 3)


def write_sky(m: mujoco.MjModel, out_png: Path) -> None:
    Image.fromarray(cubemap_to_latlong(sky_faces(m))).save(out_png)


# ----------------------------------------------------------------------------------------- export
def export_scene(m: mujoco.MjModel, d: mujoco.MjData, out_dir: str | Path) -> Path:
    """Write out_dir/scene.usdc (+ textures/). Returns the USD path."""
    out_dir = Path(out_dir)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    mujoco.mj_kinematics(m, d)
    stage = Usd.Stage.CreateNew(str(out_dir / "scene.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Looks")
    UsdGeom.Xform.Define(stage, "/World/Bodies")
    UsdGeom.Xform.Define(stage, "/World/Rooms")
    for room in ROOM_NAMES:
        UsdGeom.Xform.Define(stage, f"/World/Rooms/{room}")

    tex_cache: dict[int, str] = {}
    mat_cache: dict[tuple, UsdShade.Material] = {}

    def material_for(g):
        mid = int(m.geom_matid[g])
        if mid >= 0:
            key = ("mat", mid)
            if key not in mat_cache:
                tid = int(m.mat_texid[mid, mujoco.mjtTextureRole.mjTEXROLE_RGB])
                if tid >= 0 and m.tex_type[tid] == mujoco.mjtTexture.mjTEXTURE_2D:
                    if tid not in tex_cache:
                        tex_cache[tid] = _write_texture(m, tid, tex_dir)
                    tex = tex_cache[tid]
                else:
                    tex = None
                mat_cache[key] = _material(stage, f"/World/Looks/m{mid:03d}_{safe(m.material(mid).name, 'mat')}",
                                           m.mat_rgba[mid], roughness_of(m.mat_shininess[mid], m.mat_reflectance[mid]),
                                           float(m.mat_metallic[mid]) if m.mat_metallic[mid] >= 0 else 0.0, tex)
            return mat_cache[key]
        rgba = tuple(np.round(m.geom_rgba[g], 4))
        key = ("rgba", rgba)
        if key not in mat_cache:
            mat_cache[key] = _material(stage, f"/World/Looks/rgba{len(mat_cache):03d}", rgba, 0.55, 0.0, None)
        return mat_cache[key]

    for b in range(m.nbody):
        xf = UsdGeom.Xform.Define(stage, body_path(m, b))
        _set_local(xf.GetPrim(), d.xpos[b], d.xquat[b])

    for g in visible_geoms(m):
        b = int(m.geom_bodyid[g])
        name = m.geom(g).name
        room = room_of(name)
        parent = f"/World/Rooms/{room}" if room and b == 0 else body_path(m, b)
        path = f"{parent}/g{g:03d}_{safe(name, 'geom')}"
        typ = int(m.geom_type[g])
        size = m.geom_size[g]
        mid = int(m.geom_matid[g])
        repeat = m.mat_texrepeat[mid] if mid >= 0 else np.ones(2)
        uniform = bool(m.mat_texuniform[mid]) if mid >= 0 else False
        if typ == mujoco.mjtGeom.mjGEOM_MESH:
            prim = _mjmesh(stage, path, m, int(m.geom_dataid[g]), repeat).GetPrim()
        elif typ == mujoco.mjtGeom.mjGEOM_BOX:
            pts, cnt, idx, nrm, uv = _box_mesh(size, repeat, uniform)
            prim = _define_mesh(stage, path, pts, cnt, idx, nrm, "faceVarying", uv, "faceVarying").GetPrim()
            # faceVarying data is indexed per face-vertex: our indices are 0..23 in order
        elif typ == mujoco.mjtGeom.mjGEOM_CYLINDER:
            c = UsdGeom.Cylinder.Define(stage, path)
            c.CreateRadiusAttr(float(size[0])), c.CreateHeightAttr(float(2 * size[1])), c.CreateAxisAttr("Z")
            prim = c.GetPrim()
        elif typ == mujoco.mjtGeom.mjGEOM_CAPSULE:
            c = UsdGeom.Capsule.Define(stage, path)
            c.CreateRadiusAttr(float(size[0])), c.CreateHeightAttr(float(2 * size[1])), c.CreateAxisAttr("Z")
            prim = c.GetPrim()
        elif typ in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            s = UsdGeom.Sphere.Define(stage, path)
            s.CreateRadiusAttr(1.0)
            prim = s.GetPrim()
        else:
            continue
        if room and b == 0:  # rooms hang off the static world body: bake the geom's world pose
            pos, quat = d.geom_xpos[g], np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
        else:
            pos, quat = m.geom_pos[g], m.geom_quat[g]
        _set_local(prim, pos, quat)
        if typ in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            sc = size if typ == mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, size[0])
            UsdGeom.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(*map(float, sc)))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material_for(g))
        prim.CreateAttribute("mj:geom", Sdf.ValueTypeNames.Int).Set(g)

    # cameras: MuJoCo and USD cameras both look down -z with +y up
    for name in POLICY_CAMERAS:
        cid = m.camera(name).id
        cam = UsdGeom.Camera.Define(stage, f"{body_path(m, int(m.cam_bodyid[cid]))}/cam_{name}")
        _set_local(cam.GetPrim(), m.cam_pos[cid], m.cam_quat[cid])
        set_intrinsics(cam, float(m.cam_fovy[cid]))

    # lights
    UsdGeom.Xform.Define(stage, "/World/Lights")
    for i in range(m.nlight):
        lt = UsdLux.DistantLight.Define(stage, f"/World/Lights/l{i}_{safe(m.light(i).name, 'main')}")
        set_distant(lt, m.light_dir[i], m.light_diffuse[i], bool(m.light_active[i]))
        lt.CreateAngleAttr(1.0 if i == 0 else 30.0)
    write_sky(m, out_dir / "sky.png")
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/dome")
    dome.CreateTextureFileAttr("./sky.png")
    dome.CreateTextureFormatAttr("latlong")
    amb = float(np.mean(m.vis.headlight.ambient))
    dome.CreateIntensityAttr(DOME_SCALE * 1000.0 * amb)
    stage.GetRootLayer().Save()
    return out_dir / "scene.usdc"


def set_intrinsics(cam: UsdGeom.Camera, fovy_deg: float, w: int = IMG_W, h: int = IMG_H) -> None:
    focal = 18.0
    vap = 2 * focal * math.tan(math.radians(fovy_deg) / 2)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateVerticalApertureAttr(vap)
    cam.CreateHorizontalApertureAttr(vap * w / h)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100.0))


def set_distant(lt: UsdLux.DistantLight, direction, diffuse, active: bool) -> None:
    """Point the light (-z of its prim) along MuJoCo's light_dir."""
    dvec = np.asarray(direction, float)
    dvec /= np.linalg.norm(dvec)
    q = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*dvec)).GetQuat()
    xf = UsdGeom.Xformable(lt.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q.GetReal(), *q.GetImaginary()))
    dif = np.asarray(diffuse, float)
    peak = float(dif.max()) if dif.max() > 0 else 1.0
    lt.CreateIntensityAttr(DISTANT_SCALE * 1000.0 * peak if active else 0.0)
    lt.CreateColorAttr(Gf.Vec3f(*(dif / peak).tolist()))
