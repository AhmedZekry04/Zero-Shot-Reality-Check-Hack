"""Learned wrist-camera part inventory ("perc"): one image + the exact wrist camera -> kit part detections.

A CenterNet-style network (ResNet encoder, FPN decoder, stride-4 heads) finds each visible part's 3D body centre as
a heatmap peak in the image (one channel per SKU) and regresses, at the peak: a sub-pixel offset, the centre's
height above the table, the part axis (bolt: tip->head; nut/washer: face normal) and a flat nut's yaw (mod 60 deg)
in a gravity-aligned frame turned with the camera's heading, and the start-pose class. A fourth input channel
carries the per-pixel distance to the table plane along the camera ray, so the network knows the metric scale at
every pixel for any survey or hover pose. Geometry stays exact: the 3D centre is the camera ray through the peak
pixel cut at the predicted height, using the forward-kinematics wrist camera (policy.camera_geometry).

Output: the same `Detection` objects as policy.topdown.inventory, so the planner is unchanged.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

SKUS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
        "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
        "washer_m12", "washer_m16", "washer_m20", "washer_m33")
POSES = ("lying", "standing", "leaning", "edge")  # lying = bolt on its side / nut or washer flat on a face
KIND_POSES = {"bolt": (0, 1, 2), "nut": (0, 3), "washer": (0,)}
IMG_W, IMG_H, PAD_H, STRIDE = 640, 360, 384, 4
TABLE_Z = -0.187
HEIGHT_UNIT = 0.01  # the height head predicts centimetres
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def heading(camera):
    """Heading (rad) of the camera's image-right axis projected on the table."""
    r = np.asarray(camera[3:12], float).reshape(3, 3)
    return math.atan2(r[1, 0], r[0, 0])


def rays(camera, width=IMG_W, height=IMG_H, stride=1):
    """Unit rays (base frame) through pixel centres of a (height/stride, width/stride) grid."""
    xs = (np.arange(0, width, stride) + stride / 2) / width
    ys = (np.arange(0, height, stride) + stride / 2) / height
    u, v = np.meshgrid(xs, ys)
    rotation = np.asarray(camera[3:12], float).reshape(3, 3)
    focal = 0.5 / np.tan(np.deg2rad(camera[12]) / 2)
    cx = (u - 0.5) / focal * (width / height)
    cy = -(v - 0.5) / focal
    d = np.stack((cx, cy, -np.ones_like(cx)), -1) @ rotation.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def geometry_channel(camera):
    """Distance (m) along each pixel's ray to the table plane, normalised; (PAD_H, IMG_W) float32."""
    d = rays(camera)
    t = (TABLE_Z - camera[2]) / np.minimum(d[..., 2], -1e-3)
    t = np.clip(t, 0.0, 1.5)
    out = np.zeros((PAD_H, IMG_W), np.float32)
    out[:IMG_H] = (t - 0.40) / 0.15
    return out


def preprocess(rgb, camera):
    """RGB uint8 (360, 640, 3) + camera -> (4, PAD_H, IMG_W) float32."""
    x = np.zeros((PAD_H, IMG_W, 3), np.float32)
    x[:IMG_H] = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return np.concatenate((x.transpose(2, 0, 1), geometry_channel(camera)[None]), 0)


def batch_input(rgb, cameras):
    """Torch batch version of `preprocess` (same numbers): rgb uint8/float (B, 3, IMG_H, IMG_W) in 0..255 on any
    device, cameras (B, 13) -> (B, 4, PAD_H, IMG_W) float32."""
    import torch
    dev = rgb.device
    b = rgb.shape[0]
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    out = torch.zeros((b, 4, PAD_H, IMG_W), dtype=torch.float32, device=dev)
    out[:, :3, :IMG_H] = (rgb.float() / 255.0 - mean) / std
    cams = cameras.to(dev, torch.float64)
    xs = (torch.arange(IMG_W, device=dev, dtype=torch.float64) + 0.5) / IMG_W
    ys = (torch.arange(IMG_H, device=dev, dtype=torch.float64) + 0.5) / IMG_H
    v, u = torch.meshgrid(ys, xs, indexing="ij")
    focal = 0.5 / torch.tan(torch.deg2rad(cams[:, 12]) / 2)                       # (B,)
    cx = (u[None] - 0.5) / focal[:, None, None] * (IMG_W / IMG_H)
    cy = -(v[None] - 0.5) / focal[:, None, None]
    rot = cams[:, 3:12].reshape(b, 3, 3)
    # world ray = R @ (cx, cy, -1); only its z and norm are needed
    dz = rot[:, 2, 0, None, None] * cx + rot[:, 2, 1, None, None] * cy - rot[:, 2, 2, None, None]
    norm = torch.sqrt(cx ** 2 + cy ** 2 + 1.0)
    dz = dz / norm
    t = (TABLE_Z - cams[:, 2, None, None]) / torch.clamp(dz, max=-1e-3)
    t = torch.clamp(t, 0.0, 1.5)
    out[:, 3, :IMG_H] = ((t - 0.40) / 0.15).float()
    return out


def build_model(backbone="resnet34", pretrained=False, n_classes=None, n_points=None):
    import timm
    import torch
    from torch import nn

    class PercNet(nn.Module):
        def __init__(self):
            super().__init__()
            idx = (0, 1, 2, 3) if backbone.startswith(("convnext", "efficientvit", "swin")) else (1, 2, 3, 4)
            self.enc = timm.create_model(backbone, features_only=True, pretrained=pretrained, out_indices=idx)
            first = None
            for name, mod in self.enc.named_modules():
                if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
                    first = name
                    break
            conv = self.enc.get_submodule(first)
            new = nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                            conv.groups, conv.bias is not None)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = conv.weight
                if conv.bias is not None:
                    new.bias.copy_(conv.bias)
            parent, _, leaf = first.rpartition(".")
            setattr(self.enc.get_submodule(parent) if parent else self.enc, leaf, new)
            chans = self.enc.feature_info.channels()
            width = 128
            self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in chans)
            self.smooth = nn.ModuleList(nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width),
                                                      nn.ReLU(inplace=True)) for _ in chans)
            self.fuse = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                                      nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))

            def head(k, bias=0.0):
                h = nn.Sequential(nn.Conv2d(width, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, k, 1))
                nn.init.constant_(h[-1].bias, bias)
                return h
            self.hm = head(len(SKUS) if n_classes is None else n_classes, -2.19)
            self.pose = head(len(POSES))
            self.off = head(2 * (n_points or 1))       # per-point offset maps when n_points is given
            self.height = head(n_points or 1)
            self.axis = head(3)
            self.yaw = head(2)

        def forward(self, x):
            feats = self.enc(x)
            y = None
            for i in reversed(range(len(feats))):
                lat = self.lateral[i](feats[i])
                y = lat if y is None else lat + nn.functional.interpolate(y, size=lat.shape[-2:], mode="nearest")
                y = self.smooth[i](y)
            # feats[0] is stride 4 (ResNet out_indices 1..4, ConvNeXt 0..3)
            y = self.fuse(y)
            return {"hm": self.hm(y), "pose": self.pose(y), "off": self.off(y), "height": self.height(y),
                    "axis": self.axis(y), "yaw": self.yaw(y)}

    return PercNet()


# --------------------------------------------------------------------------- inference

_MODEL = {"net": None, "device": None, "dir": None}


def weights_dir():
    root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
    sub = os.environ.get("ZS_PERC_DIR", "perc")
    return root / sub


def load(directory=None):
    """Load the network once (GPU if available, else CPU). Returns None if no weights are present."""
    import torch

    directory = Path(directory) if directory is not None else weights_dir()
    if _MODEL["net"] is not None and _MODEL["dir"] == directory:
        return _MODEL["net"]
    card = json.loads((directory / "perc.json").read_text())
    net = build_model(card.get("backbone", "resnet34"), pretrained=False)
    from safetensors.torch import load_file
    net.load_state_dict(load_file(str(directory / "perc.safetensors")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    _MODEL.update(net=net, device=device, dir=directory, card=card, fp32=None)
    return net


def _forward(net, x, state):
    """bf16 autocast on GPUs that support it (Ampere and newer), fp32 otherwise; any kernel failure in the fast path
    (e.g. no cuDNN engine for a bf16 depthwise conv on an older GPU) permanently switches this model to fp32."""
    import torch

    if state.get("device") != "cuda":
        return net(x)
    if state.get("fp32") is None:
        major, _ = torch.cuda.get_device_capability()
        state["fp32"] = not (major >= 8 and torch.cuda.is_bf16_supported())
    if not state["fp32"]:
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return net(x.contiguous(memory_format=torch.channels_last))
        except RuntimeError as exc:
            print(f"[perc] bf16 path failed ({exc}); using fp32", flush=True)
            state["fp32"] = True
    return net(x.contiguous())


def warm_up_held():
    """Load the held-bolt model and run one dummy frame; raises if its weights are missing."""
    from .camera_geometry import camera_rig
    from .skills import ROBOT_HOME_Q
    load_held()
    held_points(np.zeros((IMG_H, IMG_W, 3), np.uint8), ROBOT_HOME_Q, camera=camera_rig(np.asarray(ROBOT_HOME_Q, float))[1])


def warm_up(held=False):
    """Load the weights and run two dummy frames (kernel selection) so the first real call is fast."""
    from .camera_geometry import camera_rig
    from .skills import ROBOT_HOME_Q
    load()
    cam = camera_rig(np.asarray(ROBOT_HOME_Q, float))[1]
    for _ in range(2):
        predict(np.zeros((IMG_H, IMG_W, 3), np.uint8), cam)
    if held:
        try:
            load_held()
            held_points(np.zeros((IMG_H, IMG_W, 3), np.uint8), ROBOT_HOME_Q, camera=cam)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            print(f"[perc] held model unavailable: {exc}", flush=True)


def predict(rgb, camera, threshold=0.3, max_parts=24):
    """Raw detections: list of dicts with sku, score, pose probabilities, pixel, height, axis_h, yaw6."""
    import torch
    import torch.nn.functional as F

    net = load()
    device = _MODEL["device"]
    img = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1)[None]
    x = batch_input(img, torch.from_numpy(np.asarray(camera, float))[None])
    with torch.inference_mode():
        out = {k: v.float() for k, v in _forward(net, x, _MODEL).items()}
        hm = torch.sigmoid(out["hm"][0])
        top = hm.max(0).values
        peaks = (top == F.max_pool2d(top[None, None], 5, 1, 2)[0, 0]) & (top >= threshold)
        ys, xs = torch.nonzero(peaks, as_tuple=True)
        order = torch.argsort(top[ys, xs], descending=True)[:max_parts]
        ys, xs = ys[order], xs[order]
        res = []
        if len(ys):
            cls = hm[:, ys, xs].T.cpu().numpy()
            pose = torch.softmax(out["pose"][0][:, ys, xs].T, -1).cpu().numpy()
            off = out["off"][0][:, ys, xs].T.cpu().numpy()
            height = out["height"][0, 0, ys, xs].cpu().numpy() * HEIGHT_UNIT
            axis = out["axis"][0][:, ys, xs].T.cpu().numpy()
            yaw = out["yaw"][0][:, ys, xs].T.cpu().numpy()
            ys, xs = ys.cpu().numpy(), xs.cpu().numpy()
            for k in range(len(ys)):
                px = ((xs[k] + off[k, 0]) * STRIDE, (ys[k] + off[k, 1]) * STRIDE)
                res.append({"cls": cls[k], "pose": pose[k], "px": px, "height": float(height[k]),
                            "axis_h": axis[k], "yaw6": yaw[k]})
    return res


def pixel_ray(px, camera):
    """Unit base-frame ray through pixel (x, y) of a 640x360 image."""
    uv = np.array([px[0] / IMG_W, px[1] / IMG_H])
    rotation = np.asarray(camera[3:12], float).reshape(3, 3)
    focal = 0.5 / np.tan(np.deg2rad(camera[12]) / 2)
    c = (uv - 0.5) / focal * [IMG_W / IMG_H, -1]
    d = rotation @ np.array([c[0], c[1], -1.0])
    return d / np.linalg.norm(d)


def lift(px, height, camera):
    """Pixel (x, y) in 640x360 coordinates + centre height above the table -> base-frame point."""
    uv = np.array([[px[0] / IMG_W, px[1] / IMG_H]])
    rotation = np.asarray(camera[3:12], float).reshape(3, 3)
    focal = 0.5 / np.tan(np.deg2rad(camera[12]) / 2)
    c = (uv - 0.5) / focal * [IMG_W / IMG_H, -1]
    d = (np.c_[c, -np.ones(1)] @ rotation.T)[0]
    d /= np.linalg.norm(d)
    z = TABLE_Z + height
    t = (z - camera[2]) / (d[2] if abs(d[2]) > 1e-6 else -1e-6)
    return np.asarray(camera[:3], float) + t * d


def _rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


BOLT_SKUS = SKUS[:3]
FINGER_FILTER_V12 = False  # v12's filter (drop every peak over the finger bases); set per episode by policy.assembly
SMALL_RINGS = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")


def _unique_bolts(raw):
    """The kit has one bolt per size: when two bolt peaks claim the same size, assign sizes jointly (max total
    log-probability over permutations)."""
    import itertools
    bolts = [r for r in raw if r["sku"] in BOLT_SKUS]
    if len(bolts) < 2 or len({r["sku"] for r in bolts}) == len(bolts):
        return raw
    bolts = sorted(bolts, key=lambda r: -r["score"])[:3]
    best = None
    for perm in itertools.permutations(range(3), len(bolts)):
        cost = sum(math.log(max(float(r["cls"][k]), 1e-6)) for r, k in zip(bolts, perm))
        if best is None or cost > best[0]:
            best = (cost, perm)
    for r, k in zip(bolts, best[1]):
        r["sku"] = BOLT_SKUS[k]
    return raw


RING_PAIR = ("nut_m36", "washer_m33")  # the two big rings; the instruction's part kind breaks a near tie


def _ring_hint(raw, prefer):
    if prefer not in ("nut", "washer") or os.environ.get("ZS_PERC_PREFER", "1") == "0":
        return raw
    want, other = (RING_PAIR if prefer == "nut" else RING_PAIR[::-1])
    if any(r["sku"] == want for r in raw):
        return raw
    i_want, i_other = SKUS.index(want), SKUS.index(other)
    for r in raw:
        if r["sku"] == other and r["cls"][i_want] >= 0.35 * r["cls"][i_other]:
            r["sku"] = want
            break
    return raw


def inventory(rgb, joints, *, fixture=None, camera=None, threshold=None, workspace=True, prefer=None, **_ignored):
    """Learned counterpart of policy.topdown.inventory: all kit parts visible in a wrist image taken at `joints`."""
    from .camera_geometry import camera_rig
    from .topdown import WORKSPACE, Detection

    camera = camera_rig(np.asarray(joints, float))[1] if camera is None else np.asarray(camera, float)
    threshold = float(os.environ.get("ZS_PERC_THRESHOLD", "0.3")) if threshold is None else threshold
    raw = predict(rgb, camera, threshold=threshold)
    psi = heading(camera)
    turn = _rotz(psi)
    for r in raw:
        k = int(np.argmax(r["cls"]))
        r["sku"], r["score"] = SKUS[k], float(r["cls"][k])
    raw = _ring_hint(_unique_bolts(raw), prefer)
    found = []
    bottom = float(os.environ.get("ZS_PERC_BOTTOM_PX", "325"))
    for r in raw:
        sku = r["sku"]
        if r["px"][1] > bottom and (FINGER_FILTER_V12 or (not 280 <= r["px"][0] <= 420 and sku in SMALL_RINGS)):
            continue  # a finger-base screw (real cell) reads as a small washer/nut; task parts (M24+) are never dropped
        kind = sku.split("_")[0]
        allowed = KIND_POSES[kind]
        pose_i = max(allowed, key=lambda i: r["pose"][i])
        pose = POSES[pose_i]
        position = lift(r["px"], r["height"], camera)
        axis = turn @ np.asarray(r["axis_h"], float)
        axis /= max(np.linalg.norm(axis), 1e-9)
        yaw = None
        if kind == "bolt":
            if pose == "lying":
                axis[2] = 0.0
            elif pose == "standing":
                axis = np.array([0.0, 0.0, -1.0])
            axis /= max(np.linalg.norm(axis), 1e-9)
            yaw = float(math.atan2(axis[1], axis[0]))
            pose_name = pose
        else:
            if pose == "edge":
                axis[2] = 0.0
                axis /= max(np.linalg.norm(axis), 1e-9)
                pose_name = "edge"
            else:
                axis = np.array([0.0, 0.0, 1.0])
                pose_name = "flat"
                if kind == "nut":
                    theta = math.atan2(float(r["yaw6"][1]), float(r["yaw6"][0])) / 6.0 + psi
                    yaw = float(theta % (math.pi / 3))
        det = Detection(sku, kind, pose_name, position, axis, yaw,
                        {"perc": 1.0, "pose_p": [round(float(p), 3) for p in r["pose"]],
                         "px": [round(float(v), 1) for v in r["px"]], "height": round(r["height"], 4)}, r["score"])
        if workspace:
            (x0, x1), (y0, y1) = WORKSPACE
            if not (x0 <= position[0] <= x1 and y0 <= position[1] <= y1):
                continue
        if fixture is not None:
            fx, fy, fyaw = fixture
            c, s = np.cos(fyaw), np.sin(fyaw)
            local = np.array([[c, s], [-s, c]]) @ (position[:2] - [fx, fy])
            if abs(local[0]) < 0.135 and abs(local[1]) < 0.125 and pose_name != "leaning":
                continue
        found.append(det)
    return found


def leaning(dets, fixture=None):
    """{sku: (head centre xyz, away-from-face unit xy, det)} for bolts the network calls leaning (the planner's
    lay-down skill input, same contract as policy.topdown.leaning)."""
    from .topdown import BOLTS
    out = {}
    for d in dets:
        if d.kind != "bolt" or d.pose != "leaning":
            continue
        _, length, head, _ = BOLTS[d.sku]
        axis = np.asarray(d.axis, float)
        head_c = np.asarray(d.position, float) + axis * (length / 2000.0)
        away = axis[:2] / max(np.linalg.norm(axis[:2]), 1e-9)
        if fixture is not None:
            c, s = math.cos(fixture[2]), math.sin(fixture[2])
            for cand in (np.array([c, s]), np.array([-c, -s]), np.array([-s, c]), np.array([s, -c])):
                if float(cand @ away) > math.cos(math.radians(35)):
                    away = cand
                    break
        out.setdefault(d.sku, (head_c, away, d))
    return out


# --------------------------------------------------------------------------- held bolt (in-hand pose)

_HELD = {"net": None, "dir": None, "device": None}


def held_dir():
    root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
    return root / os.environ.get("ZS_PERC_HELD_DIR", "perc_held")


def load_held(directory=None):
    import torch
    from safetensors.torch import load_file

    directory = Path(directory) if directory is not None else held_dir()
    if _HELD["net"] is not None and _HELD["dir"] == directory:
        return _HELD["net"]
    card = json.loads((directory / "perc.json").read_text())
    net = build_model(card.get("backbone", "resnet34"), pretrained=False, n_classes=2)
    net.load_state_dict(load_file(str(directory / "perc.safetensors")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    _HELD.update(net=net, dir=directory, device=device, fp32=None)
    return net


def held_points(rgb, joints, camera=None):
    """Tip and head-top (base frame) of the bolt held in the gripper, from one wrist frame, with peak scores:
    (tip, head, (score_tip, score_head)). The camera is rigid on the tool, so this is the in-hand pose."""
    import torch

    from .camera_geometry import camera_rig

    camera = camera_rig(np.asarray(joints, float))[1] if camera is None else np.asarray(camera, float)
    net = load_held()
    device = _HELD["device"]
    img = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1)[None]
    x = batch_input(img, torch.from_numpy(np.asarray(camera, float))[None])
    with torch.inference_mode():
        out = {k: v.float() for k, v in _forward(net, x, _HELD).items()}
        hm = torch.sigmoid(out["hm"][0])
        pts, scores = [], []
        for c in range(2):
            flat = int(torch.argmax(hm[c]))
            iy, ix = divmod(flat, hm.shape[-1])
            px = ((ix + float(out["off"][0, 0, iy, ix])) * STRIDE, (iy + float(out["off"][0, 1, iy, ix])) * STRIDE)
            depth = float(out["height"][0, 0, iy, ix]) * HEIGHT_UNIT
            pts.append(np.asarray(camera[:3], float) + depth * pixel_ray(px, camera))
            scores.append(float(hm[c, iy, ix]))
    return pts[0], pts[1], tuple(scores)


BOLT_SPAN_M = {"bolt_m16x50": 0.060, "bolt_m24x70": 0.085, "bolt_m30x100": 0.1187}  # tip to head top


def _decode_wrist(obs):
    import base64

    import cv2
    data = np.frombuffer(base64.b64decode(obs["images"]["wrist"]), np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def measure_carried_bolt(obs, sku, min_score=None):
    """In-hand pose of the bolt the gripper carries, from the wrist frame of one /act observation.

    Returns (tip_xyz, head_xyz) in the robot base frame (numpy arrays; head = top of the head), or None when unsure:
    no model, a weak keypoint, a tip-to-head span that does not match `sku`, or points implausibly far from the palm.
    Trained on frames of bolts carried by the policy (any carry/hover/lowering pose); held-out 3D error ~0.5 mm median,
    ~1.4 mm p90 per point. ~10 ms on a GPU.
    """
    from .skills import palm_kinematics

    min_score = float(os.environ.get("ZS_PERC_HELD_MIN", "0.3")) if min_score is None else min_score
    try:
        joints = np.asarray(obs["proprio"]["joint_pos"], float)
        tip, head, scores = held_points(_decode_wrist(obs), joints)
    except Exception as exc:  # noqa: BLE001 -- no weights / bad image: the caller keeps its own estimate
        print(f"[perc] measure_carried_bolt unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None
    span = float(np.linalg.norm(head - tip))
    expected = BOLT_SPAN_M.get(sku)
    palm = palm_kinematics(joints)[0]
    near = max(np.linalg.norm(tip - palm), np.linalg.norm(head - palm)) <= 0.30
    if min(scores) < min_score or not near or (expected is not None and abs(span - expected) > 0.015):
        return None
    return tip, head


# --------------------------------------------------------------------------- in-hand v2 (any part + target seat)

_HELD2 = {"net": None, "dir": None, "device": None}
HELD2_POINTS = ("tip", "head", "ring", "seat")


def held2_dir():
    root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
    return root / os.environ.get("ZS_PERC_HELD2_DIR", "perc_held2")


def load_held2(directory=None):
    import torch
    from safetensors.torch import load_file

    directory = Path(directory) if directory is not None else held2_dir()
    if _HELD2["net"] is not None and _HELD2["dir"] == directory:
        return _HELD2["net"]
    card = json.loads((directory / "perc.json").read_text())
    n = int(card.get("n_points", 4))
    net = build_model(card.get("backbone", "resnet34"), pretrained=False, n_classes=n, n_points=n)
    net.load_state_dict(load_file(str(directory / "perc.safetensors")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _HELD2.update(net=net.to(device).eval(), dir=directory, device=device, fp32=None)
    return _HELD2["net"]


def held2_points(rgb, joints, camera=None):
    """All v2 keypoints of one wrist frame: {name: (base-frame xyz, score)} plus the nut yaw at the ring peak."""
    import torch

    from .camera_geometry import camera_rig

    camera = camera_rig(np.asarray(joints, float))[1] if camera is None else np.asarray(camera, float)
    net = load_held2()
    img = torch.from_numpy(np.ascontiguousarray(rgb)).to(_HELD2["device"]).permute(2, 0, 1)[None]
    x = batch_input(img, torch.from_numpy(np.asarray(camera, float))[None])
    with torch.inference_mode():
        out = {k: v.float() for k, v in _forward(net, x, _HELD2).items()}
    hm = torch.sigmoid(out["hm"][0])
    res = {"seats": []}
    k_seat = HELD2_POINTS.index("seat")
    peaks = (hm[k_seat] == torch.nn.functional.max_pool2d(hm[k_seat][None, None], 3, 1, 1)[0, 0]) & (hm[k_seat] >= 0.3)
    for iy, ix in torch.nonzero(peaks).tolist()[:12]:
        px = ((ix + float(out["off"][0, 2 * k_seat, iy, ix])) * STRIDE,
              (iy + float(out["off"][0, 2 * k_seat + 1, iy, ix])) * STRIDE)
        depth = float(out["height"][0, k_seat, iy, ix]) * HEIGHT_UNIT
        res["seats"].append((np.asarray(camera[:3], float) + depth * pixel_ray(px, camera), float(hm[k_seat, iy, ix])))
    for k, name in enumerate(HELD2_POINTS):
        if name == "seat":
            continue
        flat = int(torch.argmax(hm[k]))
        iy, ix = divmod(flat, hm.shape[-1])
        px = ((ix + float(out["off"][0, 2 * k, iy, ix])) * STRIDE, (iy + float(out["off"][0, 2 * k + 1, iy, ix])) * STRIDE)
        depth = float(out["height"][0, k, iy, ix]) * HEIGHT_UNIT
        res[name] = (np.asarray(camera[:3], float) + depth * pixel_ray(px, camera), float(hm[k, iy, ix]))
        res["px_" + name] = px
        if name == "ring":
            th = math.atan2(float(out["yaw"][0, 1, iy, ix]), float(out["yaw"][0, 0, iy, ix])) / 6.0 + heading(camera)
            res["nut_yaw"] = th % (math.pi / 3)
    return res


def measure_carried_part(obs, sku, min_score=None, expected_seat=None, z_hint=None):
    """In-hand pose of the part the gripper carries (bolt, nut or washer) and, when visible, its target seat.

    `obs` is the /act envelope (wrist JPEG + joints), `sku` the carried part. Returns None when unsure, else a dict:
      centre (base frame), tip/head/axis (bolts), yaw (nuts: flat-normal yaw mod 60 deg, base frame),
      seat (base-frame top centre of the hole/pocket mouth nearest `expected_seat` (xy), or nearest the part when not
      given) and seat_offset_xy (tip for bolts / centre otherwise, minus that seat, in metres),
      palm_frame: the same points expressed in the palm frame (policy.skills.palm_kinematics), confidence (min score).
    Uses perc_held2 weights; for bolts falls back to the v1 bolt model (perc_held) if v2 is absent.
    """
    from .skills import palm_kinematics

    min_score = float(os.environ.get("ZS_PERC_HELD_MIN", "0.3")) if min_score is None else min_score
    kind = sku.split("_")[0]
    try:
        joints = np.asarray(obs["proprio"]["joint_pos"], float)
        rgb = _decode_wrist(obs)
        try:
            pts = held2_points(rgb, joints)
        except (OSError, KeyError, ValueError):
            if kind != "bolt":
                raise
            tip, head, sc = held_points(rgb, joints)
            pts = {"tip": (tip, sc[0]), "head": (head, sc[1])}
    except Exception as exc:  # noqa: BLE001
        print(f"[perc] measure_carried_part unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None
    palm, rot, _ = palm_kinematics(joints)
    out = {"sku": sku, "kind": kind}
    if kind == "bolt":
        (tip, s1), (head, s2) = pts["tip"], pts["head"]
        span = float(np.linalg.norm(head - tip))
        expected = BOLT_SPAN_M.get(sku)
        if min(s1, s2) < min_score or (expected is not None and abs(span - expected) > 0.015):
            return None
        out.update(tip=tip, head=head, centre=0.5 * (tip + head), axis=(head - tip) / max(span, 1e-9))
        conf, ref = min(s1, s2), tip
    else:
        centre, conf = pts["ring"]
        if conf < min_score:
            return None
        if z_hint is not None and "px_ring" in pts:
            # the keypoint's pixel is precise, its ray depth less so: cut the ray at the known height instead
            from .camera_geometry import camera_rig
            cam = camera_rig(joints)[1]
            d = pixel_ray(pts["px_ring"], cam)
            if abs(d[2]) > 1e-3:
                centre = np.asarray(cam[:3], float) + (float(z_hint) - cam[2]) / d[2] * d
        out["centre"] = centre
        if kind == "nut" and "nut_yaw" in pts:
            out["yaw"] = pts["nut_yaw"]
        ref = centre
    if max(np.linalg.norm(out["centre"] - palm), np.linalg.norm(ref - palm)) > 0.30:
        return None
    seats = pts.get("seats") or []
    if seats:
        anchor = np.asarray(expected_seat if expected_seat is not None else ref, float)[:2]
        seat = min(seats, key=lambda c: np.linalg.norm(c[0][:2] - anchor))
        if np.linalg.norm(seat[0][:2] - anchor) <= 0.04:
            out["seat"] = seat[0]
            out["seat_offset_xy"] = (ref - seat[0])[:2]
    out["palm_frame"] = {k: rot.T @ (out[k] - palm) for k in ("centre", "tip", "head") if k in out}
    out["confidence"] = conf
    return out
