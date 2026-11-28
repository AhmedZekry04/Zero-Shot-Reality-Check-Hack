"""Trace HOME detection misses against visible MuJoCo geometry and network peaks."""
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

from infra.suite import PACK
from policy.camera_geometry import CAMERAS, project
from policy.pose_estimator import RGBViews, standard_frames
from policy.scene_perception import ScenePerception, _center
from tools.check_side_calibration import BASE, rig

SIZES = ((256, 144), (512, 288), (256, 144))
NEAR = (5., 10., 5.)


def visible_pixels(env, names):
    """Count unoccluded segmentation pixels of each named part's visual geoms."""
    bodies = [env.part_body[name] for name in names]
    counts = []
    for view, size in zip(CAMERAS, SIZES, strict=True):
        renderer = env._renderer(*size)
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(env.data, camera=view)
            image = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        geom_ids = image[..., 0][image[..., 1] == mujoco.mjtObj.mjOBJ_GEOM]
        body_count = np.bincount(env.model.geom_bodyid[geom_ids], minlength=env.model.nbody)
        counts.append(body_count[bodies])
    return np.stack(counts)


@torch.inference_mode()
def secondary_peaks(detector, frames):
    peaks = []
    images = list(standard_frames(frames))
    if isinstance(frames, RGBViews):
        images[1] = frames.wrist
    for image in images:
        maps, _, _ = detector.model(torch.from_numpy(image[None, None]).to(detector.device))
        channels = maps[0, 0, :, 0].cpu().numpy().copy()
        found = [[] for _ in channels]
        for heatmap, channel in zip(channels, found, strict=True):
            h, w = heatmap.shape
            maximum = float(heatmap.max())
            for _ in range(5):
                y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
                score = float(heatmap[y, x])
                if not np.isfinite(score):
                    break
                channel.append(((x + .5) / w, (y + .5) / h, score - maximum))
                heatmap[max(0, y-2):y+3, max(0, x-2):x+3] = -np.inf
        peaks.append(found)
    return peaks


def trace_scene(env, model, task, seed, frames, joints):
    specs = env.task.parts
    counts = visible_pixels(env, [part.name for part in specs])
    truth, cameras = rig(env), model.rig(joints)
    positions = np.array([env.part_pose(part.name)[0] - BASE for part in specs])
    xy, prob, _ = model.detector.landmarks(frames)
    secondary = secondary_peaks(model.detector, frames)
    found = model.coarse(frames, joints)
    skus = model.detector.part_ids
    rows = []
    for i, part in enumerate(specs):
        sku = part.part.part_id
        pos = positions[i]
        detections = []
        for j, name in enumerate(CAMERAS):
            target, in_frame = project(pos, truth[j])
            dist = np.linalg.norm((xy[j, :, 0] - target) * SIZES[j], axis=-1)
            close = {skus[l]: float(p) for l, p in enumerate(prob[j, :, 0]) if dist[l] <= NEAR[j]}
            alternatives = {skus[l]: round(max(s for x, y, s in pixels
                                               if np.linalg.norm((np.array([x, y]) - target) * SIZES[j]) <= NEAR[j]), 3)
                            for l, pixels in enumerate(secondary[j])
                            if any(np.linalg.norm((np.array([x, y]) - target) * SIZES[j]) <= NEAR[j]
                                   for x, y, _ in pixels)}
            detections.append(dict(view=name, pixels=int(counts[j, i]), center_in_frame=bool(in_frame),
                                   close=close, top5=alternatives))
        fit = None
        trained = sku in skus
        if trained:
            k = skus.index(sku)
            fit = _center(xy[:, k, 0], prob[:, k, 0], cameras)
        estimate = found.get(sku)
        rows.append(dict(task=task, seed=seed, part=part.name, sku=sku, views=detections,
                         miss_bucket="untrained_part" if not trained else None,
                         detected=estimate is not None,
                         decoder_fit_mm=float(np.linalg.norm(fit[0] - pos) * 1000) if fit is not None else None,
                         mm=float(np.linalg.norm(estimate.part.position - pos) * 1000) if estimate else None))
    return dict(rows=rows, cameras=cameras.tolist(), xy=xy.tolist(), prob=prob.tolist(),
                positions=positions.tolist(), skus=skus)


def diagnose(task, cache: Path, weights: Path):
    catalog = builtin_catalog()
    load_packs(PACK, catalog)
    env = catalog.make(task)
    env.configure_episode("three_view", 1200)
    env.render = False
    model = ScenePerception(weights, device="cpu")
    scenes = []
    try:
        for seed in range(50200, 50264):
            env.reset(seed, {"profile": "public"})
            with np.load(cache / f"{seed}.npz", allow_pickle=False) as data:
                frames = data["frames"]
                if model.detector.native_wrist:
                    frames = RGBViews(frames, data["wrist"])
                joints = data["joints"]
                np.testing.assert_allclose(rig(env), data["cameras"], atol=1e-7, rtol=0)
                np.testing.assert_allclose([env.part_pose(p.name)[0] - BASE for p in env.task.parts],
                                           data["xyz"], atol=1e-7, rtol=0)
            model.calibrate(frames, joints)
            scenes.append(trace_scene(env, model, task, seed, frames, joints))
    finally:
        env.close()
    return scenes
