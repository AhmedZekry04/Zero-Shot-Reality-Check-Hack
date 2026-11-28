"""Privileged same-pixel stereo ablations on the accepted pilot. All 3D outputs use base axes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from rc_engine import cell
from safetensors.torch import load_file
from torch import nn

from policy.camera_geometry import SIDE, project, triangulate
from policy.keypoints import decode
from policy.net import CameraEncoder
from policy.skills import TABLE_Z
from tools.independent_bc.replay import verify_engine
from tools.independent_bc.spatial_localiser import (
    fit_pad_offset,
    gripper_terms,
    label_cameras,
    maps,
    pilot_samples,
)
from tools.independent_bc.spatial_sensitivity import write_rows


def cv_matrix(camera, size):
    w, h = size
    f = h / (2 * np.tan(np.deg2rad(camera[-1]) / 2))
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    world_to_cv = np.diag([1, -1, -1]) @ camera[3:12].reshape(3, 3).T
    return k @ np.column_stack((world_to_cv, -world_to_cv @ camera[:3]))


def project_rig(points, rig):
    return np.stack([project(points, cam)[0] for cam in rig], axis=1)


def reconstruct(xy, rig):
    points = [triangulate(pair, rig, np.ones(2)) for pair in xy]
    return np.asarray([point if point is not None else np.full(3, np.nan) for point in points])


@torch.inference_mode()
def run(root, bench_path, out):
    verify_engine()
    np.testing.assert_allclose(TABLE_Z, -cell.BASE_Z, atol=1e-12)
    bench = json.loads(bench_path.read_text())
    episodes = pilot_samples(root)
    offset = fit_pad_offset(episodes)
    localiser = nn.Sequential(CameraEncoder().trunk, nn.Conv2d(64, 2, 1)).eval()
    localiser.load_state_dict(load_file(str(root / "localiser1" / "diagnostic_heatmaps.safetensors")))
    rows = []
    for ep in episodes:
        if ep["split"] != "dev":
            continue
        truth = np.array(label_cameras(ep["seed"]))
        truth[:, 2] -= cell.BASE_Z
        np.testing.assert_allclose(truth[:, -1], SIDE[:, -1])
        mask = ep["approach"]
        obj = ep["obj_base"][mask]
        xy = ep["xy"][mask, :, 0].astype(float)
        rgb_xy = np.concatenate(
            [
                decode(maps(localiser, batch))[:, :, 0].numpy()
                for batch in torch.from_numpy(ep["imgs"][mask]).split(32)
            ]
        )
        pad = ep["palm"][mask] + np.einsum(
            "nij,nj->ni", ep["rotation"][mask], gripper_terms(ep)[mask] @ offset
        )
        relative = ep["target"][mask]
        size = np.array([640, 360])
        matrices = [cv_matrix(c, size) for c in truth]
        hom = np.column_stack((obj, np.ones(len(obj))))
        for i, mat in enumerate(matrices):
            uvz = hom @ mat.T
            np.testing.assert_allclose((uvz[:, :2] / uvz[:, 2:] + 0.5) / size, xy[:, i], atol=1e-7)
        pixels = xy * size - 0.5
        cv_points = cv2.triangulatePoints(*matrices, pixels[:, 0].T.copy(), pixels[:, 1].T.copy())
        cv_points = (cv_points[:3] / cv_points[3]).T
        translated, rotated = SIDE.copy(), SIDE.copy()
        translated[:, :3] = truth[:, :3]
        rotated[:, 3:12] = truth[:, 3:12]
        rigs = dict(
            nominal=SIDE,
            actual_translation=translated,
            actual_rotation=rotated,
            actual=truth,
            bench_rgb=np.asarray(bench[str(ep["seed"])]["side_rig"]),
        )
        native_mm = quantized_error(xy, size, truth, obj)
        resized_mm = quantized_error(xy, [96, 54], truth, obj)
        for name, rig in rigs.items():
            pred = reconstruct(xy, rig)
            assert np.isfinite(pred).all()
            rgb_pred = reconstruct(rgb_xy, rig)
            for camera, cam_name in enumerate(("left", "right")):
                rot = rig[camera, 3:12].reshape(3, 3).T @ truth[camera, 3:12].reshape(3, 3)
                rows.append(
                    dict(
                        seed=ep["seed"],
                        kind=ep["kind"],
                        rig=name,
                        camera=cam_name,
                        ticks=len(obj),
                        obj_mm=1000 * np.linalg.norm(pred - obj, axis=1).mean(),
                        relative_fk_mm=np.linalg.norm(1000 * (pred - pad) - relative, axis=1).mean(),
                        pad_mm=np.linalg.norm(1000 * (obj - pad) - relative, axis=1).mean(),
                        cv_dlt_max_mm=1000 * np.linalg.norm(cv_points - obj, axis=1).max(),
                        ray_reproj_px=np.linalg.norm(
                            (project_rig(pred, rig) - xy)[:, camera] * size, axis=1
                        ).mean(),
                        truth_reproj_px=np.linalg.norm(
                            (project_rig(obj, rig) - xy)[:, camera] * size, axis=1
                        ).mean(),
                        translation_mm=1000 * np.linalg.norm(rig[camera, :3] - truth[camera, :3]),
                        rotation_deg=np.rad2deg(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))),
                        rgb_reconstructed=int(np.isfinite(rgb_pred).all(axis=1).sum()),
                        rgb_obj_mm=1000 * np.nanmean(np.linalg.norm(rgb_pred - obj, axis=1)),
                        native_quantized_mm=native_mm,
                        resized_quantized_mm=resized_mm,
                    )
                )
    write_rows(out, rows)


def quantized_error(xy, size, truth, obj):
    centres = (np.floor(xy * size) + 0.5) / size
    return 1000 * np.linalg.norm(reconstruct(centres, truth) - obj, axis=1).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bench", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.bench, a.out)
