"""Register fixed bench texture in RGB frames to surveyed table-plane points."""
import os
from pathlib import Path

import cv2
import numpy as np
from safetensors.numpy import load_file

from .camera_geometry import HEIGHT, SIDE, WIDTH, project, side_corrections

SIZE = np.array([WIDTH, HEIGHT])
_GL_TO_CV = np.diag([1., -1., -1.])
# Judged repetitions may jitter the tripod cameras beyond the public ±1.5 cm / ±1.5° (api.md). ZS_CAL_WIDE=1 accepts
# registrations up to CAL_POS m per axis / CAL_ROT_DEG from nominal and optical-flow matches CAL_FLOW_PX off the guess.
CAL_WIDE = os.environ.get("ZS_CAL_WIDE", "1") == "1"
CAL_POS, CAL_ROT_DEG, CAL_FLOW_PX = (0.055, 8.0, 48) if CAL_WIDE else (0.023, 3.7, 18)


def intrinsics(camera):
    f = HEIGHT / (2 * np.tan(np.deg2rad(camera[12]) / 2))
    return np.array([[f, 0, (WIDTH - 1) / 2], [0, f, (HEIGHT - 1) / 2], [0, 0, 1]])


def unproject(pixel, depth, camera):
    xy1 = np.c_[pixel, np.ones(len(pixel))] @ np.linalg.inv(intrinsics(camera)).T
    rays = xy1 @ _GL_TO_CV @ camera[3:12].reshape(3, 3).T
    return camera[:3] + depth[:, None] * rays


def _fit(xyz, xy, nominal):
    k = intrinsics(nominal)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, xy, k, None, iterationsCount=150, reprojectionError=1.15, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inliers is None or len(inliers) < 9:
        return None
    ix = inliers.ravel()
    if min(np.ptp(xy[ix], axis=0)) < 17:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(xyz[ix], xy[ix], k, None, rvec, tvec)
    r = cv2.Rodrigues(rvec)[0]
    position = (-r.T @ tvec).ravel()
    rot = r.T @ _GL_TO_CV
    if np.max(np.abs(position - nominal[:3])) > CAL_POS:
        return None
    delta_r = cv2.Rodrigues(nominal[3:12].reshape(3, 3).T @ rot)[0]
    if np.linalg.norm(delta_r) > np.deg2rad(CAL_ROT_DEG):
        return None
    camera = np.r_[position, rot.ravel(), nominal[-1]]
    error = np.linalg.norm(project(xyz[ix], camera)[0] * SIZE - 0.5 - xy[ix], axis=1)
    return camera, len(ix), float(np.median(error))


def _register(image, reference, points, xyz, nominal):
    guess = project(xyz, nominal)[0] * SIZE - 0.5
    start = points.astype(np.float32).reshape(-1, 1, 2)
    opts = dict(winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.015),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=0.0001)
    fit, good, _ = cv2.calcOpticalFlowPyrLK(reference, image, start, guess.astype(np.float32).reshape(-1, 1, 2), **opts)
    if fit is None:
        return None
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(image, reference, fit, start.copy(), **opts)
    if reverse is None:
        return None
    fit = fit.reshape(-1, 2)
    valid = good.ravel().astype(bool) & back.ravel().astype(bool)
    valid &= np.linalg.norm(reverse.reshape(-1, 2) - points, axis=1) < 0.65
    valid &= np.linalg.norm(fit - guess, axis=1) < CAL_FLOW_PX
    return _fit(xyz[valid], fit[valid], nominal) if valid.sum() >= 9 else None


class SideCalibrator:
    def __init__(self, weights: Path):
        self.templates = load_file(weights / "bench_calibration.safetensors")

    def estimate(self, images):
        """Return calibrated_rig corrections in left/wrist/right order and per-side fit counts."""
        cameras = np.empty((3, 13))
        matches = []
        for i, (label, nominal) in enumerate(zip(("left", "right"), SIDE, strict=True)):
            gray = cv2.cvtColor(images[2 * i], cv2.COLOR_RGB2GRAY)
            candidates = []
            for image, points, xyz in zip(*(self.templates[f"{label}_{key}"] for key in ("rgb", "xy", "xyz")), strict=True):
                valid = np.isfinite(points[:, 0])
                candidate = _register(gray, image, points[valid], xyz[valid], nominal) if valid.sum() >= 9 else None
                if candidate is not None:
                    candidates.append(candidate)
            best = max(candidates, key=lambda match: (match[1], -match[2])) if candidates else (nominal, 0, 0)
            cameras[2 * i] = best[0]
            matches.append(best[1])
        return np.insert(side_corrections(cameras), 1, 0, axis=0), tuple(matches)
