"""Side-view agreement with the supplied goal at a camera-projected part or seat."""
import numpy as np

from .camera_geometry import project


def features(current, goal, cams, point, radius):
    """Fixed-length descriptor of two side crops, invariant to which view sees the bigger change."""
    rows = []
    for now, target, cam in zip(current, goal, cams, strict=True):
        uv, visible = project(np.asarray(point), np.asarray(cam))
        h, w = now.shape[:2]
        depth = -((point - cam[:3]) @ cam[3:12].reshape(3, 3)[:, 2])
        if not visible or depth <= .01:
            return None
        x, y = np.rint(uv * [w, h] - .5).astype(int)
        size = int(np.clip(h * radius / (2 * depth * np.tan(np.deg2rad(cam[-1] / 2))), 3, 17))
        if min(x-size, y-size, w-1-x-size, h-1-y-size) < 0:
            return None
        crop = np.s_[y-size:y+size+1, x-size:x+size+1]
        delta = np.max(np.abs(now[crop].astype(float) - target[crop]), axis=-1) / 255.
        near = delta[size//2:2*size+1-size//2, size//2:2*size+1-size//2]
        rows.append([np.mean(z > t) for z in [delta, near] for t in [.04, .10, .20, .35]]
                    + [float(np.mean(z)) for z in [delta, near]])
    a, b = rows
    return np.r_[np.minimum(a, b), np.maximum(a, b), (np.array(a)+b)/2].tolist()
