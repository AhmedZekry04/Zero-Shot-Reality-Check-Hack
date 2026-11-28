"""Training-only RGB image transform for real and simulated LeRobot episodes."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter


def augment_rgb(rgb, rng):
    """Apply randomized per-camera JPEG artifacts, blur, and sensor noise to uint8 HWC RGB."""
    image = Image.fromarray(rgb)
    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.4))))
    if rng.random() < 0.50:
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=int(rng.integers(55, 96)))
        buf.seek(0)
        with Image.open(buf) as jpeg:
            image = jpeg.convert("RGB")
    out = np.array(image)
    if rng.random() < 0.50:
        noise = rng.normal(0, rng.uniform(1, 7), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def measured_delta(action, state):
    """Convert real or sim absolute next-measured labels to measured per-step deltas for BC."""
    out = np.asarray(action, dtype=np.float32).copy()
    out[..., :6] -= np.asarray(state, dtype=np.float32)[..., :6]
    return out
