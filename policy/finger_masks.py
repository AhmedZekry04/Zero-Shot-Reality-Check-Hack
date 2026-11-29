"""Robotiq 2F-140 finger pixels in the 256x144 wrist image vs the gripper opening (obs proprio "gripper").

Engine segmentation renders (the camera rides on the gripper, so the fingers' pixels depend only on the opening);
free closing, so a finger pressed on a part may differ by a pixel or two. zlib + base64 of np.packbits per opening.
"""
import base64
import zlib

import numpy as np

FRACTIONS = (0.073, 0.1, 0.147, 0.197, 0.247, 0.297, 0.347, 0.397, 0.447, 0.497, 0.547, 0.597, 0.647, 0.697, 0.747, 0.797, 0.847, 0.897, 0.947, 0.997)
_DATA = (
    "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"
    "Jx6dN+btAH3Gh/g8MW+HZ7bsLh2dJ+b8/1WVho0="
)
_MASKS = None


def masks():
    """(fractions, bool masks [n, 144, 256]) sorted by opening."""
    global _MASKS
    if _MASKS is None:
        bits = np.frombuffer(zlib.decompress(base64.b64decode("".join(_DATA))), np.uint8)
        _MASKS = np.unpackbits(bits.reshape(len(FRACTIONS), -1), axis=1)[:, :144 * 256].reshape(-1, 144, 256).astype(bool)
    return np.asarray(FRACTIONS), _MASKS
