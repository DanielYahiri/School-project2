"""Conversions RGB -> HSV, LAB, YCbCr, HLS (images uint8 RGB)."""
import cv2
import numpy as np

_CONV = {
    "HSV": cv2.COLOR_RGB2HSV,
    "LAB": cv2.COLOR_RGB2LAB,
    "YCbCr": cv2.COLOR_RGB2YCrCb,   # ordre OpenCV : Y, Cr, Cb
    "HLS": cv2.COLOR_RGB2HLS,
}
SPACES = ["RGB", *_CONV]


def convert(img, space):
    return img if space == "RGB" else cv2.cvtColor(img, _CONV[space])


def convert_batch(X, space):
    return X if space == "RGB" else np.stack([convert(x, space) for x in X])


def stack_spaces(img, spaces=("RGB", "HSV", "LAB")):
    """Fusion multi-espaces : concatène les canaux -> (H, W, 3*len(spaces))."""
    return np.concatenate([convert(img, s) for s in spaces], axis=-1)
