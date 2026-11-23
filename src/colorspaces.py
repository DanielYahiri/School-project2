"""Espaces de couleur : conversions (images uint8 RGB), unités physiques, représentations E1–E7."""
import cv2
import numpy as np

_CONV = {
    "HSV": cv2.COLOR_RGB2HSV,
    "LAB": cv2.COLOR_RGB2LAB,
    "YCbCr": cv2.COLOR_RGB2YCrCb,   # ordre OpenCV : Y, Cr, Cb
    "HLS": cv2.COLOR_RGB2HLS,
}
SPACES = ["RGB", *_CONV]

CHANNELS = {
    "RGB": ["R", "G", "B"],
    "HSV": ["H", "S", "V"],
    "LAB": ["L*", "a*", "b*"],
}
UNITS = {"R": "0–255", "G": "0–255", "B": "0–255", "H": "degrés", "S": "0–1", "V": "0–1",
         "L*": "0–100", "a*": "vert − / rouge +", "b*": "bleu − / jaune +"}

REPRESENTATIONS = {
    "E1": ("RGB",),
    "E2": ("HSV",),
    "E3": ("LAB",),
    "E5": ("RGB", "HSV"),
    "E6": ("RGB", "LAB"),
    "E7": ("RGB", "HSV", "LAB"),
}


def convert(img, space):
    return img if space == "RGB" else cv2.cvtColor(img, _CONV[space])


def convert_batch(X, space):
    return X if space == "RGB" else np.stack([convert(x, space) for x in X])


def stack_spaces(img, spaces=("RGB", "HSV", "LAB")):
    """Fusion multi-espaces : concatène les canaux -> (H, W, 3*len(spaces))."""
    return np.concatenate([convert(img, s) for s in spaces], axis=-1)


def to_physical(A, space):
    """Valeurs OpenCV 8 bits -> unités usuelles (float32).
    HSV : H en degrés (0–360), S et V dans [0, 1] ; LAB : L* dans [0, 100], a* et b* centrés sur 0."""
    A = np.asarray(A, np.float32)
    if space == "HSV":
        return A * np.array([2.0, 1 / 255, 1 / 255], np.float32)
    if space == "LAB":
        return (A - np.array([0, 128, 128], np.float32)) * np.array([100 / 255, 1, 1], np.float32)
    return A


def hue_mean(h_deg, weights=None):
    """Moyenne circulaire de la teinte (degrés), pondérée (par la saturation en général)."""
    w = np.ones_like(h_deg) if weights is None else weights
    t = np.deg2rad(h_deg)
    return np.rad2deg(np.arctan2((w * np.sin(t)).sum(), (w * np.cos(t)).sum())) % 360


def color_summary(X, masks, spaces=("RGB", "HSV", "LAB")):
    """Couleur médiane de la fève par image (pixels du masque), en unités physiques.
    La teinte H est résumée par sa moyenne circulaire pondérée par la saturation."""
    rows = []
    for x, m in zip(X, masks):
        r = {}
        for sp in spaces:
            P = to_physical(convert(x, sp)[m], sp)
            for c, name in enumerate(CHANNELS[sp]):
                r[name] = hue_mean(P[:, 0], P[:, 1]) if name == "H" else float(np.median(P[:, c]))
        rows.append(r)
    import pandas as pd
    return pd.DataFrame(rows)


def features_for(summary, spaces):
    """Matrice (n, d) des couleurs médianes pour une représentation ; H -> (cos H, sin H)."""
    cols = []
    for sp in spaces:
        for name in CHANNELS[sp]:
            if name == "H":
                t = np.deg2rad(summary["H"].to_numpy())
                cols += [np.cos(t), np.sin(t)]
            else:
                cols.append(summary[name].to_numpy())
    return np.column_stack(cols)
