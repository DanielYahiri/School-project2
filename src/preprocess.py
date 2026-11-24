"""Prétraitement : segmentation fève / fond, normalisation, augmentation."""
import cv2
import numpy as np
from typing import cast

from scipy import ndimage

def _largest_filled(m) -> np.ndarray:
    """Plus grande composante connexe du masque, trous comblés."""
    lbl, k = cast(tuple, ndimage.label(m))
    lbl = np.asarray(lbl, dtype=np.int64)
    if k:
        m = lbl == (np.argmax(np.bincount(lbl.ravel())[1:]) + 1)
    return np.asarray(ndimage.binary_fill_holes(m), dtype=bool)


BG_LAB = np.array([224.0, 127.0, 111.0], np.float32)   # fond (LAB OpenCV 8 bits) : médiane des coins, images d'entraînement
SEUIL = 120.0                                              # seuil d'Otsu global sur le score fève/fond, images d'entraînement
SURFACE_MIN = 0.30                                         # en dessous : segmentation jugée non fiable -> segmentation par la couleur


def estimate_background(X, k=4):
    """Couleur médiane du fond (LAB 8 bits), estimée sur les coins k × k des images."""
    lab = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2LAB) for x in X]).astype(np.float32)
    c = np.concatenate([lab[:, :k, :k], lab[:, :k, -k:], lab[:, -k:, :k], lab[:, -k:, -k:]], axis=1)
    return np.median(c.reshape(-1, 3), axis=0)


def bean_score(img, bg=BG_LAB, w=5.0):
    """Écart au fond par pixel : clarté (si plus sombre que le fond) et couleur (a*, b*) pondérée par w."""
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = np.clip(bg[0] - L[..., 0], 0, None)
    dab = np.linalg.norm(L[..., 1:] - bg[1:], axis=-1)
    return np.sqrt(dl ** 2 + (w * dab) ** 2)


def estimate_threshold(X, n=600, seed=0, **kw):
    """Seuil d'Otsu global du score, sur un échantillon d'images (entraînement)."""
    from skimage.filters import threshold_otsu
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    return float(threshold_otsu(np.concatenate([bean_score(X[i], **kw).ravel() for i in idx])))


def _disk(shape, r=0.47):
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2 <= (r * min(h, w)) ** 2


def color_mask(img, bg=BG_LAB):
    """Segmentation par la couleur : chaque pixel est attribué à la couleur la plus proche (plan a*b*),
    entre celle du fond et celle de la fève (médiane du centre de l'image, où se trouve toujours la fève)."""
    L = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    ab = L[..., 1:]
    feve = np.median(ab[_disk(ab.shape[:2], 0.25)], axis=0)
    m = (np.linalg.norm(ab - feve, axis=-1) < np.linalg.norm(ab - bg[1:], axis=-1)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return _largest_filled(m)


def bean_mask(img, bg=BG_LAB, t=SEUIL, w=5.0, surface_min=SURFACE_MIN, return_fallback=False):
    """Masque de la fève : score > seuil global, nettoyage morphologique, plus grande composante, trous comblés.
    Si la surface obtenue est trop faible (fève pâle et floue, proche du fond), on bascule sur color_mask."""
    s = cv2.GaussianBlur(bean_score(img, bg, w), (5, 5), 0)
    m = (s > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = _largest_filled(m)
    fb = m.mean() < surface_min
    if fb:
        m = color_mask(img, bg)
    return (m, fb) if return_fallback else m


def bean_masks(X, return_fallback=False, **kw):
    out = [cast(tuple, bean_mask(x, return_fallback=True, **kw)) for x in X]
    M = np.stack([np.asarray(o[0], dtype=bool) for o in out])
    return (M, np.array([bool(o[1]) for o in out])) if return_fallback else M


def normalize(X):
    """uint8 [0, 255] -> float32 [0, 1]."""
    return X.astype(np.float32) / 255.0


def channel_stats(X):
    """Moyenne et écart-type par canal (à calculer sur l'entraînement uniquement), images dans [0, 1]."""
    F = normalize(X).reshape(-1, X.shape[-1])
    return F.mean(0), F.std(0)


def augment(img, rng, rot=180, flip=True, shift=0.1, bright=0.08):
    """Transformation aléatoire plausible d'une image d'entraînement (uint8 RGB).
    Le fond découvert par la rotation ou la translation est rempli par la couleur médiane du fond du jeu de données.
    La variation de luminosité (± bright) reste faible : la couleur est discriminante."""
    h, w = img.shape[:2]
    fill = tuple(int(v) for v in cv2.cvtColor(BG_LAB.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0])
    out = img
    if flip and rng.random() < 0.5:
        out = out[:, ::-1]
    if flip and rng.random() < 0.5:
        out = out[::-1]
    a = rng.uniform(-rot, rot)
    tx, ty = rng.uniform(-shift, shift, 2) * (w, h)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(np.ascontiguousarray(out), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    if bright:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(1 - bright, 1 + bright), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out
