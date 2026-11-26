"""Partie II : caractéristiques couleur (statistiques, histogrammes) et texture (GLCM, LBP, Gabor, HOG),
calculées canal par canal dans RGB, HSV et LAB, sur les pixels de la fève."""
import time

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

from .colorspaces import CHANNELS, convert, to_physical
from .config import FEAT_DIR

# Bornes fixes par canal (unités usuelles) : histogrammes et quantification pour la texture.
# H est exprimée de -180 à 180° : les teintes des fèves sont autour de 0° (rouge), ce qui évite la coupure 359°/0°.
RANGES = {"R": (0, 255), "G": (0, 255), "B": (0, 255),
          "H": (-180, 180), "S": (0, 1), "V": (0, 1),
          "L*": (0, 100), "a*": (-10, 40), "b*": (-40, 30)}
ALL_CHANNELS = [c for sp in ("RGB", "HSV", "LAB") for c in CHANNELS[sp]]

COULEUR = ["stats", "hist"]
TEXTURE = ["glcm", "lbp", "gabor", "hog"]
FAMILLES = COULEUR + TEXTURE

N_BINS = 16
GLCM_LEVELS, GLCM_DIST = 32, (1, 2)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = {"contrast": "contraste", "homogeneity": "homogeneite", "energy": "energie", "correlation": "correlation"}
LBP_P, LBP_R = 8, 1
GABOR_LAMBDAS, GABOR_THETAS = (4, 8), (0, 45, 90, 135)
HOG_ORIENT, HOG_CELL = 9, 20


def _gabor_bank():
    bank = {}
    for lam in GABOR_LAMBDAS:
        for th in GABOR_THETAS:
            args = dict(ksize=(15, 15), sigma=0.56 * lam, theta=np.deg2rad(th), lambd=lam, gamma=0.5)
            k0, k1 = cv2.getGaborKernel(psi=0, **args), cv2.getGaborKernel(psi=np.pi / 2, **args)
            # moyenne nulle : le filtre ne répond qu'aux variations, pas au niveau moyen du canal
            bank[(lam, th)] = (k0 - k0.mean(), k1 - k1.mean())
    return bank


GABOR = _gabor_bank()


def channels(img):
    """Image RGB uint8 -> {canal: tableau 2D en unités usuelles}, H signée (-180 à 180°)."""
    out = {}
    for sp in ("RGB", "HSV", "LAB"):
        A = to_physical(convert(img, sp), sp)
        for c, name in enumerate(CHANNELS[sp]):
            a = A[..., c]
            out[name] = (a + 180) % 360 - 180 if name == "H" else a
    return out


def scaled(a, name):
    """Canal ramené dans [0, 1] selon ses bornes fixes."""
    lo, hi = RANGES[name]
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)


def filled(u, m):
    """Fond remplacé par la valeur moyenne de la fève : la texture ne mesure pas le contour fève/fond."""
    u = u.copy()
    u[~m] = u[m].mean()
    return u


def glcm_matrix(u, m, d=1):
    """GLCM des seuls couples de pixels de la fève (niveau 0 réservé au fond puis retiré), par angle."""
    q = np.where(m, 1 + np.minimum((u * GLCM_LEVELS).astype(int), GLCM_LEVELS - 1), 0).astype(np.uint8)
    P = graycomatrix(q, [d], GLCM_ANGLES, levels=GLCM_LEVELS + 1, symmetric=True)[1:, 1:].astype(float)
    return P / np.maximum(P.sum(axis=(0, 1), keepdims=True), 1)


def lbp_codes(u):
    return local_binary_pattern((u * 255).astype(np.uint8), LBP_P, LBP_R, method="uniform")


def gabor_magnitude(u, lam, th):
    k0, k1 = GABOR[(lam, th)]
    return np.hypot(cv2.filter2D(u, cv2.CV_32F, k0), cv2.filter2D(u, cv2.CV_32F, k1))


def inner(m, r):
    """Masque érodé de r pixels : écarte la bordure, où les filtres voient encore la transition fève / fond."""
    e = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
    return e if e.sum() >= 50 else m


def channel_features(a, m, name, m_lbp=None, m_gab=None):
    """Toutes les caractéristiques d'un canal -> {(famille, nom): valeur}."""
    m_lbp = inner(m, LBP_R + 1) if m_lbp is None else m_lbp
    m_gab = inner(m, 4) if m_gab is None else m_gab
    f, v = {}, a[m].astype(np.float64)
    for k, val in zip(["moyenne", "variance", "ecart_type", "min", "max", "asymetrie", "aplatissement"],
                      [v.mean(), v.var(), v.std(), v.min(), v.max(), skew(v), kurtosis(v)]):
        f[("stats", k)] = val
    h, _ = np.histogram(np.clip(v, *RANGES[name]), bins=N_BINS, range=RANGES[name])
    f.update({("hist", f"b{i:02d}"): x for i, x in enumerate(h / h.sum())})

    u = scaled(a, name)
    for d in GLCM_DIST:
        P = glcm_matrix(u, m, d)
        for prop, nom in GLCM_PROPS.items():
            f[("glcm", f"{nom}_d{d}")] = np.nan_to_num(graycoprops(P, prop)).mean()

    uf = filled(u, m)
    h, _ = np.histogram(lbp_codes(uf)[m_lbp], bins=LBP_P + 2, range=(0, LBP_P + 2))
    f.update({("lbp", f"motif{i:02d}"): x for i, x in enumerate(h / h.sum())})
    for (lam, th) in GABOR:
        g = gabor_magnitude(uf, lam, th)[m_gab]
        f[("gabor", f"l{lam}_t{th}_moy")], f[("gabor", f"l{lam}_t{th}_et")] = g.mean(), g.std()
    H = hog(uf, orientations=HOG_ORIENT, pixels_per_cell=(HOG_CELL, HOG_CELL), cells_per_block=(1, 1))
    f.update({("hog", f"{i:03d}"): x for i, x in enumerate(H)})
    return f


def image_features(img, m):
    row, m_lbp, m_gab = {}, inner(m, LBP_R + 1), inner(m, 4)
    for name, a in channels(img).items():
        row.update({f"{name}|{fam}|{k}": x for (fam, k), x in channel_features(a, m, name, m_lbp, m_gab).items()})
    return row


def extract_all(X, masks, verbose=True):
    t0 = time.time()
    F = pd.DataFrame([image_features(x, m) for x, m in zip(X, masks)]).astype(np.float32)
    if verbose:
        print(f"{len(F)} images · {F.shape[1]} caractéristiques · {time.time() - t0:.0f} s")
    return F


FEAT_FILE = FEAT_DIR / "caracteristiques.npz"


def save_features(meta, F, path=FEAT_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, F=F.to_numpy(np.float32), columns=np.array(F.columns, dtype=str),
                        path_img=meta["path"].to_numpy(str))


def load_features(meta=None, path=FEAT_FILE):
    """Matrice enregistrée -> DataFrame (lignes alignées sur meta['path'] si meta est fourni)."""
    z = np.load(path, allow_pickle=False)
    F = pd.DataFrame(z["F"], columns=z["columns"], index=z["path_img"])
    return F if meta is None else F.loc[meta["path"].to_numpy()].reset_index(drop=True)


def parse(col):
    return tuple(col.split("|"))


def select(columns, spaces, kind="les deux"):
    """Colonnes d'une représentation (ex. ('RGB', 'LAB')) pour 'couleur', 'texture' ou 'les deux'."""
    fams = {"couleur": COULEUR, "texture": TEXTURE, "les deux": FAMILLES}[kind]
    chans = {c for sp in spaces for c in CHANNELS[sp]}
    return [c for c in columns if parse(c)[0] in chans and parse(c)[1] in fams]
