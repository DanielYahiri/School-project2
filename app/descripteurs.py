"""Décomposition d'une image dans les espaces de couleur (comme au notebook 02) et descripteurs de texture
(comme au notebook 03), calculés avec le code du projet (src/features.py). Ces vues servent à l'analyse :
le réseau M3 ne reçoit que l'image RGB et apprend ses propres filtres."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import colormaps
from skimage.feature import graycoprops, hog

from src import features as ft
from src.colorspaces import convert, to_physical

# mêmes canaux, palettes et bornes que la figure « décomposition » du notebook 02
PANNEAUX = [("RGB", 0, "R", "gray", (0, 255)), ("RGB", 1, "G", "gray", (0, 255)), ("RGB", 2, "B", "gray", (0, 255)),
            ("HSV", 0, "H · teinte", "twilight", (0, 360)), ("HSV", 1, "S · saturation", "gray", (0, 1)),
            ("HSV", 2, "V · valeur", "gray", (0, 1)), ("LAB", 0, "L* · clarté", "gray", (0, 100)),
            ("LAB", 1, "a* · vert → rouge", "PiYG_r", (-40, 40)), ("LAB", 2, "b* · bleu → jaune", "PuOr_r", (-40, 40))]


def en_couleurs(a: np.ndarray, cmap: str, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Tableau 2D -> image RGB uint8 avec une palette matplotlib ; les NaN (fond) deviennent blancs."""
    a = a.astype(np.float64)
    ok = ~np.isnan(a)
    lo = np.nanmin(a) if lo is None else lo
    hi = np.nanmax(a) if hi is None else hi
    u = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = (colormaps[cmap](u)[..., :3] * 255).astype(np.uint8)
    rgb[~ok] = 255
    return rgb


# canaux qui apportent une information distincte ; G, B, V et L* répètent presque R (la clarté)
CANAUX_DISTINCTS = ("R", "H · teinte", "S · saturation", "a* · vert → rouge", "b* · bleu → jaune")


def decomposition(img: np.ndarray, tous: bool = False) -> list[tuple[str, np.ndarray]]:
    vues = [("Image", img)]
    for sp, ch, titre, cmap, (lo, hi) in PANNEAUX:
        if not tous and titre not in CANAUX_DISTINCTS:
            continue
        vues.append((titre, en_couleurs(to_physical(convert(img, sp), sp)[..., ch], cmap, lo, hi)))
    return vues


def texture(img: np.ndarray, m: np.ndarray) -> dict:
    """Vues et valeurs des descripteurs de texture sur la clarté L*, pixels de la fève uniquement."""
    L = ft.channels(img)["L*"]
    u = ft.filled(ft.scaled(L, "L*"), m)
    m_lbp, m_gab = ft.inner(m, ft.LBP_R + 1), ft.inner(m, 4)
    lbp = ft.lbp_codes(u)
    gab = {t: ft.gabor_magnitude(u, 4, t) for t in ft.GABOR_THETAS}
    _, hog_img = hog(u, orientations=ft.HOG_ORIENT, pixels_per_cell=(10, 10), cells_per_block=(1, 1), visualize=True)
    P = ft.glcm_matrix(ft.scaled(L, "L*"), m, 1)
    vues = [("Fève", img, "Image analysée (60 × 60 px)"),
            ("Clarté L*", en_couleurs(np.where(m, u, np.nan), "gray", 0, 1), "Canal sur lequel la texture est mesurée"),
            ("LBP : motifs locaux", en_couleurs(np.where(m_lbp, lbp, np.nan), "tab10", 0, ft.LBP_P + 1),
             "Chaque couleur = un type de motif autour du pixel (plat, bord, coin…)"),
            ("Gabor : énergie (4 px)", en_couleurs(np.where(m_gab, sum(gab.values()), np.nan), "magma"),
             "Réponse aux stries fines, toutes orientations"),
            ("HOG : contours", en_couleurs(np.where(m, hog_img, 0), "gray_r"), "Orientation dominante des contours par case"),
            ("GLCM (L*, 1 px)", en_couleurs(np.log10(P[:, :, 0].mean(axis=2) + 1e-4), "viridis"),
             "Fréquence des paires de niveaux voisins : diagonale = texture lisse")]
    glcm = {nom: float(np.nan_to_num(graycoprops(P, prop)).mean()) for prop, nom in
            [("contrast", "Contraste"), ("homogeneity", "Homogénéité"), ("energy", "Énergie"), ("correlation", "Corrélation")]}
    h, _ = np.histogram(lbp[m_lbp], bins=ft.LBP_P + 2, range=(0, ft.LBP_P + 2))
    return {"vues": vues, "glcm": glcm, "lbp": (h / max(h.sum(), 1)).tolist(),
            "gabor": {f"{t}°": float(g[m_gab].mean()) for t, g in gab.items()}}
