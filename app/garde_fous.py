"""Garde-fous appliqués AVANT la prédiction, sans modifier le modèle ni son prétraitement.

1. Détection de plusieurs fèves : sur un fond clair et uni, les fèves sont séparées par composantes connexes ;
   chacune est découpée puis classée comme une photo à part.
2. Rejet hors domaine : l'image est décrite par la représentation interne du réseau (vecteur de 1 280 valeurs
   avant la couche de décision) et comparée aux 3 519 images d'entraînement par deux mesures
   complémentaires : distance de Mahalanobis aux trois catégories et distance cosinus aux 10 plus proches voisins.
   Les seuils sont fixés pour que 99,5 % des fèves de test passent chaque mesure.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import inference as inf
from src import dl

STATS_OOD = Path(__file__).resolve().parent / "assets" / "ood.npz"

# détection des fèves
DELTA_FOND = 22.0        # écart de couleur (LAB) au fond au-delà duquel un pixel appartient à un objet
FOND_UNI_MAX = 14.0      # écart de couleur (LAB) au fond toléré pour un pixel du bord
PART_FOND_MIN = 0.45     # part du bord qui doit être du fond pour parler de fond uni
L_FOND_MIN = 150         # fond clair (clarté LAB sur 255)
AIRE_MIN = 0.015         # une fève occupe au moins 1,5 % de l'image…
AIRE_REL_MIN = 0.25      # … et au moins le quart de la plus grande fève
COTE_TRAVAIL = 480       # la détection travaille sur une copie réduite (rapide), les découpes sur l'original


# ---------------------------------------------------------------- 1. plusieurs fèves
@dataclass
class Detection:
    fond_uni: bool
    boites: list            # (x0, y0, x1, y1) dans l'image originale, une par fève détectée

    @property
    def n(self) -> int:
        return len(self.boites)


def detecter_feves(img: np.ndarray) -> Detection:
    h, w = img.shape[:2]
    f = COTE_TRAVAIL / max(h, w)
    petit = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else img
    f = petit.shape[1] / w
    lab = cv2.cvtColor(petit, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(2, int(0.03 * min(lab.shape[:2])))
    bord = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # fond = couleur des pixels les plus clairs du bord (fèves sombres sur fond clair)
    clairs = bord[bord[:, 0] >= np.quantile(bord[:, 0], 0.6)]
    fond = np.median(clairs, 0)
    part_fond = float((np.linalg.norm(bord - fond, axis=1) < FOND_UNI_MAX).mean())
    if part_fond < PART_FOND_MIN or fond[0] < L_FOND_MIN:
        return Detection(False, [])
    objet = (np.linalg.norm(lab - fond, axis=2) > DELTA_FOND).astype(np.uint8)
    k = max(3, int(0.015 * min(objet.shape)) | 1)
    objet = cv2.morphologyEx(objet, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    objet = cv2.morphologyEx(objet, cv2.MORPH_CLOSE, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(objet, 8)
    aires = stats[1:, cv2.CC_STAT_AREA]
    if len(aires) == 0:
        return Detection(True, [])
    total = objet.shape[0] * objet.shape[1]
    garde = [i for i, a in enumerate(aires, 1) if a >= AIRE_MIN * total and a >= AIRE_REL_MIN * aires.max()]
    boites = []
    for i in garde:
        x, y, bw, bh = stats[i, :4]
        boites.append(tuple(int(round(v / f)) for v in (x, y, x + bw, y + bh)))
    boites.sort(key=lambda t: (t[1] // max(1, int(0.25 * h)), t[0]))  # lecture de gauche à droite, ligne par ligne
    return Detection(True, boites)


def decouper(img: np.ndarray, boite: tuple, marge: float = 0.18) -> np.ndarray:
    """Carré centré sur la fève, avec une marge de fond comme dans les photos d'entraînement."""
    x0, y0, x1, y1 = boite
    c = int(max(x1 - x0, y1 - y0) * (1 + 2 * marge))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    fond = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), 0).astype(np.uint8)
    toile = np.empty((c, c, 3), np.uint8)
    toile[:] = fond
    sx0, sy0 = cx - c // 2, cy - c // 2
    a0, b0 = max(0, sx0), max(0, sy0)
    a1, b1 = min(img.shape[1], sx0 + c), min(img.shape[0], sy0 + c)
    toile[b0 - sy0:b1 - sy0, a0 - sx0:a1 - sx0] = img[b0:b1, a0:a1]
    return toile


def en_png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- 2. hors domaine
class DetecteurHorsDomaine:
    def __init__(self, m: inf.Modele, chemin: Path = STATS_OOD):
        d = np.load(chemin)
        self.m = m
        self.mus, self.precision = d["mus"].astype(np.float32), d["precision"].astype(np.float32)
        self.voisins = d["voisins"].astype(np.float32)
        self.seuil_maha, self.seuil_knn = float(d["seuil_maha"]), float(d["seuil_knn"])

    def caracteristiques(self, imgs: list[np.ndarray]) -> np.ndarray:
        a = np.stack([(dl.channels_of(x, self.m.espaces) - self.m.stats[0]) / self.m.stats[1] for x in imgs])
        x = torch.from_numpy(a.transpose(0, 3, 1, 2).copy()).float().to(dl.DEVICE)
        with torch.inference_mode():
            return self.m.net.features(x).float().cpu().numpy()

    def scores(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        maha = np.min([np.einsum("ij,jk,ik->i", F - mu, self.precision, F - mu) for mu in self.mus], 0) ** 0.5
        f = F / np.linalg.norm(F, axis=1, keepdims=True)
        knn = 1 - np.sort(f @ self.voisins.T, 1)[:, -10:].mean(1)
        return maha, knn

    def evaluer(self, img60: np.ndarray) -> dict:
        maha, knn = (v[0] for v in self.scores(self.caracteristiques([img60])))
        return {"maha": float(maha), "knn": float(knn), "hors_domaine": bool(maha > self.seuil_maha or knn > self.seuil_knn),
                "rapport": float(max(maha / self.seuil_maha, knn / self.seuil_knn))}


def calibrer(m: inf.Modele, train_imgs, test_imgs, test_y, train_y, quantile: float = 0.995) -> dict:
    """Statistiques et seuils, enregistrés dans assets/ood.npz par precalcul.py."""
    det = DetecteurHorsDomaine.__new__(DetecteurHorsDomaine)
    det.m = m
    Ftr = np.concatenate([det.caracteristiques(train_imgs[i:i + 128]) for i in range(0, len(train_imgs), 128)])
    Fte = np.concatenate([det.caracteristiques(test_imgs[i:i + 128]) for i in range(0, len(test_imgs), 128)])
    from sklearn.covariance import LedoitWolf
    mus = np.stack([Ftr[train_y == c].mean(0) for c in range(3)])
    lw = LedoitWolf().fit(np.concatenate([Ftr[train_y == c] - mus[c] for c in range(3)]))
    det.mus, det.precision = mus.astype(np.float32), lw.precision_.astype(np.float32)
    det.voisins = (Ftr / np.linalg.norm(Ftr, axis=1, keepdims=True)).astype(np.float32)
    maha, knn = det.scores(Fte)
    s_maha, s_knn = np.quantile(maha, quantile), np.quantile(knn, quantile)
    rejet = float(((maha > s_maha) | (knn > s_knn)).mean())
    return {"mus": det.mus, "precision": det.precision, "voisins": det.voisins.astype(np.float16),
            "seuil_maha": s_maha, "seuil_knn": s_knn, "rejet_test": rejet}


# ---------------------------------------------------------------- verdict combiné
SEUIL_HORS_DOMAINE = 1.30   # rapport au seuil au-delà duquel aucune catégorie n'est affichée par défaut


def image_uniforme(img: np.ndarray) -> bool:
    lab = cv2.cvtColor(cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(lab.reshape(-1, 3).std(0).max()) < 6.0


def niveau(ood: dict | None, objet: dict | None = None) -> tuple[str, str]:
    """(code, libellé) : 'conforme', 'eloignee' ou 'hors'.

    Une image éloignée des photos d'entraînement n'est gardée (avec réserve) que si elle montre un objet isolé et
    compact sur un fond clair, comme une fève ; sinon (texte, capture d'écran, scène, fond sombre) elle est refusée."""
    if ood is None:
        return "conforme", "Non vérifié"
    if ood.get("vide"):
        return "hors", "Aucune fève détectée"
    r = ood["rapport"]
    if r <= 1:
        return "conforme", "Proche des photos d'entraînement"
    if r > SEUIL_HORS_DOMAINE:
        return "hors", "Hors domaine"
    if objet is not None and not ressemble_a_une_feve(objet):
        return "hors", "Pas une fève isolée sur fond clair"
    return "eloignee", "Éloignée des photos d'entraînement"


def verdict(v: dict) -> tuple[str, str]:
    """Niveau à partir du résultat complet des garde-fous (etat.verifier)."""
    return niveau(v["ood"], v.get("objet"))


# ---------------------------------------------------------------- 3. « est-ce un objet isolé, de forme compacte ? »
def objet_principal(img: np.ndarray, cote: int = 240) -> dict:
    """Cherche l'objet principal sur un fond clair : part de l'image, compacité (solidité) et clarté du fond.

    Une fève isolée donne un seul objet compact ; un texte, une capture d'écran ou une scène donnent des objets
    morcelés, ou un fond sombre ou chargé."""
    petit = cv2.resize(img, (cote, cote), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(petit, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = 4
    bord = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    fond = np.median(bord[bord[:, 0] >= np.quantile(bord[:, 0], 0.6)], 0)
    objet = (np.linalg.norm(lab - fond, axis=2) > DELTA_FOND).astype(np.uint8)
    objet = cv2.morphologyEx(objet, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(objet, 8)
    if n <= 1:
        return {"part": 0.0, "solidite": 0.0, "dominance": 0.0, "fond_clair": bool(fond[0] >= L_FOND_MIN)}
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    aire = float(stats[i, cv2.CC_STAT_AREA])
    contours, _ = cv2.findContours((etiq == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    enveloppe = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
    return {"part": aire / cote ** 2, "solidite": aire / max(enveloppe, 1.0),
            "dominance": aire / max(float(objet.sum()), 1.0), "fond_clair": bool(fond[0] >= L_FOND_MIN)}


def ressemble_a_une_feve(o: dict) -> bool:
    return (o["fond_clair"] and 0.08 <= o["part"] <= 0.95 and o["solidite"] >= 0.65 and o["dominance"] >= 0.70)
