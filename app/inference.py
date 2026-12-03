"""Partie VIII : logique de l'application, séparée de l'interface (testable sans Streamlit).

Le prétraitement reprend exactement celui de l'entraînement (src/) :
image RGB -> 60 x 60 (même redimensionnement que src.data.load_images) -> [0, 1] -> normalisation
ImageNet -> EfficientNet-B0 (M3), qui agrandit lui-même l'image à 128 x 128.
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import dl  # noqa: E402
from src.colorspaces import CHANNELS, convert, hue_mean, to_physical  # noqa: E402
from src.config import MODELS, SPLIT_CSV, ZIP_PATH  # noqa: E402
from src.interpret import gradcam  # noqa: E402
from src.preprocess import BG_LAB, bean_mask  # noqa: E402

MODEL_PATH = MODELS / "modele_final.pt"

NOMS = ["Catégorie 1", "Catégorie 2", "Catégorie 3"]
COULEURS = ["#8C3F1A", "#C98A12", "#2F8A63"]  # palette validée (contraste, daltonisme)

# Couleur médiane de chaque catégorie, telle que photographiée (fèves de test, notebook 07, figure 6.7)
REFERENCES = pd.DataFrame(
    {"L*": [39, 36, 59], "a*": [18, 15, 15], "b*": [-4, -12, 6],
     "Teinte": ["brun-rouge", "brun violacé, sombre", "brun clair orangé"]},
    index=NOMS,
)

# Contrôles qualité : seuils calibrés sur les 3 519 images d'entraînement
SURFACE_MIN, SURFACE_MAX = 0.40, 0.90   # part de l'image occupée par la fève (≈ percentiles 1 % et 99,5 %)
DISTANCE_FOND_MAX = 45.0                # écart du fond au fond moyen du jeu de données (LAB 8 bits, ≈ percentile 99,5 %)
RATIO_MAX = 1.2                         # au-delà, l'image n'est plus carrée : elle est recadrée au centre


# ---------------------------------------------------------------- modèle
@dataclass
class Modele:
    net: torch.nn.Module
    meta: dict

    @property
    def taille(self) -> int:
        return int(self.meta.get("taille_image", 60))

    @property
    def stats(self):
        return np.float32(self.meta["moyenne"]), np.float32(self.meta["ecart_type"])

    @property
    def espaces(self):
        return tuple(self.meta.get("espaces", ("RGB",)))


def charger_modele(path: Path = MODEL_PATH) -> Modele:
    """Charge le fichier produit par le notebook 07 (poids + tout ce qu'il faut pour prédire)."""
    meta = torch.load(path, map_location=dl.DEVICE, weights_only=True)  # lecture sûre : poids et métadonnées uniquement
    net = dl.build(meta["corps"], meta["tete"], tuple(meta["espaces"]), pretrained=False).to(dl.DEVICE)
    net.load_state_dict(meta.pop("etat"))
    net.eval()
    meta["parametres"] = dl.n_params(net)
    return Modele(net, meta)


# ---------------------------------------------------------------- images
def lire_image(data: bytes) -> np.ndarray:
    """Octets d'un fichier JPG / PNG -> image RGB uint8, orientation EXIF corrigée.
    La transparence éventuelle est remplacée par la couleur du fond des photos d'entraînement.
    Lève ValueError si le fichier n'est pas une image JPG / PNG exploitable."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise ValueError("Fichier illisible : ce n'est pas une image valide.") from e
    if img.format not in FORMATS_ACCEPTES:
        raise ValueError(f"Format {img.format} non pris en charge : utilisez une image JPG ou PNG.")
    if min(img.size) < 16:
        raise ValueError(f"Image trop petite ({img.size[0]} × {img.size[1]} px) : 16 px minimum.")
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        fond = Image.new("RGBA", img.size, tuple(couleur_fond_rgb()) + (255,))
        img = Image.alpha_composite(fond, img)
    return np.asarray(img.convert("RGB"))


def format_image(data: bytes) -> str:
    """Format réel du fichier (lu dans son contenu, pas dans son extension)."""
    try:
        return Image.open(io.BytesIO(data)).format or "inconnu"
    except Exception:
        return "illisible"


FORMATS_ACCEPTES = {"JPEG", "PNG", "MPO"}  # MPO : JPEG produit par certains téléphones


def couleur_fond_rgb() -> np.ndarray:
    return cv2.cvtColor(BG_LAB.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]


def recadrer_carre(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    c = min(h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    return img[y0:y0 + c, x0:x0 + c]


def au_format_modele(img: np.ndarray, taille: int) -> np.ndarray:
    """Même redimensionnement que src.data.load_images (PIL, méthode par défaut)."""
    return np.asarray(Image.fromarray(recadrer_carre(img)).resize((taille, taille)))


# ---------------------------------------------------------------- analyse
@dataclass
class Analyse:
    originale: np.ndarray
    image: np.ndarray            # image vue par le modèle (60 x 60)
    masque: np.ndarray
    probas: np.ndarray
    carte: np.ndarray | None     # Grad-CAM, dans [0, 1]
    couleur: dict                # couleur médiane de la fève (L*, a*, b*, H)
    alertes: list = field(default_factory=list)
    infos: list = field(default_factory=list)
    duree_ms: float = 0.0        # temps d'inférence du réseau seul (hors Grad-CAM et contrôles)
    format: str = ""             # format du fichier importé (JPEG, PNG…)

    @property
    def classe(self) -> int:
        return int(np.argmax(self.probas))

    @property
    def confiance(self) -> float:
        return float(self.probas.max())


def predire(m: Modele, img: np.ndarray) -> np.ndarray:
    a = (dl.channels_of(img, m.espaces) - m.stats[0]) / m.stats[1]
    x = torch.from_numpy(a.transpose(2, 0, 1).copy()).float()[None].to(dl.DEVICE)
    with torch.inference_mode():
        return torch.softmax(m.net(x).float(), 1)[0].cpu().numpy()


def carte_gradcam(m: Modele, img: np.ndarray, classe: int) -> np.ndarray | None:
    """Grad-CAM sur le même bloc qu'au notebook 07 (EfficientNet-B0, bloc 5)."""
    body = m.net.body
    if not isinstance(body, dl.PretrainedBody) or not hasattr(body.net, "features"):
        return None
    a = (dl.channels_of(img, m.espaces) - m.stats[0]) / m.stats[1]
    x = torch.from_numpy(a.transpose(2, 0, 1).copy()).float()[None]
    cam, _ = gradcam(m.net, body.net.features[5], x, target=[classe])
    return cam[0]


def couleur_feve(img: np.ndarray, masque: np.ndarray) -> dict:
    lab = to_physical(convert(img, "LAB")[masque], "LAB")
    hsv = to_physical(convert(img, "HSV")[masque], "HSV")
    h = hue_mean(hsv[:, 0], hsv[:, 1])
    return {"L*": float(np.median(lab[:, 0])), "a*": float(np.median(lab[:, 1])),
            "b*": float(np.median(lab[:, 2])), "H": float((h + 180) % 360 - 180)}


def distance_fond(img: np.ndarray, k: int = 4) -> float:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    coins = np.concatenate([lab[:k, :k], lab[:k, -k:], lab[-k:, :k], lab[-k:, -k:]]).reshape(-1, 3)
    return float(np.linalg.norm(np.median(coins, 0) - BG_LAB))


def analyser(m: Modele, data: bytes, avec_carte: bool = True) -> Analyse:
    originale = lire_image(data)
    img = au_format_modele(originale, m.taille)
    masque, repli = bean_mask(img, return_fallback=True)
    t0 = time.perf_counter()
    probas = predire(m, img)
    duree = (time.perf_counter() - t0) * 1000
    carte = carte_gradcam(m, img, int(np.argmax(probas))) if avec_carte else None
    a = Analyse(originale, img, masque, probas, carte, couleur_feve(img, masque), duree_ms=duree,
                format=format_image(data))

    h, w = originale.shape[:2]
    if max(h, w) / min(h, w) > RATIO_MAX:
        a.infos.append(f"Image rectangulaire ({w} × {h} px) : seul le carré central a été analysé.")
    if min(h, w) > 4 * m.taille:
        a.infos.append(f"Image de {w} × {h} px réduite à {m.taille} × {m.taille} px, la résolution des images "
                       "d'entraînement : les détails fins ne sont pas exploités.")
    if repli:
        a.infos.append("Fève pâle, proche du fond : la segmentation par la couleur a été utilisée.")
    if distance_fond(img) > DISTANCE_FOND_MAX:
        a.alertes.append("Le fond diffère nettement du fond blanc bleuté des photos d'entraînement : "
                         "la prédiction est à interpréter avec prudence.")
    surface = float(masque.mean())
    if surface < SURFACE_MIN:
        a.alertes.append(f"La fève n'occupe que {surface * 100:.0f} % de l'image (40 à 90 % à l'entraînement) : "
                         "recadrez la photo au plus près de la fève.")
    elif surface > SURFACE_MAX:
        a.alertes.append(f"La fève occupe {surface * 100:.0f} % de l'image (40 à 90 % à l'entraînement) : "
                         "elle est peut-être coupée par le cadre.")
    return a


# ---------------------------------------------------------------- visualisation
def agrandir(img: np.ndarray, taille: int = 240) -> np.ndarray:
    return cv2.resize(img, (taille, taille), interpolation=cv2.INTER_NEAREST)


def apercu(img: np.ndarray, taille: int = 240) -> np.ndarray:
    """Aperçu carré de l'image importée : agrandie pixel par pixel si elle est petite, réduite sinon."""
    img = recadrer_carre(img)
    interp = cv2.INTER_NEAREST if img.shape[0] < taille else cv2.INTER_AREA
    return cv2.resize(img, (taille, taille), interpolation=interp)


def apercu_entier(img: np.ndarray, taille: int = 160) -> np.ndarray:
    """Image entière réduite (sans recadrage), sur fond crème, pour voir ce qui a été importé."""
    h, w = img.shape[:2]
    f = taille / max(h, w)
    interp = cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA
    r = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=interp)
    toile = np.full((taille, taille, 3), (247, 241, 234), np.uint8)
    y0, x0 = (taille - r.shape[0]) // 2, (taille - r.shape[1]) // 2
    toile[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return toile


def avec_contour(img: np.ndarray, masque: np.ndarray, taille: int = 240) -> np.ndarray:
    out = agrandir(img, taille).copy()
    m = cv2.resize(masque.astype(np.uint8), (taille, taille), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out


def superposer_carte(img: np.ndarray, carte: np.ndarray, taille: int = 240, alpha: float = 0.45) -> np.ndarray:
    base = cv2.resize(img, (taille, taille), interpolation=cv2.INTER_CUBIC)
    chaleur = cv2.applyColorMap(np.uint8(255 * cv2.resize(carte, (taille, taille))), cv2.COLORMAP_JET)
    chaleur = cv2.cvtColor(chaleur, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * base + alpha * chaleur)


def canaux(img: np.ndarray) -> dict:
    """Les 9 canaux, ramenés en niveaux de gris 0–255 pour l'affichage."""
    out = {}
    for sp in ("RGB", "HSV", "LAB"):
        a = convert(img, sp)
        for c, nom in enumerate(CHANNELS[sp]):
            ch = a[..., c].astype(np.float32)
            if nom == "H":
                ch = ch * (255 / 179)
            out[nom] = np.uint8(np.clip(ch, 0, 255))
    return out


def lab_vers_rgb(L: float, a: float, b: float) -> str:
    px = np.float32([[[L, a, b]]])
    r, g, bl = (np.clip(cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0], 0, 1) * 255).astype(int)
    return f"#{r:02x}{g:02x}{bl:02x}"


# ---------------------------------------------------------------- exemples du jeu de test
def exemples_test() -> pd.DataFrame:
    """Images de l'ensemble de test (jamais vues à l'entraînement), lues directement dans data/feve.zip."""
    if not (SPLIT_CSV.exists() and ZIP_PATH.exists()):
        return pd.DataFrame(columns=["path", "label", "groupe"])
    s = pd.read_csv(SPLIT_CSV)
    return s.loc[s.split == "test", ["path", "label", "groupe"]].reset_index(drop=True)


def lire_exemple(path: str) -> bytes:
    with zipfile.ZipFile(ZIP_PATH) as z:
        return z.read(path.removeprefix("data/"))


# ---------------------------------------------------------------- contrôles qualité (affichage et rapport)
def controles_qualite(a: Analyse, taille: int = 60) -> list[tuple[bool, str, str]]:
    """(conforme, intitulé, détail) pour chaque contrôle ; seuils calibrés sur les images d'entraînement."""
    h, w = a.originale.shape[:2]
    surf = float(a.masque.mean())
    dfond = distance_fond(a.image)
    ratio = max(h, w) / min(h, w)
    ok_fond, ok_surf = dfond <= DISTANCE_FOND_MAX, SURFACE_MIN <= surf <= SURFACE_MAX
    ok_ratio, ok_res = ratio <= RATIO_MAX, min(h, w) <= 4 * taille
    return [
        (ok_fond, "Fond conforme" if ok_fond else "Fond inhabituel",
         "Proche du fond blanc bleuté des photos d'entraînement." if ok_fond
         else "Différent des photos d'entraînement : résultat à interpréter avec prudence."),
        (ok_surf, f"Fève : {surf * 100:.0f} % de l'image",
         "Dans la plage observée à l'entraînement (40 à 90 %)." if ok_surf
         else "Hors de la plage 40 à 90 % : recadrez au plus près de la fève."),
        (ok_ratio, "Cadrage carré" if ok_ratio else "Cadrage rectangulaire",
         f"Image de {w} × {h} px." if ok_ratio else f"Image de {w} × {h} px : seul le carré central est analysé."),
        (ok_res, "Résolution",
         f"Ramenée à {taille} × {taille} px, comme à l'entraînement." if ok_res
         else f"Réduite de {min(h, w)} à {taille} px : les détails fins ne sont pas exploités."),
    ]


def entree_normalisee_affichable(m: Modele, img: np.ndarray) -> np.ndarray:
    """Tenseur réellement donné au réseau (après normalisation ImageNet), ramené à 0–255 pour l'affichage."""
    a = (dl.channels_of(img, m.espaces) - m.stats[0]) / m.stats[1]
    a = a[..., :3]
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return np.uint8(255 * a)
