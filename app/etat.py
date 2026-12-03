"""Ressources partagées entre les pages : modèle, données, cache des analyses, historique de session.

Rien n'est écrit sur le disque : l'historique vit dans la session du navigateur et disparaît à sa fermeture.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

import inference as inf
import ui

PAGES = ["Accueil", "Classification", "Analyse des images", "Historique", "À propos"]
ICONES = {"Accueil": ":material/home:", "Classification": ":material/biotech:",
          "Analyse des images": ":material/palette:", "Historique": ":material/history:",
          "À propos": ":material/info:"}


# ---------------------------------------------------------------- ressources (chargées une seule fois)
@st.cache_resource(show_spinner="Chargement du modèle…")
def modele() -> inf.Modele:
    return inf.charger_modele()


@st.cache_data(show_spinner=False)
def performances() -> dict | None:
    f = ui.ASSETS / "performances.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@st.cache_data(show_spinner=False)
def exemples() -> pd.DataFrame:
    return inf.exemples_test()


@st.cache_data(show_spinner=False, max_entries=500)
def octets_exemple(path: str) -> bytes:
    return inf.lire_exemple(path)


@st.cache_data(show_spinner=False, max_entries=500)
def vignette(path: str, taille: int = 120) -> np.ndarray:
    return inf.apercu(inf.lire_image(octets_exemple(path)), taille)


@st.cache_data(show_spinner=False, max_entries=128)
def analyser(data: bytes, avec_carte: bool) -> inf.Analyse:
    """Analyse mise en cache par contenu : la même image n'est jamais recalculée."""
    return inf.analyser(modele(), data, avec_carte)


@st.cache_resource(show_spinner=False)
def detecteur():
    import garde_fous as gf
    return gf.DetecteurHorsDomaine(modele()) if gf.STATS_OOD.exists() else None


@st.cache_data(show_spinner=False, max_entries=256)
def verifier(data: bytes) -> dict:
    """Garde-fous avant la prédiction : nombre de fèves (fond clair et uni) et distance au domaine d'entraînement."""
    import garde_fous as gf
    img = inf.lire_image(data)
    d = gf.detecter_feves(img)
    if gf.image_uniforme(img) or (d.fond_uni and d.n == 0):
        return {"n": 0, "boites": [], "ood": {"vide": True, "rapport": float("inf")}}
    det = detecteur()
    ood = det.evaluer(inf.au_format_modele(img, modele().taille)) if det else None
    return {"n": d.n, "boites": d.boites, "ood": ood, "objet": gf.objet_principal(img)}


@st.cache_data(show_spinner=False, max_entries=64)
def decoupes(data: bytes) -> list[bytes]:
    """Une image PNG par fève détectée (photo à plusieurs fèves)."""
    import garde_fous as gf
    img = inf.lire_image(data)
    return [gf.en_png(gf.decouper(img, b)) for b in verifier(data)["boites"]]


@st.cache_data(show_spinner=False, max_entries=64)
def decomposition(data: bytes) -> list:
    import descripteurs as de
    return de.decomposition(analyser(data, False).image)


@st.cache_data(show_spinner=False, max_entries=64)
def texture(data: bytes) -> dict:
    import descripteurs as de
    a = analyser(data, False)
    return de.texture(a.image, a.masque)


def cle(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


# ---------------------------------------------------------------- navigation et réglages
def aller(page: str):
    """Rappel de bouton : la page est changée par app.py au tour suivant (st.switch_page ne peut pas être appelé ici)."""
    st.session_state.aller_vers = page


def reglages() -> tuple[float, bool, float]:
    s = st.session_state
    return s.get("seuil", 0.70), s.get("avec_carte", True), s.get("opacite", 0.45)


def niveau_confiance(p: float, seuil: float) -> tuple[str, str]:
    """Libellé d'affichage : un repère de lecture, pas une validation scientifique."""
    return ("Confiance élevée", "ok") if p >= seuil else ("Confiance modérée · à vérifier", "attention")


# ---------------------------------------------------------------- image en cours (partagée entre pages)
def definir_courant(data: bytes, nom: str, vraie: int | None, source: str):
    st.session_state.courant = {"data": data, "nom": nom, "vraie": vraie, "source": source, "cle": cle(data)}


def courant() -> dict | None:
    return st.session_state.get("courant")


# ---------------------------------------------------------------- historique de session
def historique() -> list[dict]:
    return st.session_state.setdefault("historique", [])


def ajouter_historique(a: inf.Analyse, c: dict, garder_miniature: bool, domaine: str = ""):
    """Une ligne par classification lancée ; l'identifiant lie la ligne à son image (pas de mélange)."""
    h = historique()
    h.append({
        "n": len(h) + 1, "id": c["cle"], "date": dt.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "fichier": c["nom"], "source": c["source"], "categorie": inf.NOMS[a.classe], "confiance": a.confiance,
        **{f"p{k + 1}": float(p) for k, p in enumerate(a.probas)},
        "duree_ms": a.duree_ms, "vraie": inf.NOMS[c["vraie"]] if c["vraie"] is not None else "", "domaine": domaine,
        "miniature": ui.image_b64(inf.agrandir(a.image, 64)) if garder_miniature else None,
    })
