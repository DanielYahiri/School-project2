"""Partie VIII : identité visuelle et composants HTML de l'application (aucune logique métier ici)."""
from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"

# Palette (validée : contraste, daltonisme) — une teinte par catégorie, toujours accompagnée de son nom
CACAO = "#5A2A10"
CREME = "#F7F1EA"
ENCRE = "#2B1A10"
GRIS = "#7A6A5E"
VERT, AMBRE, ROUGE = "#2F7D4F", "#B26A00", "#B3261E"


def fr(x: float, d: int = 3) -> str:
    """Nombre au format français : 0,952."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 0) -> str:
    """Pourcentage au format français : 95,3 %."""
    return f"{fr(100 * x, d)} %"


@lru_cache(maxsize=8)
def fichier_b64(nom: str) -> str:
    return base64.b64encode((ASSETS / nom).read_bytes()).decode()


def image_b64(img: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


# ---------------------------------------------------------------- feuille de style
def styles():
    html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input {{font-family: 'Inter', system-ui, sans-serif;}}
.stApp [data-testid="stIconMaterial"], .stApp span[translate="no"] {{font-family: 'Material Symbols Rounded' !important;}}
h1, h2, h3, .titre-serif {{font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -.01em;}}
.block-container {{padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1320px;}}
[data-testid="stHeader"] {{background: rgba(255,253,251,.92); backdrop-filter: blur(6px); border-bottom: 1px solid #F1E9E0;}}
[data-testid="stSidebar"] {{background: linear-gradient(180deg, #2B1A10 0%, #4A2614 100%);}}
[data-testid="stSidebar"] * {{color: #F3E9DF;}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{color: #F3E9DF; font-weight: 600;}}
[data-testid="stSidebar"] hr {{border-color: rgba(255,255,255,.15);}}

/* bannière */
.hero {{position: relative; border-radius: 22px; overflow: hidden; margin-bottom: 1.2rem;
  background: linear-gradient(90deg, rgba(30,15,6,.94) 0%, rgba(30,15,6,.80) 42%, rgba(30,15,6,.10) 100%),
              url(data:image/jpeg;base64,{fichier_b64('banniere.jpg')}) center/cover;
  box-shadow: 0 18px 40px -18px rgba(43,26,16,.55);}}
.hero-in {{padding: 1.9rem 2.4rem; max-width: 860px;}}
.hero .sur-titre {{color: #E8B66A; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; font-size: .78rem;}}
.hero h1 {{color: #FFF8F0 !important; font-size: 2.35rem; font-family: 'Fraunces', Georgia, serif !important; line-height: 1.08; margin: .45rem 0 .7rem 0; padding: 0;}}
.hero p {{color: #EADCCD; font-size: 1.04rem; line-height: 1.55; margin: 0;}}
.hero-kpis {{display: flex; gap: .7rem; flex-wrap: wrap; margin-top: 1.2rem;}}
.hero-kpi {{background: rgba(255,248,240,.10); border: 1px solid rgba(255,248,240,.22); backdrop-filter: blur(6px);
  border-radius: 14px; padding: .6rem .95rem; min-width: 108px;}}
.hero-kpi b {{display: block; color: #FFF8F0; font-size: 1.3rem; font-family: 'Fraunces', serif !important;}}
.hero-kpi span {{color: #D9C6B3; font-size: .76rem;}}

/* en-tête compact des pages internes */
.hero-compact .hero-in {{padding: 1.4rem 2.2rem;}}
.hero-compact h1 {{font-size: 1.9rem !important; margin: 0 0 .35rem 0 !important;}}
.hero-compact p {{font-size: .95rem !important;}}
.grille {{display: grid; gap: .8rem;}}
.etape .ico {{font-size: 1.5rem; margin-bottom: .45rem;}}
@media (max-width: 900px) {{ .section {{flex-direction: column; gap: .15rem;}} .grille {{grid-template-columns: 1fr 1fr !important;}} .vide {{grid-template-columns: 1fr;}}
  .vide .photo {{min-height: 180px;}} .resultat {{flex-wrap: wrap;}} .hero-in {{padding: 1.3rem 1.2rem;}} }}
@media (max-width: 560px) {{ .grille {{grid-template-columns: 1fr !important;}} }}

/* navigation latérale */
[data-testid="stSidebar"] .stButton > button {{justify-content: flex-start; border: none; background: transparent;
  padding: .55rem .8rem; border-radius: 10px; font-weight: 500; width: 100%;}}
[data-testid="stSidebar"] .stButton > button:hover {{background: rgba(255,255,255,.08);}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {{background: rgba(232,182,106,.18); color: #FFE7C2;
  font-weight: 700; box-shadow: inset 3px 0 0 #E8B66A;}}
[data-testid="stSidebar"] .stButton {{margin-bottom: -.55rem;}}
[data-testid="stSidebar"] .stButton > button > div {{width: 100%; justify-content: flex-start;}}
[data-testid="stSidebar"] .stButton > button p {{text-align: left;}}

/* onglets façon « segmented control » */
.stTabs [role="tablist"] {{gap: .35rem; background: {CREME}; padding: .35rem; border-radius: 14px; border: 1px solid #EADFD3;
  width: fit-content; max-width: 100%; box-shadow: none;}}
.stTabs [data-testid="stTab"] {{border-radius: 10px; padding: .55rem 1.05rem; border: none;}}
.stTabs [data-testid="stTab"] p {{font-weight: 600; color: {GRIS}; font-size: .93rem;}}
.stTabs [data-testid="stTab"][data-selected="true"] {{background: white; box-shadow: 0 2px 8px rgba(43,26,16,.12);}}
.stTabs [data-testid="stTab"][data-selected="true"] p {{color: {CACAO};}}
.stTabs .react-aria-SelectionIndicator {{display: none;}}
.stTabs [role="tabpanel"] {{padding-top: 1.2rem;}}

/* cartes */
.carte {{background: white; border: 1px solid #EEE4D9; border-radius: 18px; padding: 1.2rem 1.35rem;
  box-shadow: 0 6px 18px -12px rgba(43,26,16,.25); margin-bottom: 1rem;}}
.carte h4 {{margin: 0 0 .7rem 0; font-size: 1rem; color: {ENCRE}; font-family: 'Inter', sans-serif !important; font-weight: 700;}}
.sous {{color: {GRIS}; font-size: .86rem; line-height: 1.45;}}
.section {{display: flex; align-items: baseline; gap: .7rem; margin: 1.6rem 0 .8rem 0;}}
.section .t {{font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.4rem; color: {ENCRE};}}
.section .s {{color: {GRIS}; font-size: .88rem;}}

/* résultat */
.resultat {{border-radius: 20px; padding: 1.4rem 1.5rem; color: white; display: flex; gap: 1.3rem; align-items: center;
  box-shadow: 0 16px 32px -18px rgba(43,26,16,.6); margin-bottom: .9rem;}}
.resultat .etiquette {{opacity: .85; font-size: .8rem; letter-spacing: .1em; text-transform: uppercase; font-weight: 600;}}
.resultat .classe {{white-space: nowrap; font-family: 'Fraunces', serif !important; font-size: 2.1rem; font-weight: 700; line-height: 1.1; margin: .2rem 0 .35rem 0;}}
.resultat .desc {{opacity: .92; font-size: .9rem;}}
.pilule {{display: inline-flex; align-items: center; gap: .35rem; padding: .25rem .7rem; border-radius: 999px;
  font-size: .78rem; font-weight: 700; margin-top: .65rem;}}
.pilule.ok {{background: #E3F3E8; color: {VERT};}}
.pilule.attention {{background: #FFF1DA; color: {AMBRE};}}
.pilule.erreur {{background: #FDE7E5; color: {ROUGE};}}
/* bloc probabilités dans la carte résultat */
.probas-carte {{flex: 1; background: rgba(255,255,255,.96); border-radius: 14px; padding: .9rem 1.1rem; color: {ENCRE}; min-width: 250px;}}
.probas-carte .etiquette {{color: {GRIS}; opacity: 1;}}
.probas-carte .proba {{margin-bottom: .7rem;}}
.pilule.neutre {{background: rgba(255,255,255,.18); color: white; border: 1px solid rgba(255,255,255,.35);}}

/* barres de probabilité */
.proba {{margin: .2rem 0 .95rem 0;}}
.proba .ligne {{display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: .3rem; color: {ENCRE};}}
.proba .piste {{height: 12px; background: #F1E9E0; border-radius: 999px; overflow: hidden;}}
.proba .barre {{height: 100%; border-radius: 999px;}}
.point {{display: inline-block; width: .7rem; height: .7rem; border-radius: 3px; margin-right: .45rem; vertical-align: -1px;}}

/* contrôles qualité */
.controle {{display: flex; gap: .7rem; align-items: flex-start; padding: .55rem 0; border-bottom: 1px dashed #EEE4D9;}}
.controle:last-child {{border-bottom: none;}}
.controle .ic {{width: 1.5rem; height: 1.5rem; border-radius: 50%; display: grid; place-items: center; font-size: .8rem;
  font-weight: 800; flex-shrink: 0;}}
.controle .ic.ok {{background: #E3F3E8; color: {VERT};}}
.controle .ic.attention {{background: #FFF1DA; color: {AMBRE};}}
.controle b {{font-size: .9rem; color: {ENCRE};}}
.controle div.sous {{font-size: .8rem;}}

/* figures */
.figure img {{width: 100%; border-radius: 14px; image-rendering: pixelated; display: block;}}
.figure .leg {{font-size: .8rem; color: {GRIS}; margin-top: .45rem; line-height: 1.4;}}
.figure .leg b {{color: {ENCRE};}}

/* indicateurs */
.kpi {{background: white; border: 1px solid #EEE4D9; border-radius: 16px; padding: 1rem 1.1rem; height: 100%;
  box-shadow: 0 6px 18px -14px rgba(43,26,16,.3);}}
.kpi .v {{font-family: 'Fraunces', serif; font-size: 1.9rem; font-weight: 700; color: {CACAO}; line-height: 1.1;}}
.kpi .l {{font-size: .82rem; font-weight: 600; color: {ENCRE}; margin-top: .2rem;}}
.kpi .d {{font-size: .74rem; color: {GRIS}; margin-top: .15rem;}}

/* tableau des métriques par classe */
table.metriques {{width: 100%; border-collapse: collapse; font-size: .9rem; border: none !important;}}
table.metriques td, table.metriques th, table.metriques tr {{border-left: none !important; border-right: none !important; border-top: none !important;}}
table.metriques th {{text-align: left; color: {GRIS}; font-weight: 600; font-size: .78rem; text-transform: uppercase;
  letter-spacing: .05em; padding: .4rem .3rem; border-bottom: 1px solid #EEE4D9;}}
table.metriques td:first-child {{white-space: nowrap;}}
table.metriques td {{padding: .65rem .3rem; border-bottom: 1px solid #F4EDE5; color: {ENCRE};}}
.mini {{display: flex; align-items: center; gap: .5rem;}}
.mini .piste {{flex: 1; height: 7px; background: #F1E9E0; border-radius: 999px; overflow: hidden; min-width: 28px;}}
.mini .barre {{height: 100%; background: {CACAO}; border-radius: 999px;}}

/* étapes de la méthode */
.etapes {{display: grid; grid-template-columns: repeat(5, 1fr); gap: .8rem;}}
.etape {{background: white; border: 1px solid #EEE4D9; border-radius: 16px; padding: 1rem; position: relative;}}
.etape .n {{width: 1.8rem; height: 1.8rem; border-radius: 50%; background: {CACAO}; color: white; display: grid;
  place-items: center; font-weight: 700; font-size: .85rem; margin-bottom: .6rem;}}
.etape b {{display: block; color: {ENCRE}; margin-bottom: .3rem;}}
@media (max-width: 900px) {{ .etapes {{grid-template-columns: 1fr 1fr;}} .hero h1 {{font-size: 2rem;}} }}

/* rangées qui défilent horizontalement */
.defil {{display: flex; gap: 1rem; overflow-x: auto; scroll-snap-type: x mandatory; padding: .2rem .1rem 1rem .1rem;
  -webkit-overflow-scrolling: touch; scrollbar-width: thin; scrollbar-color: #D9C7B5 transparent;}}
.defil .case {{scroll-snap-align: start; background: white; border: 1px solid #EEE4D9; border-radius: 16px; padding: .7rem;}}
.defil::-webkit-scrollbar {{height: 8px;}}
.defil::-webkit-scrollbar-thumb {{background: #D9C7B5; border-radius: 99px;}}
.defil-aide {{display: none; font-size: .78rem; color: {GRIS}; text-align: right; margin-top: -.4rem;}}
@media (max-width: 900px) {{ .defil-aide {{display: block;}} }}

/* bulles d'aide des graphiques : jamais au-dessus du menu, et masquées sur écran tactile (elles y restaient affichées) */
#vg-tooltip-element {{z-index: 50 !important;}}
@media (hover: none) {{ #vg-tooltip-element {{display: none !important;}} }}

/* noms de fichiers longs : retour à la ligne au lieu de déborder */
.nomfichier {{overflow-wrap: anywhere; word-break: break-word; min-width: 0;}}

/* bouton d'ouverture du menu latéral : trois barres + « Menu » */
[data-testid="stExpandSidebarButton"] {{background: {CACAO} !important; border-radius: 10px !important; padding: .3rem .75rem !important;
  height: auto !important; width: auto !important;}}
[data-testid="stExpandSidebarButton"] span {{display: none !important;}}
[data-testid="stExpandSidebarButton"]::before {{content: "☰  Menu"; color: white; font-weight: 600; font-size: .88rem; white-space: pre;
  font-family: Inter, sans-serif;}}


/* onglets internes : défilement horizontal sur petit écran au lieu de passer à la ligne */
.stTabs [role="tablist"] {{overflow-x: auto; flex-wrap: nowrap; scrollbar-width: none;}}
.stTabs [role="tablist"]::-webkit-scrollbar {{display: none;}}
.stTabs [data-testid="stTab"] {{flex-shrink: 0; white-space: nowrap;}}
@media (max-width: 640px) {{
  .stTabs [role="tablist"] {{width: 100%;}}
  .stTabs [data-testid="stTab"] {{padding: .5rem .75rem;}}
  .block-container {{padding-left: .9rem; padding-right: .9rem;}}
  .hero h1 {{font-size: 1.7rem !important;}} .hero-compact h1 {{font-size: 1.45rem !important;}}
  .hero-kpi {{min-width: 0; flex: 1 1 40%;}}
  .resultat {{padding: 1.1rem; flex-wrap: wrap;}} .resultat .classe {{font-size: 1.7rem; white-space: normal;}}
  .resultat > div {{flex: 1 1 55% !important; min-width: 0;}}
  .resultat > .probas-carte {{flex: 1 1 100% !important; min-width: 0;}}
  .kpi {{padding: .7rem .9rem;}} .kpi .v {{font-size: 1.5rem;}}
}}

/* galerie de choix : grille fixe de 3 colonnes, sélection encadrée */
.galerie {{display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; margin: .2rem 0 .6rem 0;}}
.galerie .g {{position: relative; border-radius: 12px; overflow: hidden; border: 2px solid #EEE4D9; background: white;}}
.galerie .g img {{width: 100%; height: auto; max-width: none; aspect-ratio: 1; display: block; image-rendering: pixelated;}}
.galerie .g .num {{position: absolute; top: .3rem; left: .3rem; min-width: 1.4rem; height: 1.4rem; border-radius: 99px;
  background: rgba(255,255,255,.92); color: {ENCRE}; font-size: .75rem; font-weight: 700; display: grid; place-items: center;
  padding: 0 .3rem;}}
.galerie .g.sel {{border: 3px solid {CACAO}; box-shadow: 0 6px 16px -8px rgba(90,42,16,.6);}}
.galerie .g.sel .num {{background: {CACAO}; color: white;}}

/* aperçu d'un lot */
.lot {{display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: .6rem;}}
.lot .t {{background: white; border-radius: 12px; padding: .35rem; border: 1px solid #EEE4D9; position: relative;}}
.lot img {{width: 100%; aspect-ratio: 1; border-radius: 8px; image-rendering: pixelated; display: block; border-bottom: 4px solid;}}
.lot .c {{font-size: .72rem; color: {ENCRE}; margin-top: .3rem; text-align: center; white-space: nowrap;}}
.lot .x {{position: absolute; top: .2rem; right: .2rem; background: {ROUGE}; color: white; border-radius: 99px; font-size: .65rem;
  font-weight: 700; padding: .05rem .4rem;}}

/* auteurs */
.auteurs {{display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem;}}
.auteur {{background: white; border: 1px solid #EEE4D9; border-radius: 20px; padding: 1.4rem; text-align: center;
  box-shadow: 0 8px 22px -16px rgba(43,26,16,.35);}}
.auteur img, .auteur .ini {{width: 120px; height: 120px; border-radius: 50%; object-fit: cover; border: 4px solid {CREME};
  box-shadow: 0 0 0 2px #E8B66A; margin-bottom: .8rem;}}
.auteur .ini {{display: inline-grid; place-items: center; background: {CACAO}; color: #FFE7C2; font-family: 'Fraunces', serif;
  font-size: 2.2rem; font-weight: 700;}}
.auteur b {{display: block; color: {ENCRE}; font-size: 1.02rem;}}
.auteur .r {{color: {GRIS}; font-size: .85rem; margin-top: .25rem; line-height: 1.5;}}
.mini-auteur {{display: flex; align-items: center; gap: .55rem; margin: .35rem 0;}}
.mini-auteur img {{width: 30px; height: 30px; border-radius: 50%; object-fit: cover; border: 1.5px solid #E8B66A;}}

/* indicateur de chargement centré : visible dès que l'application calcule ou se reconnecte */
@keyframes cs-tourne {{to {{transform: translate(-50%, -50%) rotate(360deg);}}}}
@keyframes cs-apparait {{from {{opacity: 0;}} to {{opacity: 1;}}}}
body:has([data-testid="stStatusWidget"]) .stApp::before {{content: ""; position: fixed; inset: 0; z-index: 999998;
  background: rgba(255,253,251,.35); pointer-events: none; opacity: 0; animation: cs-apparait .2s .35s forwards;}}
body:has([data-testid="stStatusWidget"]) .stApp::after {{content: ""; position: fixed; top: 50%; left: 50%; z-index: 999999;
  width: 58px; height: 58px; border-radius: 50%; pointer-events: none; border: 5px solid #EADFD3; border-top-color: {CACAO};
  border-right-color: #C98A12; transform: translate(-50%, -50%); opacity: 0;
  animation: cs-tourne .9s linear infinite, cs-apparait .2s .35s forwards;}}

/* état vide */
.vide {{display: grid; grid-template-columns: 1fr 1.25fr; gap: 0; border-radius: 20px; overflow: hidden;
  border: 1px solid #EEE4D9; background: white; min-height: 420px;}}
.vide .photo {{background: url(data:image/jpeg;base64,{fichier_b64('cabosse.jpg')}) center/cover;}}
.vide .txt {{padding: 2rem 2rem;}}
.vide ol {{padding-left: 1.1rem; color: {ENCRE}; line-height: 1.7; font-size: .93rem;}}
.astuce {{background: {CREME}; border-radius: 12px; padding: .8rem 1rem; font-size: .84rem; color: {ENCRE}; margin-top: 1rem;}}

.stButton > button, .stDownloadButton > button {{border-radius: 10px; font-weight: 600;}}
[data-testid="stFileUploaderDropzone"] {{border-radius: 14px; border: 1.5px dashed #D9C7B5; background: {CREME};}}
.pied {{text-align: center; color: {GRIS}; font-size: .8rem; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #EEE4D9;}}
</style>
""")


# ---------------------------------------------------------------- composants
def hero(titre: str, texte: str, kpis: list[tuple[str, str]], sur_titre: str = ""):
    chips = "".join(f'<div class="hero-kpi"><b>{v}</b><span>{l}</span></div>' for v, l in kpis)
    st_ = f'<div class="sur-titre">{sur_titre}</div>' if sur_titre else ""
    html(f"""<div class="hero"><div class="hero-in">{st_}<h1>{titre}</h1><p>{texte}</p>
      <div class="hero-kpis">{chips}</div></div></div>""")


def entete(titre: str, texte: str, icone: str = ""):
    """En-tête des pages internes : bandeau compact, même photo que l'accueil."""
    html(f"""<div class="hero hero-compact"><div class="hero-in"><h1>{icone} {titre}</h1><p>{texte}</p></div></div>""")


def grille(cartes: list[tuple[str, str, str]], colonnes: int = 4):
    """Grille de cartes (icône, titre, texte)."""
    html(f'<div class="grille" style="grid-template-columns:repeat({colonnes},1fr)">' + "".join(
        f'<div class="etape"><div class="ico">{i}</div><b>{t}</b><div class="sous">{d}</div></div>'
        for i, t, d in cartes) + "</div>")


def vide(titre: str, texte: str):
    html(f"""<div class="vide"><div class="photo"></div><div class="txt">
      <div class="titre-serif" style="font-size:1.6rem;font-weight:700;color:{ENCRE};line-height:1.15">{titre}</div>
      <div class="sous" style="margin-top:.7rem;font-size:.95rem;line-height:1.65">{texte}</div></div></div>""")


def section(titre: str, sous_titre: str = ""):
    html(f'<div class="section"><div class="t">{titre}</div><div class="s">{sous_titre}</div></div>')


def kpi(valeur: str, libelle: str, detail: str = ""):
    html(f'<div class="kpi"><div class="v">{valeur}</div><div class="l">{libelle}</div><div class="d">{detail}</div></div>')


def anneau(p: float, couleur: str = "white", taille: int = 118) -> str:
    """Jauge circulaire SVG de la confiance."""
    r = 46
    c = 2 * np.pi * r
    return f"""<svg width="{taille}" height="{taille}" viewBox="0 0 110 110" style="flex-shrink:0">
      <circle cx="55" cy="55" r="{r}" fill="none" stroke="rgba(255,255,255,.22)" stroke-width="9"/>
      <circle cx="55" cy="55" r="{r}" fill="none" stroke="{couleur}" stroke-width="9" stroke-linecap="round"
        stroke-dasharray="{c * p:.1f} {c:.1f}" transform="rotate(-90 55 55)"/>
      <text x="55" y="55" text-anchor="middle" fill="white" font-family="Fraunces, serif" font-size="23"
        font-weight="700">{fr(100 * p, 0)}<tspan font-size="13"> %</tspan></text>
      <text x="55" y="73" text-anchor="middle" fill="rgba(255,255,255,.8)" font-size="9.5" font-family="Inter">confiance</text>
    </svg>"""


def assombrir(hexa: str, f: float = 0.72) -> str:
    r, g, b = (int(hexa[i:i + 2], 16) for i in (1, 3, 5))
    return f"#{int(r * f):02x}{int(g * f):02x}{int(b * f):02x}"


def carte_resultat(nom: str, couleur: str, description: str, p: float, pilules: list[tuple[str, str]], probas_html: str):
    pl = " ".join(f'<span class="pilule {c}">{t}</span>' for t, c in pilules)
    html(f"""<div class="resultat" style="background: linear-gradient(135deg, {couleur} 0%, {assombrir(couleur, .55)} 100%);">
      {anneau(p)}
      <div style="flex:1.1"><div class="etiquette">Catégorie prédite</div><div class="classe">{nom}</div>
      <div class="desc">{description}</div><div style="display:flex;gap:.4rem;flex-wrap:wrap">{pl}</div></div>
      <div class="probas-carte"><div class="etiquette" style="margin-bottom:.7rem">Probabilités</div>{probas_html}</div></div>""")


def barres_probas(noms, probas, couleurs) -> str:
    out = ""
    for n, p, c in zip(noms, probas, couleurs):
        out += (f'<div class="proba"><div class="ligne"><span><span class="point" style="background:{c}"></span>{n}</span>'
                f'<b>{pct(p, 1)}</b></div><div class="piste"><div class="barre" style="width:{100 * p:.1f}%;'
                f'background:{c}"></div></div></div>')
    return out


def controles(items: list[tuple[bool, str, str]]) -> str:
    out = ""
    for ok, titre, detail in items:
        cl, sym = ("ok", "✓") if ok else ("attention", "!")
        out += f'<div class="controle"><div class="ic {cl}">{sym}</div><div><b>{titre}</b><div class="sous">{detail}</div></div></div>'
    return out


def figure(img: np.ndarray, legende: str) -> str:
    if img.shape[0] < 400:  # image source assez grande pour remplir la colonne sans être réduite par le navigateur
        import cv2
        img = cv2.resize(img, (400, 400), interpolation=cv2.INTER_NEAREST)
    return f'<div class="figure"><img src="{image_b64(img)}" style="width:100%;height:auto;max-height:none;max-width:100%"/><div class="leg">{legende}</div></div>'


def defilement(cases: list[tuple[np.ndarray, str, str]], largeur: int = 220) -> str:
    """Rangée de cartes qui défile horizontalement (au doigt sur mobile, à la molette ou à la barre sur ordinateur).

    cases : (image, légende, texte facultatif)."""
    html_cases = "".join(
        f'<div class="case" style="flex:1 0 min({largeur}px, 64vw);max-width:380px">{figure(img, leg)}'
        f'{f"<div class=sous style=margin-top:.35rem;font-size:.84rem>{txt}</div>" if txt else ""}</div>'
        for img, leg, txt in cases)
    return f'<div class="defil">{html_cases}</div><div class="defil-aide">Faites défiler horizontalement →</div>'


AUTEURS = [("auteur_armida.jpg", "ASSAMOI Amoin Armida Yassine", "Étudiante en Master 2 Data Science et IA"),
           ("auteur_daniel.jpg", "YAHIRI Boh Daniel", "Étudiant en Master 2 Data Science et IA")]


def photo(nom: str) -> str:
    return f"data:image/jpeg;base64,{fichier_b64(nom)}"


def cartes_auteurs():
    cartes = "".join(f'<div class="auteur"><img src="{photo(f)}"/><b>{n}</b><div class="r">{r}<br>UFR Mathématiques et '
                     f'Informatique, UFHB</div></div>' for f, n, r in AUTEURS)
    cartes += ('<div class="auteur"><div class="ini">KA</div><b>Dr AYIKPA Kacoutchy Jean</b>'
               '<div class="r">Encadrant du projet<br>Cours de Deep Learning, Master 2 DSIA</div></div>')
    html(f'<div class="auteurs">{cartes}</div>')


def apercu_lot(tuiles: list[tuple[str, str, str, bool | None]]):
    """tuiles : (image en data URI, légende, couleur de la catégorie prédite, correct ou None si inconnu)."""
    html('<div class="lot">' + "".join(
        f'<div class="t"><img src="{img}" style="border-color:{c};width:100%;height:auto;max-width:none"/>{"<span class=x>✗</span>" if ok is False else ""}'
        f'<div class="c">{leg}</div></div>' for img, leg, c, ok in tuiles) + "</div>")


def pied():
    html('<div class="pied">Projet 2 · Deep Learning · Master 2 Data Science et Intelligence Artificielle · '
         'Université Félix Houphouët-Boigny<br>ASSAMOI Amoin Armida Yassine · YAHIRI Boh Daniel · '
         'sous la direction du Dr Ayikpa</div>')
