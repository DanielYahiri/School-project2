"""CacaoScan : application de démonstration du modèle final (Partie VIII).

Lancement, depuis la racine du dépôt :  streamlit run app/app.py

Organisation :
    app.py            point d'entrée : configuration, menu latéral, routage
    vues/             une page par rubrique (accueil, classification, analyse des images, historique, à propos)
    inference.py      chargement du modèle, prétraitement, prédiction, Grad-CAM (aucune dépendance à Streamlit)
    rapport.py        fiche de classification PDF
    etat.py           cache des ressources, historique et état partagé entre les pages
    ui.py             identité visuelle et composants HTML
    precalcul.py      performances sur l'ensemble de test (assets/performances.json)
"""
import streamlit as st

import etat
import inference as inf
import ui
from ui import fr, html
from vues import accueil, analyse_images, apropos, classification, historique

st.set_page_config(page_title="CacaoScan · classification des fèves de cacao", page_icon="🫘", layout="wide",
                   initial_sidebar_state="auto")
ui.styles()

if not inf.MODEL_PATH.exists():
    ui.entete("Modèle introuvable", "Le fichier du modèle final est absent.", "⚠️")
    st.error(f"Placez **`modele_final.pt`** (produit par le notebook 07) dans "
             f"`{inf.MODEL_PATH.relative_to(inf.ROOT)}`, puis rechargez la page.")
    st.stop()

try:
    m = etat.modele()
except Exception as e:  # fichier corrompu ou incompatible
    st.error(f"Le modèle n'a pas pu être chargé : {e}")
    st.stop()

st.session_state.setdefault("page", "Accueil")

# ---------------------------------------------------------------- panneau latéral
with st.sidebar:
    html('<div style="font-family:Fraunces,serif;font-size:1.6rem;font-weight:700;margin:.2rem 0 0 0">🫘 CacaoScan</div>'
         '<div style="opacity:.75;font-size:.85rem;margin-bottom:1.1rem">Classification des fèves de cacao</div>')
    for p in etat.PAGES:
        st.button(p, key=f"nav_{p}", icon=etat.ICONES[p], width="stretch",
                  type="primary" if st.session_state.page == p else "secondary", on_click=etat.aller, args=(p,))
    n = len(etat.historique())
    if n:
        html(f'<div style="font-size:.75rem;opacity:.65;margin:.9rem 0 0 .8rem">{n} analyse{"s" if n > 1 else ""} '
             "dans l'historique</div>")
    st.divider()
    st.markdown("**Réglages d'affichage**")
    st.slider("Repère de confiance élevée", 0.50, 0.95, 0.70, 0.05, key="seuil",
              help="Au-dessus de ce score, le résultat est affiché « confiance élevée ». C'est une convention de lecture, "
                   "pas une validation scientifique.")
    st.toggle("Explication Grad-CAM", value=True, key="avec_carte",
              help="Carte des régions de l'image qui contribuent le plus à la prédiction.")
    st.slider("Opacité de la carte", 0.2, 0.8, 0.45, 0.05, key="opacite")
    st.divider()
    avatars = "".join(f'<div class="mini-auteur"><img src="{ui.photo(f)}"/><span>{n}</span></div>' for f, n, _ in ui.AUTEURS)
    html(f"""<div style="background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);border-radius:14px;
      padding:.8rem .95rem;font-size:.8rem;line-height:1.7">
      <div style="font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;opacity:.7">Modèle en service</div>
      <b style="font-size:.95rem">EfficientNet-B0 · M3</b><br>
      {fr(m.meta['parametres'] / 1e6, 1)} M de paramètres · {m.taille} × {m.taille} px<br>
      macro-F1 test <b>{fr(m.meta.get('macro_f1_test', float('nan')))}</b> · graine {m.meta.get('graine', '—')}</div>
      <div style="font-size:.78rem;opacity:.85;line-height:1.5;margin-top:1rem">{avatars}
      <div style="margin-top:.5rem;opacity:.85">Encadrant : Dr Ayikpa<br>Master 2 DSIA · UFHB</div></div>""")

# ---------------------------------------------------------------- navigation en haut de page (visible sur tous les écrans)
COURTS = {"Accueil": "Accueil", "Classification": "Classifier", "Analyse des images": "Analyser",
          "Historique": "Historique", "À propos": "À propos"}
page = st.session_state.page
with st.container(key="navbar"):
    choix = st.segmented_control("Navigation", etat.PAGES, default=page, key=f"navh_{page}",
                                 format_func=lambda p: f"{etat.ICONES[p]} {COURTS[p]}", label_visibility="collapsed")
if choix and choix != page:
    st.session_state.page = choix
    st.rerun()

# ---------------------------------------------------------------- routage
{"Accueil": accueil, "Classification": classification, "Analyse des images": analyse_images,
 "Historique": historique, "À propos": apropos}[st.session_state.page].afficher()
ui.pied()
