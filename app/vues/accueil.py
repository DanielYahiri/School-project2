"""Page d'accueil : présentation du système et accès direct à l'analyse."""
import streamlit as st

import etat
import ui
from ui import fr, html, pct


def afficher():
    m, perf = etat.modele(), etat.performances()
    g = perf["global"] if perf else {"macro_f1": m.meta.get("macro_f1_test", float("nan")), "accuracy": float("nan")}
    ui.hero(
        "Classer une fève de cacao en un coup d'œil",
        "CacaoScan reconnaît automatiquement la catégorie d'une fève à partir de sa photo, indique la confiance du "
        "modèle et montre les régions de l'image qui contribuent à sa décision.",
        [(fr(g["macro_f1"]), "macro-F1 sur le test"), (pct(g["accuracy"], 1), "images bien classées"),
         (str(perf["n_images"]) if perf else "880", "images de test jamais vues"), ("3", "catégories de fèves")])

    c1, c2, _ = st.columns([1.1, 1.4, 2.6])
    c1.button("Commencer l'analyse", type="primary", icon=":material/arrow_forward:", width="stretch",
              on_click=etat.aller, args=("Classification",))
    c2.button("Le projet et ses résultats", icon=":material/insights:", width="stretch",
              on_click=etat.aller, args=("À propos",))

    ui.section("Ce que fait CacaoScan", "une chaîne complète, de la photo à la fiche de résultat")
    ui.grille([
        ("🔬", "Classification", "Catégorie prédite et score de confiance de chacune des trois catégories, en une fraction de seconde."),
        ("🔥", "Explication Grad-CAM", "Carte des régions de l'image qui contribuent le plus à la prédiction du réseau."),
        ("🎨", "Analyse colorimétrique", "L'image dans les espaces RGB, HSV et LAB, et la couleur de la fève comparée aux catégories."),
        ("🗂️", "Historique et rapports", "Suivi des analyses de la session, comparaison, export CSV et fiche PDF."),
    ])

    ui.section("Fiche technique", "le modèle validé dans le mémoire, sans modification")
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        lignes = [("Architecture", "EfficientNet-B0 (M3), pré-entraîné sur ImageNet, tête linéaire à 3 sorties"),
                  ("Paramètres", f"{fr(m.meta['parametres'] / 1e6, 1)} millions"),
                  ("Entrée", f"image RGB de {m.taille} × {m.taille} px, normalisation ImageNet"),
                  ("Données", "4 399 photos de 1 540 fèves ; test : 880 images de 308 fèves, séparées par fève"),
                  ("Performance", f"macro-F1 {fr(g['macro_f1'])} sur le test (graine {m.meta.get('graine', '—')})"),
                  ("Catégories", ", ".join(m.meta.get("classes", ["category 1", "category 2", "category 3"])))]
        html('<div class="carte"><table class="metriques">' + "".join(
            f'<tr><td style="width:32%;color:{ui.GRIS}">{k}</td><td><b>{v}</b></td></tr>' for k, v in lignes) + "</table></div>")
    with b:
        html("""<div class="carte"><h4>En trois étapes</h4><div class="sous" style="font-size:.92rem;line-height:1.9">
          <b>1.</b> Importez la photo d'une fève, ou choisissez-en une dans la galerie de test.<br>
          <b>2.</b> Lancez la classification et lisez le résultat, les scores et les contrôles qualité.<br>
          <b>3.</b> Explorez l'analyse visuelle, puis téléchargez la fiche PDF.</div>
          <div class="astuce">ℹ️ Outil expérimental, limité aux trois catégories du jeu de données : il ne remplace ni
          une expertise professionnelle de la qualité du cacao, ni l'épreuve officielle à la coupe.</div></div>""")
