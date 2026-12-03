"""Analyse visuelle de l'image classée : prétraitement réel, espaces de couleur, Grad-CAM, couleur de la fève.

Ces visualisations sont calculées à part : elles ne modifient jamais l'entrée du modèle.
"""
import altair as alt
import pandas as pd
import streamlit as st

import etat
import inference as inf
import ui
from ui import fr, html

ESPACES = [
    ("RGB", "Rouge, vert, bleu", "La couleur telle que l'appareil l'a captée : chaque pixel mélange trois intensités. "
     "C'est l'espace d'entrée du modèle."),
    ("HSV", "Teinte, saturation, valeur", "Sépare la nature de la couleur (teinte, en degrés) de sa pureté et de sa "
     "luminosité : utile pour comparer des teintes sous des éclairages différents."),
    ("LAB", "Clarté L*, axes a* et b*", "Espace perceptuel : L* mesure la clarté, a* va du vert au rouge, b* du bleu au "
     "jaune. Une même distance y correspond à peu près au même écart perçu par l'œil."),
]


def afficher():
    ui.entete("Analyse des images", "Ce que le modèle reçoit réellement, et l'image vue à travers trois espaces de couleur.", "🎨")
    c = etat.courant()
    if c is None:
        ui.vide("Aucune image analysée",
                "Classez d'abord une fève dans la page <b>Classification</b> : son analyse visuelle détaillée "
                "s'affichera ici.")
        st.button("Aller à la classification", type="primary", icon=":material/arrow_forward:",
                  on_click=etat.aller, args=("Classification",))
        return

    m = etat.modele()
    _, _, opacite = etat.reglages()
    a = etat.analyser(c["data"], True)  # Grad-CAM toujours calculé sur cette page
    import garde_fous as gf
    v = etat.verifier(c["data"])
    if v["n"] >= 2:
        st.info(f"Cette photo contient {v['n']} fèves : choisissez-en une dans la page Classification pour son analyse "
                "détaillée. L'analyse ci-dessous porte sur l'image entière.", icon=":material/info:")
    elif gf.verdict(v)[0] == "hors":
        st.error("Image hors domaine : elle ne ressemble pas aux fèves du jeu de données. Les visualisations restent "
                 "affichées à titre pédagogique, mais la catégorie indiquée n'a pas de sens.", icon=":material/block:")
    k = a.classe
    html(f'<div class="carte" style="display:flex;gap:1rem;align-items:center;padding:.8rem 1.1rem">'
         f'<img src="{ui.image_b64(inf.apercu(a.originale, 96))}" style="width:56px;height:56px;border-radius:10px"/>'
         f'<div class="nomfichier"><b>{c["nom"]}</b><div class="sous">Catégorie prédite : <b style="color:{inf.COULEURS[k]}">'
         f'{inf.NOMS[k]}</b> · score {fr(100 * a.confiance, 1)} % · source : {c["source"]}</div></div></div>')

    # ------------------------------------------------ prétraitement réel
    ui.section("1 · Prétraitement réellement appliqué", "identique à celui de l'entraînement et de l'évaluation")
    carre = inf.recadrer_carre(a.originale)
    etapes = [(inf.apercu(a.originale), f"<b>Image importée</b> · {a.originale.shape[1]} × {a.originale.shape[0]} px"),
              (inf.apercu(carre), f"<b>Carré central</b> · {carre.shape[1]} × {carre.shape[0]} px"),
              (inf.agrandir(a.image), f"<b>Redimensionnement</b> · {m.taille} × {m.taille} px (méthode PIL de l'entraînement)"),
              (inf.agrandir(inf.entree_normalisee_affichable(m, a.image)),
               "<b>Normalisation ImageNet</b> · tenseur donné au réseau, ramené à 0–255 pour l'affichage")]
    html(ui.defilement([(img, leg, "") for img, leg in etapes], largeur=190))
    moy, ec = m.stats
    st.caption(f"Normalisation par canal : (valeur − moyenne) / écart-type, avec moyenne = ({', '.join(fr(v) for v in moy)}) "
               f"et écart-type = ({', '.join(fr(v) for v in ec)}). Le réseau agrandit ensuite lui-même l'image en interne, "
               "comme pendant l'entraînement.")

    # ------------------------------------------------ espaces de couleur
    ui.section("2 · Trois espaces de couleur", "pour l'analyse uniquement")
    entree = " + ".join(m.espaces)
    st.info(f"Le modèle M3 reçoit uniquement l'image **{entree}**. Les représentations HSV et LAB ci-dessous sont "
            "calculées pour l'analyse : elles ne sont pas des entrées du réseau.", icon=":material/info:")
    html(ui.defilement([(inf.agrandir(inf.convert(a.image, sp), 240), f"<b>{sp}</b> · {sous}", expl)
                        for sp, sous, expl in ESPACES], largeur=220))
    st.caption("HSV et LAB sont affichés en « fausses couleurs » : leurs trois canaux sont envoyés tels quels sur les "
               "canaux rouge, vert et bleu de l'écran.")

    # ------------------------------------------------ décomposition canal par canal
    ui.section("3 · Décomposition dans les espaces de couleur", "les canaux qui apportent une information distincte")
    html(ui.defilement([(img, f"<b>{t}</b>", "") for t, img in etat.decomposition(c["data"])], largeur=150))
    st.caption("Palettes du notebook 02 : niveaux de gris pour R et S (clair = valeur élevée), cercle des teintes pour H, "
               "vert → rouge pour a*, bleu → jaune pour b*. G, B, V et L* ne sont pas répétés : ils mesurent tous, comme R, "
               "la clarté de la fève. R (clarté) sépare surtout la catégorie 3 ; H et b* séparent les catégories 1 et 2.")

    # ------------------------------------------------ descripteurs de texture
    ui.section("4 · Descripteurs de texture", "calculés sur la clarté L*, comme au notebook 03")
    t = etat.texture(c["data"])
    html(ui.defilement([(img, f"<b>{titre}</b>", expl) for titre, img, expl in t["vues"]], largeur=170))
    d1, d2, d3 = st.columns([1, 1.15, 1.15], gap="medium")
    with d1:
        html('<div class="carte" style="height:100%"><h4>GLCM (co-occurrences)</h4><table class="metriques">' + "".join(
            f'<tr><td style="color:{ui.GRIS}">{k}</td><td><b>{fr(v, 3)}</b></td></tr>' for k, v in t["glcm"].items())
            + '</table><div class="sous" style="margin-top:.5rem;font-size:.78rem">Contraste élevé = surface hétérogène ; '
            "énergie et homogénéité élevées = surface régulière.</div></div>")
    with d2:
        dl_ = pd.DataFrame({"Motif": [str(i) for i in range(len(t["lbp"]))], "Part": t["lbp"]})
        st.altair_chart(alt.Chart(dl_).mark_bar(color=ui.CACAO, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Motif:N", sort=None, title="Motif LBP (9 = non uniforme)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Part:Q", title=None, axis=alt.Axis(format="%")), tooltip=[alt.Tooltip("Part:Q", format=".1%")])
            .properties(height=210, title="Histogramme LBP").configure_axis(gridColor="#F1E9E0", labelColor=ui.GRIS,
                                                                            titleColor=ui.GRIS).configure_view(stroke=None),
            width="stretch")
    with d3:
        dg = pd.DataFrame({"Orientation": list(t["gabor"]), "Énergie": list(t["gabor"].values())})
        st.altair_chart(alt.Chart(dg).mark_bar(color="#C98A12", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Orientation:N", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Énergie:Q", title=None),
            tooltip=[alt.Tooltip("Énergie:Q", format=".3f")])
            .properties(height=210, title="Gabor : énergie par orientation").configure_axis(
                gridColor="#F1E9E0", labelColor=ui.GRIS, titleColor=ui.GRIS).configure_view(stroke=None), width="stretch")
    st.info("Ces descripteurs (couleur et texture, 1 242 caractéristiques au total) alimentent les modèles d'apprentissage "
            "classique du chapitre 3, dont XGBoost. Le réseau M3 ne les utilise pas : il apprend ses propres filtres à "
            "partir de l'image RGB.", icon=":material/info:")

    # ------------------------------------------------ Grad-CAM
    ui.section("5 · Grad-CAM", "régions qui contribuent le plus à la prédiction")
    g1, g2 = st.columns([1, 1.3], gap="large")
    with g1:
        if a.carte is not None:
            st.markdown(ui.figure(inf.superposer_carte(a.image, a.carte, taille=320, alpha=opacite),
                                  f"Carte pour la classe « {inf.NOMS[k]} » · opacité réglable dans le panneau latéral"),
                        unsafe_allow_html=True)
        else:
            st.warning("Grad-CAM indisponible pour cette architecture.")
    with g2:
        html("""<div class="carte"><h4>Comment lire cette carte</h4><div class="sous" style="font-size:.9rem;line-height:1.7">
          Grad-CAM pondère les cartes d'activation du bloc 5 d'EfficientNet-B0 par le gradient du score de la classe
          prédite. Les zones <b>rouges</b> sont celles qui font le plus augmenter ce score ; les zones <b>bleues</b>
          y contribuent peu.<br><br>
          C'est une <b>visualisation des régions contributives</b>, pas une preuve du raisonnement interne du réseau :
          une carte cohérente ne garantit pas une prédiction juste. La carte est calculée à la résolution du bloc
          (8 × 8), puis agrandie : elle localise des zones, pas des pixels.</div></div>""")

    # ------------------------------------------------ couleur de la fève
    ui.section("6 · Couleur de la fève", "comparée à la couleur médiane de chaque catégorie")
    c1, c2 = st.columns([1.15, 1.5], gap="large")
    col = a.couleur
    nuance = inf.lab_vers_rgb(col["L*"], col["a*"], col["b*"])
    with c1:
        refs = "".join(
            f'<div style="display:flex;align-items:center;gap:.6rem;margin:.45rem 0">'
            f'<div style="width:38px;height:26px;border-radius:7px;background:{inf.lab_vers_rgb(*r[["L*", "a*", "b*"]])}"></div>'
            f'<div class="sous"><b style="color:{ui.ENCRE}">{n}</b> · L* {r["L*"]} · {r["Teinte"]}</div></div>'
            for n, r in inf.REFERENCES.iterrows())
        html(f"""<div class="carte"><h4>Nuance mesurée (pixels de la fève)</h4>
          <div style="display:flex;gap:1rem;align-items:center">
            <div style="width:84px;height:84px;border-radius:16px;background:{nuance};border:1px solid #0001"></div>
            <div style="font-size:.9rem;line-height:1.7">L* <b>{col['L*']:.0f}</b> (clarté)<br>a* <b>{col['a*']:.0f}</b>
              · b* <b>{col['b*']:.0f}</b><br>teinte H <b>{col['H']:.0f}°</b></div></div>
          <div style="margin-top:1rem">{refs}</div>
          <div class="sous" style="font-size:.76rem;margin-top:.5rem">Couleurs telles que photographiées, sous l'éclairage
          bleuté des clichés.</div></div>""")
    with c2:
        st.altair_chart(graphique_couleur(col), width="stretch")
        st.caption("Plan chromatique a*/b* (losange : cette fève). Cette lecture aide à comprendre le résultat ; ce n'est "
                   "pas la règle de décision du réseau.")


def graphique_couleur(c: dict) -> alt.Chart:
    ref = inf.REFERENCES.reset_index(names="Catégorie")
    ref["Couleur"], ref["Type"] = inf.COULEURS, "Référence"
    moi = pd.DataFrame([{"Catégorie": "Cette fève", "a*": c["a*"], "b*": c["b*"], "L*": c["L*"],
                         "Couleur": inf.lab_vers_rgb(c["L*"], c["a*"], c["b*"]), "Type": "Cette fève"}])
    base = alt.Chart(pd.concat([ref, moi])).encode(
        x=alt.X("a*:Q", title="a* (vert → rouge)", scale=alt.Scale(domain=[0, 30])),
        y=alt.Y("b*:Q", title="b* (bleu → jaune)", scale=alt.Scale(domain=[-25, 20])),
        tooltip=["Catégorie", alt.Tooltip("L*:Q", format=".0f"), alt.Tooltip("a*:Q", format=".0f"),
                 alt.Tooltip("b*:Q", format=".0f")])
    pts = base.mark_point(filled=True, size=420, stroke="white", strokeWidth=2, opacity=1).encode(
        color=alt.Color("Couleur:N", scale=None),
        shape=alt.Shape("Type:N", scale=alt.Scale(domain=["Référence", "Cette fève"], range=["circle", "diamond"]),
                        legend=None))
    txt = base.transform_filter("datum.Type == 'Référence'").mark_text(
        dx=16, align="left", fontSize=12, fontWeight=600, color=ui.ENCRE).encode(text="Catégorie:N")
    txt_moi = base.transform_filter("datum.Type == 'Cette fève'").mark_text(
        dx=-14, align="right", fontSize=12, fontWeight=700, color=ui.ENCRE).encode(text="Catégorie:N")
    return (pts + txt + txt_moi).properties(height=280).configure_axis(
        gridColor="#F1E9E0", domainColor="#D9C7B5", labelColor=ui.GRIS, titleColor=ui.GRIS)
