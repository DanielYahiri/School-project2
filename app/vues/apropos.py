"""Page « À propos » : contexte, méthode, performances et limites du système."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import etat
import inference as inf
import ui
from ui import fr, html, pct


def afficher():
    ui.entete("À propos du projet", "Contexte, méthode, performances mesurées et limites de CacaoScan.", "ℹ️")
    t1, t2, t3, t4 = st.tabs([":material/school: Le projet", ":material/monitoring: Performances",
                              ":material/report: Limites", ":material/group: Les auteurs"])
    with t1:
        projet()
    with t2:
        performances()
    with t3:
        limites()
    with t4:
        ui.cartes_auteurs()


def projet():
    html("""<div class="carte"><h4>Contexte et objectif</h4><div class="sous" style="font-size:.92rem;line-height:1.7">
      La qualité marchande du cacao s'apprécie notamment par l'examen visuel des fèves, en particulier lors de l'épreuve à la coupe.
      Ce projet de Master 2 (Deep Learning, Université Félix Houphouët-Boigny) étudie la <b>classification automatique
      de photos de fèves en trois catégories</b>, celles définies dans le jeu de données, en comparant des approches
      d'apprentissage classique sur caractéristiques de couleur et de texture et des réseaux de neurones profonds.</div></div>""")
    etapes = [("Données", "4 470 photos de 60 × 60 px ; 4 399 conservées, 1 540 fèves identifiées."),
              ("Découpage par fève", "Entraînement 3 519 images, test 880 images (308 fèves), sans fève commune."),
              ("Prétraitement", "Recadrage carré, 60 × 60 px, normalisation ImageNet ; augmentations à l'entraînement."),
              ("Modèle", "EfficientNet-B0 pré-entraîné sur ImageNet, tête linéaire à 3 sorties, réajusté sur les fèves."),
              ("Explication", "Grad-CAM sur le bloc 5 : zones de l'image qui pèsent le plus dans la décision.")]
    html('<div class="etapes">' + "".join(f'<div class="etape"><div class="n">{i}</div><b>{t}</b><div class="sous">{d}</div></div>'
                                          for i, (t, d) in enumerate(etapes, 1)) + "</div>")
    st.write("")
    m1, m2 = st.columns(2, gap="large")
    with m1:
        html("""<div class="carte"><h4>Pourquoi ce modèle ?</h4><div class="sous" style="font-size:.9rem;line-height:1.65">
          Huit architectures ont été comparées (CNN classique, multi-échelle, siamois, Transformer, ANFIS…) sur trois graines.
          <b>EfficientNet-B0 (M3)</b> obtient la meilleure macro-F1 moyenne (0,959 ± 0,008), devant XGBoost sur
          caractéristiques de couleur et de texture (0,948). L'étude d'ablation montre qu'aucun composant ajouté au CNN
          de base n'apporte de gain significatif.<br><br>
          Le modèle de l'application est l'exécution de graine 42, choisie sur la validation (macro-F1 test 0,952).</div></div>""")
    with m2:
        perf = etat.performances()
        if perf:
            g = perf["global"]
            html(f"""<div class="carte"><h4>Performances obtenues (test)</h4><table class="metriques">
              <tr><td>Macro-F1</td><td><b>{fr(g['macro_f1'])}</b></td></tr>
              <tr><td>Exactitude</td><td><b>{pct(g['accuracy'], 1)}</b></td></tr>
              <tr><td>MCC</td><td><b>{fr(g['mcc'])}</b></td></tr>
              <tr><td>ROC-AUC macro</td><td><b>{fr(g['auc'])}</b></td></tr>
              <tr><td>Macro-F1 par fève (vote)</td><td><b>{fr(g['macro_f1_feve'])}</b></td></tr></table>
              <div class="sous" style="margin-top:.6rem">Détail complet dans l'onglet « Performances du modèle ».</div></div>""")


def limites():
    ui.grille([
        ("📷", "Conditions de prise de vue", "Photos d'entraînement de 60 × 60 px, sur fond blanc bleuté, même appareil, "
         "même jour. Une photo prise autrement peut être mal classée ; l'application le signale quand elle le détecte."),
        ("🎯", "Catégories 1 et 2", "Les erreurs restantes opposent presque toutes ces deux catégories, séparées par une "
         "nuance de teinte."),
        ("🔥", "Grad-CAM", "Montre les régions qui contribuent à la prédiction, pas le raisonnement interne du réseau : "
         "une carte cohérente ne garantit pas une prédiction juste."),
        ("🏷️", "Sens des catégories", "Les catégories sont celles du jeu de données ; elles ne sont pas assimilées à des "
         "niveaux de fermentation."),
    ], colonnes=2)
    st.write("")
    html("""<div class="carte" style="border-left:5px solid #B26A00"><h4>Usage de l'application</h4>
      <div class="sous" style="font-size:.92rem;line-height:1.7">CacaoScan est un <b>outil expérimental</b> de
      classification sur les trois catégories du jeu de données, conçu pour la démonstration académique. Il ne remplace
      <b>ni une expertise professionnelle de la qualité du cacao, ni l'épreuve officielle à la coupe</b>.<br><br>
      Confidentialité : les images importées sont traitées en mémoire, jamais enregistrées sur le serveur. L'historique
      disparaît à la fermeture de l'onglet.</div></div>""")


AXES = dict(gridColor="#F1E9E0", domainColor="#D9C7B5", labelColor=ui.GRIS, titleColor=ui.GRIS, labelFontSize=12)

def performances():
    seuil, _, _ = etat.reglages()
    perf = etat.performances()
    if perf is None:
        st.warning("Lancez `python app/precalcul.py` pour générer `app/assets/performances.json`.")
    else:
        g = perf["global"]
        html(f'<div class="sous" style="margin-bottom:.8rem">Modèle de l\'application évalué sur l\'ensemble de test : '
             f'<b>{perf["n_images"]} images de {perf["n_feves"]} fèves</b> qu\'il n\'a jamais vues, séparées par fève '
             "pour qu'aucune photo d'une même fève ne soit à la fois en entraînement et en test.</div>")
        cs = st.columns(5)
        for c, (v, l, d) in zip(cs, [
            (fr(g["macro_f1"]), "Macro-F1", "métrique principale"),
            (pct(g["accuracy"], 1), "Exactitude", f"{round(g['accuracy'] * perf['n_images'])} / {perf['n_images']} images"),
            (fr(g["mcc"]), "MCC", "corrélation de Matthews"),
            (fr(g["auc"]), "ROC-AUC", "moyenne un-contre-tous"),
            (fr(g["macro_f1_feve"]), "Macro-F1 par fève", "vote sur les clichés d'une fève"),
        ]):
            with c:
                ui.kpi(v, l, d)

        ui.section("Où le modèle se trompe-t-il ?", "matrice de confusion et scores par catégorie")
        p1, p2 = st.columns([1, 1.1], gap="large")
        with p1:
            norm = st.toggle("En pourcentage de chaque vraie catégorie", value=False)
            cm = np.array(perf["confusion"])
            dfc = pd.DataFrame([{"Vraie": inf.NOMS[i], "Prédite": inf.NOMS[j], "n": int(cm[i, j]),
                                 "part": cm[i, j] / cm[i].sum()} for i in range(3) for j in range(3)])
            dfc["texte"] = dfc.part.map(lambda v: pct(v, 1)) if norm else dfc.n.astype(str)
            champ = "part" if norm else "n"
            base = alt.Chart(dfc).encode(x=alt.X("Prédite:N", title="Catégorie prédite", axis=alt.Axis(labelAngle=0)),
                                         y=alt.Y("Vraie:N", title="Vraie catégorie"))
            cases = base.mark_rect(cornerRadius=6, stroke="white", strokeWidth=3).encode(
                color=alt.Color(f"{champ}:Q", scale=alt.Scale(range=["#FBF6F1", ui.CACAO]), legend=None),
                tooltip=["Vraie", "Prédite", alt.Tooltip("n:Q", title="images"),
                         alt.Tooltip("part:Q", format=".1%", title="part de la vraie catégorie")])
            seuil_txt = (dfc[champ].max() * 0.5)
            textes = base.mark_text(fontSize=18, fontWeight=700).encode(
                text="texte:N",
                color=alt.condition(f"datum.{champ} > {seuil_txt}", alt.value("white"), alt.value(ui.ENCRE)))
            st.altair_chart((cases + textes).properties(height=330).configure_axis(**AXES).configure_view(stroke=None),
                            width="stretch")
        with p2:
            rows = ""
            for k, (nom, s) in enumerate(zip(inf.NOMS, perf["par_classe"])):
                cells = "".join(f'<td><div class="mini"><div class="piste"><div class="barre" style="width:{100 * s[x]:.0f}%;'
                                f'background:{inf.COULEURS[k]}"></div></div><b>{fr(s[x])}</b></div></td>'
                                for x in ("precision", "rappel", "f1"))
                rows += (f'<tr><td><span class="point" style="background:{inf.COULEURS[k]}"></span><b>{nom}</b>'
                         f'<div class="sous">{s["effectif"]} images</div></td>{cells}</tr>')
            e12, e21 = cm[0, 1], cm[1, 0]
            html(f"""<div class="carte" style="margin-top:2.6rem"><table class="metriques">
              <tr><th>Catégorie</th><th>Précision</th><th>Rappel</th><th>F1</th></tr>{rows}</table>
              <div class="astuce">💡 <b>Lecture :</b> la catégorie 3 est reconnue sans erreur. Sur
              {int(cm.sum() - np.trace(cm))} erreurs, {e12 + e21} opposent les catégories 1 et 2, dont {e12} fèves de
              catégorie 1 prises pour la catégorie 2 : le modèle privilégie le rappel de la catégorie 2.</div></div>""")

        ui.section("Séparer les catégories, quel que soit le seuil", "courbes ROC un-contre-tous")
        r1, r2 = st.columns([1.3, 1], gap="large")
        with r1:
            dr = pd.concat([pd.DataFrame({"FPR": c["fpr"], "TPR": c["tpr"],
                                          "Catégorie": f"{inf.NOMS[k]} (AUC {fr(c['auc'])})"})
                            for k, c in enumerate(perf["roc"])])
            noms_auc = list(dr["Catégorie"].unique())
            roc = alt.Chart(dr).mark_line(strokeWidth=2.5, interpolate="step-after").encode(
                x=alt.X("FPR:Q", title="Taux de faux positifs", axis=alt.Axis(format="%")),
                y=alt.Y("TPR:Q", title="Taux de vrais positifs", axis=alt.Axis(format="%")),
                color=alt.Color("Catégorie:N", scale=alt.Scale(domain=noms_auc, range=inf.COULEURS),
                                legend=alt.Legend(orient="bottom-right", title=None, fillColor="white", padding=8)),
                tooltip=["Catégorie", alt.Tooltip("FPR:Q", format=".1%"), alt.Tooltip("TPR:Q", format=".1%")])
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[4, 4], color="#CDBFB2").encode(x="x:Q", y="y:Q")
            st.altair_chart((diag + roc).properties(height=330).configure_axis(**AXES).configure_view(stroke=None),
                            width="stretch")
        with r2:
            conf = pd.DataFrame({"c": perf["confiance"]["correctes"] + perf["confiance"]["erreurs"],
                                 "ok": [1] * len(perf["confiance"]["correctes"]) + [0] * len(perf["confiance"]["erreurs"])})
            seuils = np.round(np.arange(0.40, 0.991, 0.01), 2)
            cou = pd.DataFrame([{"Seuil": s, "Part des images jugées fiables": (conf.c >= s).mean(),
                                 "Exactitude sur ces images": conf.ok[conf.c >= s].mean()} for s in seuils])
            cou_l = cou.melt("Seuil", var_name="Mesure", value_name="Valeur")
            lignes = alt.Chart(cou_l).mark_line(strokeWidth=2.5).encode(
                x=alt.X("Seuil:Q", title="Seuil de confiance", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.4, 1])),
                y=alt.Y("Valeur:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.6, 1])),
                color=alt.Color("Mesure:N", scale=alt.Scale(range=[ui.CACAO, "#C98A12"]),
                                legend=alt.Legend(orient="bottom", title=None, direction="vertical", labelLimit=0)),
                tooltip=[alt.Tooltip("Seuil:Q", format=".0%"), "Mesure", alt.Tooltip("Valeur:Q", format=".1%")])
            regle = alt.Chart(pd.DataFrame({"s": [seuil]})).mark_rule(color=ui.ROUGE, strokeDash=[5, 4], size=2).encode(x="s:Q")
            st.altair_chart((lignes + regle).properties(height=300, title="Effet du seuil de confiance")
                            .configure_axis(**AXES).configure_view(stroke=None), width="stretch")
            ligne_s = cou.iloc[(cou.Seuil - seuil).abs().argmin()]
            st.caption(f"Au seuil actuel ({pct(seuil)}), {pct(ligne_s['Part des images jugées fiables'], 1)} des images sont jugées "
                       f"fiables, avec une exactitude de {pct(ligne_s['Exactitude sur ces images'], 1)} ; "
                       "les autres sont signalées « à vérifier ».")

        ui.section("Comparaison avec les autres approches", "macro-F1 sur le même ensemble de test")
        dcmp = pd.DataFrame(perf["comparaison"]).sort_values("f1", ascending=False)
        dcmp["bas"] = dcmp.f1 - dcmp.ecart.fillna(0)
        dcmp["haut"] = dcmp.f1 + dcmp.ecart.fillna(0)
        dcmp["texte"] = dcmp.f1.map(fr)
        familles = ["Apprentissage classique", "CNN entraîné de zéro (3 graines)", "Apprentissage par transfert (3 graines)"]
        coul = alt.Scale(domain=familles, range=["#C98A12", "#B9A898", ui.CACAO])
        base = alt.Chart(dcmp).encode(y=alt.Y("modele:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
        barres = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("f1:Q", title="Macro-F1 (test)", scale=alt.Scale(domain=[0.85, 0.975], clamp=True)),
            color=alt.Color("famille:N", scale=coul, legend=alt.Legend(orient="top", title=None, labelLimit=0)),
            tooltip=[alt.Tooltip("modele:N", title="Modèle"), alt.Tooltip("famille:N", title="Famille"),
                     alt.Tooltip("f1:Q", format=".3f", title="Macro-F1"), alt.Tooltip("ecart:Q", format=".3f", title="écart-type")])
        err = base.mark_rule(color=ui.ENCRE, opacity=.6).encode(x="bas:Q", x2="haut:Q")
        txt = base.mark_text(align="left", dx=8, fontSize=12, color=ui.ENCRE).encode(x="haut:Q", text="texte:N")
        st.altair_chart((barres + err + txt).properties(height=34 * len(dcmp)).configure_axis(**AXES)
                        .configure_view(stroke=None), width="stretch")
        st.caption("Moyenne sur 3 graines pour les CNN (trait : ± un écart-type). L'axe commence à 0,85 pour rendre "
                   "visibles des écarts de quelques points. Le modèle de l'application (graine 42) atteint "
                   f"{fr(g['macro_f1'])}, dans l'intervalle de M3.")

        ui.section("Galerie des erreurs", f"{len(perf['erreurs'])} images mal classées, les plus « sûres » d'abord")
        err_df = pd.DataFrame(perf["erreurs"])
        fv = st.segmented_control("Vraie catégorie", ["Toutes"] + inf.NOMS, default="Toutes", key="filtre_err")
        if fv not in (None, "Toutes"):
            err_df = err_df[err_df.vraie == inf.NOMS.index(fv)]
        if err_df.empty:
            st.success("Aucune erreur pour cette catégorie.")
        else:
            n_aff = st.session_state.get("n_err", 12)
            vis = err_df.head(n_aff)
            for debut in range(0, len(vis), 6):
                cs = st.columns(6)
                for c, (_, e) in zip(cs, vis.iloc[debut:debut + 6].iterrows()):
                    c.markdown(ui.figure(etat.vignette(e.path, 140),
                                         f'Vraie <b style="color:{inf.COULEURS[e.vraie]}">{inf.NOMS[e.vraie][-1]}</b> → '
                                         f'prédite <b style="color:{inf.COULEURS[e.predite]}">{inf.NOMS[e.predite][-1]}</b>'
                                         f' · {fr(100 * max(e.probas), 0)} %'), unsafe_allow_html=True)
            if len(err_df) > n_aff and st.button("Afficher plus d'erreurs"):
                st.session_state.n_err = n_aff + 12
                st.rerun()
            st.caption("Les erreurs concernent surtout des fèves à la frontière des catégories 1 et 2, dont la teinte est "
                       "intermédiaire : même à l'œil, la distinction est délicate.")


