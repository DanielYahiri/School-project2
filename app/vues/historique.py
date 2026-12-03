"""Historique des classifications de la session : consultation, comparaison, export CSV."""
import altair as alt
import pandas as pd
import streamlit as st

import etat
import inference as inf
import ui
from ui import fr, html, pct


def afficher():
    ui.entete("Historique", "Les classifications lancées pendant cette session, à comparer et à exporter.", "🗂️")
    st.toggle("Conserver une miniature des images dans l'historique", key="_miniatures",
              value=st.session_state.get("miniatures", False),
              on_change=lambda: st.session_state.update(miniatures=st.session_state._miniatures),
              help="Miniature de 64 px gardée en mémoire pendant la session uniquement. Aucune image n'est enregistrée "
                   "sur le serveur ; tout disparaît à la fermeture de l'onglet.")
    h = etat.historique()
    if not h:
        ui.vide("Aucune analyse pour l'instant",
                "Chaque classification lancée depuis la page <b>Classification</b> est ajoutée ici avec sa date, le nom "
                "du fichier, la catégorie prédite, les trois scores et le temps d'inférence.<br><br>Rien n'est conservé "
                "après la fermeture de l'onglet.")
        st.button("Aller à la classification", type="primary", icon=":material/arrow_forward:",
                  on_click=etat.aller, args=("Classification",))
        return

    df = pd.DataFrame(h)
    if "domaine" not in df:
        df["domaine"] = ""
    cs = st.columns(4)
    with cs[0]:
        ui.kpi(str(len(df)), "analyses", f"{df.id.nunique()} images distinctes")
    with cs[1]:
        ui.kpi(f"{fr(df.duree_ms.median(), 1)} ms", "temps d'inférence médian", "réseau seul, sur cette machine")
    with cs[2]:
        ui.kpi(pct(df.confiance.mean(), 1), "score moyen", "de la catégorie prédite")
    with cs[3]:
        ok = df[df.vraie != ""]
        ui.kpi(pct((ok.vraie == ok.categorie).mean(), 0) if len(ok) else "—", "conformes",
               f"sur {len(ok)} fèves de test" if len(ok) else "aucune fève de test")

    ui.section("Comparer des analyses", "scores des trois catégories, côte à côte")
    df["libelle"] = df.apply(lambda r: f"#{r.n} · {r.fichier}", axis=1)
    choix = st.multiselect("Analyses à comparer", list(df.libelle[::-1]), default=list(df.libelle[::-1][:4]),
                           max_selections=8, label_visibility="collapsed")
    if choix:
        d = df[df.libelle.isin(choix)].melt(id_vars=["libelle", "categorie"], value_vars=["p1", "p2", "p3"],
                                            var_name="cle", value_name="Score")
        d["Catégorie"] = d.cle.map({"p1": inf.NOMS[0], "p2": inf.NOMS[1], "p3": inf.NOMS[2]})
        barres = alt.Chart(d).mark_bar(stroke="white", strokeWidth=2).encode(
            y=alt.Y("libelle:N", title=None, sort=choix, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Score:Q", stack="normalize", title="Score de confiance", axis=alt.Axis(format="%", tickCount=5)),
            color=alt.Color("Catégorie:N", scale=alt.Scale(domain=inf.NOMS, range=inf.COULEURS),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("cle:N"),
            tooltip=[alt.Tooltip("libelle:N", title="Analyse"), "Catégorie", alt.Tooltip("Score:Q", format=".1%")])
        st.altair_chart(barres.properties(height=alt.Step(38)).configure_axis(
            gridColor="#F1E9E0", labelColor=ui.GRIS, titleColor=ui.GRIS).configure_view(stroke=None), width="stretch")

    ui.section("Toutes les analyses", "la plus récente en premier")
    vue = df.iloc[::-1].rename(columns={"n": "N°", "date": "Date et heure", "fichier": "Fichier", "source": "Source",
                                        "categorie": "Catégorie prédite", "confiance": "Score", "p1": f"P({inf.NOMS[0]})",
                                        "p2": f"P({inf.NOMS[1]})", "p3": f"P({inf.NOMS[2]})",
                                        "duree_ms": "Inférence (ms)", "vraie": "Vraie catégorie", "miniature": "Image",
                                        "domaine": "Domaine"})
    colonnes = (["Image"] if vue["Image"].notna().any() else []) + [
        "N°", "Date et heure", "Fichier", "Catégorie prédite", "Score", f"P({inf.NOMS[0]})", f"P({inf.NOMS[1]})",
        f"P({inf.NOMS[2]})", "Inférence (ms)", "Domaine", "Vraie catégorie", "Source"]
    st.dataframe(vue[colonnes], hide_index=True, width="stretch",
                 row_height=56 if "Image" in colonnes else None,
                 column_config={
                     "Image": st.column_config.ImageColumn("Image", width="small"),
                     "Score": st.column_config.ProgressColumn("Score", format="percent", min_value=0, max_value=1),
                     "Inférence (ms)": st.column_config.NumberColumn(format="%.1f"),
                     **{f"P({c})": st.column_config.NumberColumn(format="%.3f") for c in inf.NOMS}})

    export = df.drop(columns=["miniature", "libelle"]).round({"confiance": 4, "p1": 4, "p2": 4, "p3": 4, "duree_ms": 1}).rename(columns={
        "n": "numero", "id": "identifiant_image", "p1": "p_categorie_1", "p2": "p_categorie_2", "p3": "p_categorie_3",
        "duree_ms": "inference_ms", "vraie": "vraie_categorie"})
    b1, b2, _ = st.columns([1.2, 1, 2])
    b1.download_button("Télécharger l'historique (CSV)", export.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name="historique_cacaoscan.csv", mime="text/csv", type="primary",
                       icon=":material/download:", width="stretch")
    if b2.button("Vider l'historique", icon=":material/delete:", width="stretch"):
        st.session_state.historique = []
        st.rerun()
    html('<div class="sous" style="margin-top:.6rem">L\'identifiant (empreinte du fichier) relie chaque ligne à son image : '
         "deux images différentes ne peuvent pas partager une ligne.</div>")
