"""Page de classification : une fève (fonction centrale) ou un lot de fèves."""
import datetime as dt

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import etat
import garde_fous as gf
import inference as inf
import rapport
import ui
from ui import fr, html, pct

DESCRIPTIONS = {k: f"Teinte typique : {t}." for k, t in enumerate(inf.REFERENCES["Teinte"])}


def afficher():
    ui.entete("Classification", "Importez la photo d'une fève, vérifiez-la, puis lancez la classification.", "🔬")
    une, lot = st.tabs([":material/center_focus_strong: Une fève", ":material/stacks: Plusieurs fèves"])
    with une:
        une_feve()
    with lot:
        plusieurs_feves()


# ================================================================ une fève
def nouvelle_analyse():
    s = st.session_state
    for k in ("candidat", "courant", "exemple"):
        s.pop(k, None)
    s.n_upl = s.get("n_upl", 0) + 1


def tirer_galerie(n_par_classe: int = 2) -> list[int]:
    ex = etat.exemples()
    rng = np.random.default_rng()
    return [int(i) for k in range(3) for i in rng.choice(ex.index[ex.label == k], n_par_classe, replace=False)]


def choisir_image():
    """Panneau de gauche : source de l'image. Renseigne st.session_state.candidat."""
    s, ex = st.session_state, etat.exemples()
    html('<div class="carte"><h4>1 · Choisir une image</h4><div class="sous">Photo JPG, JPEG ou PNG d\'une seule fève, '
         "ou fève de la galerie de test (880 images jamais vues par le modèle).</div></div>")
    source = st.segmented_control("Source", ["Galerie", "Importer", "Caméra"], default="Galerie",
                                  label_visibility="collapsed", key="source")
    if source in ("Importer", "Caméra"):
        cle_w = f"upl{s.get('n_upl', 0)}"
        f = (st.file_uploader("Photo d'une fève", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key=cle_w)
             if source == "Importer" else
             st.camera_input("Photographiez la fève sur un fond clair", label_visibility="collapsed", key=cle_w + "c"))
        if f is not None:
            data = f.getvalue()
            if s.get("candidat", {}).get("cle") != etat.cle(data):
                s.candidat = {"data": data, "nom": getattr(f, "name", "photo.jpg"), "vraie": None, "source": source,
                              "cle": etat.cle(data), "taille_ko": len(data) / 1024}
    elif not ex.empty:
        s.setdefault("galerie", tirer_galerie())
        cle_sel = "sel_" + "_".join(map(str, s.galerie))   # nouvelle sélection à chaque tirage
        choix = s.get(cle_sel)
        # vignettes en grille fixe de 3 colonnes (même sur téléphone), numérotées ; la sélection est encadrée
        html('<div class="galerie">' + "".join(
            f'<div class="g{" sel" if choix == n else ""}"><img src="{ui.image_b64(etat.vignette(ex.path[i], 160))}"/>'
            f'<span class="num">{"✓" if choix == n else n}</span></div>'
            for n, i in enumerate(s.galerie, 1)) + "</div>")
        choix = st.pills("Sélectionnez une fève (numéro sur la vignette)", list(range(1, len(s.galerie) + 1)),
                         format_func=lambda n: f"  {n}  ", key=cle_sel)
        b1, b2 = st.columns([1.6, 1])
        if b1.button("Choisir cette fève", type="primary", icon=":material/check:", width="stretch",
                     disabled=choix is None):
            i = s.galerie[choix - 1]
            data = etat.octets_exemple(ex.path[i])
            s.exemple = i
            s.candidat = {"data": data, "nom": ex.path[i].split("/")[-1], "vraie": int(ex.label[i]),
                          "source": "Galerie de test", "cle": etat.cle(data), "taille_ko": len(data) / 1024}
            st.rerun()
        if b2.button("Autres", icon=":material/shuffle:", width="stretch", help="Tirer six autres fèves"):
            s.galerie = tirer_galerie()
            st.rerun()
    else:
        st.warning("Galerie indisponible : `data/feve.zip` ou `data/splits/split.csv` est absent.")


def verifier_et_lancer(m):
    """Aperçu, vérification du fichier et bouton de classification."""
    s = st.session_state
    c = s.get("candidat")
    if c is None:
        return
    try:
        img = inf.lire_image(c["data"])
    except ValueError as e:
        st.error(str(e))
        return
    h, w = img.shape[:2]
    html(f"""<div class="carte"><h4>2 · Vérifier l'image</h4>
      <div style="display:flex;gap:1rem;align-items:center">
        <img src="{ui.image_b64(inf.apercu_entier(img, 160))}" style="width:96px;height:96px;border-radius:12px;object-fit:contain;background:#F7F1EA;flex-shrink:0"/>
        <div class="sous nomfichier" style="line-height:1.75"><b style="color:{ui.ENCRE}">{c['nom']}</b><br>
          {inf.format_image(c['data'])} · {w} × {h} px · {fr(c['taille_ko'], 1)} Ko<br>source : {c['source']}</div></div></div>""")
    deja = s.get("courant", {}).get("cle") == c["cle"]
    if st.button("Classification effectuée" if deja else "Lancer la classification", type="primary",
                 icon=":material/check_circle:" if deja else ":material/play_arrow:", width="stretch", disabled=deja):
        _, avec_carte, _ = etat.reglages()
        barre = st.progress(0.0, text="Lecture et contrôle de l'image…")
        v = etat.verifier(c["data"])
        barre.progress(0.3, text="Garde-fous : nombre de fèves et ressemblance aux photos d'entraînement…")
        if v["n"] >= 2:  # photo à plusieurs fèves : chacune est découpée et classée séparément
            for i, d in enumerate(etat.decoupes(c["data"]), 1):
                barre.progress(0.3 + 0.6 * i / v["n"], text=f"Classification de la fève {i} sur {v['n']}…")
                a = etat.analyser(d, False)
                etat.ajouter_historique(a, {"cle": etat.cle(d), "nom": f"{c['nom']} · fève {i}", "vraie": None,
                                            "source": c["source"]}, s.get("miniatures", False),
                                        gf.verdict(etat.verifier(d))[1])
        else:
            barre.progress(0.45, text=f"Prétraitement ({m.taille} × {m.taille} px, normalisation) et inférence…")
            a = etat.analyser(c["data"], avec_carte)
            barre.progress(0.85, text="Explication Grad-CAM et contrôles qualité…")
            if gf.verdict(v)[0] != "hors":
                etat.ajouter_historique(a, {**c, "vraie": c["vraie"]}, s.get("miniatures", False), gf.verdict(v)[1])
        etat.definir_courant(c["data"], c["nom"], c["vraie"], c["source"])
        barre.progress(1.0, text="Terminé")
        barre.empty()
        st.rerun()


def une_feve():
    m = etat.modele()
    seuil, avec_carte, opacite = etat.reglages()
    gauche, droite = st.columns([1, 2.15], gap="large")
    with gauche:
        choisir_image()
        verifier_et_lancer(m)

    c = etat.courant()
    cand = st.session_state.get("candidat")
    with droite:
        if c is None or cand is None or c["cle"] != cand["cle"]:
            ui.vide("Prête pour l'analyse",
                    "Choisissez une image à gauche, vérifiez son format et ses dimensions, puis cliquez sur "
                    "<b>Lancer la classification</b>.<br><br>Vous obtiendrez la catégorie prédite, les scores de confiance "
                    "des trois catégories, les informations techniques, la carte Grad-CAM et une fiche PDF.<br><br>"
                    "<div class='astuce'>📸 <b>Pour une photo maison :</b> une seule fève, centrée, qui remplit environ "
                    "deux tiers du cadre, sur fond blanc et sous une lumière du jour diffuse.</div>")
            return
        v = etat.verifier(c["data"])
        if v["n"] >= 2:
            resultat_multiple(c, v, seuil)
            return
        code, libelle = gf.verdict(v)
        if code == "hors":
            hors_domaine(v["ood"], libelle)
            with st.expander("Afficher quand même la réponse du modèle (non fiable)"):
                resultat(m, etat.analyser(c["data"], avec_carte), c, seuil, avec_carte, opacite, v)
            st.button("Nouvelle analyse", icon=":material/restart_alt:", on_click=nouvelle_analyse)
            return
        resultat(m, etat.analyser(c["data"], avec_carte), c, seuil, avec_carte, opacite, v)


def hors_domaine(ood: dict, libelle: str = ""):
    if ood.get("vide"):
        titre, texte = "Aucune fève détectée", "L'image est uniforme ou ne contient aucun objet distinct du fond."
    elif libelle.startswith("Pas une fève"):
        titre = "Cette image ne montre pas une fève isolée sur un fond clair"
        texte = ("Elle s'écarte des photos d'entraînement et ne contient pas d'objet unique et compact se détachant "
                 "d'un fond clair (texte, capture d'écran, scène, fond sombre…). Le modèle ne connaît que trois "
                 "catégories de fèves : il en choisirait toujours une, même pour une image sans fève. "
                 "Aucune catégorie n'est donc affichée.")
    else:
        titre = "Cette image ne ressemble pas aux fèves du jeu de données"
        texte = (f"Elle est {fr(ood['rapport'], 2)} fois plus éloignée des photos d'entraînement que le seuil de "
                 "référence, que seules 0,5 % des fèves de test dépassent (mesure faite sur la représentation interne "
                 "du réseau). Le modèle ne connaît que "
                 "trois catégories de fèves : il en choisirait toujours une, même pour une image sans fève. "
                 "Aucune catégorie n'est donc affichée.")
    html(f"""<div class="carte" style="border-left:6px solid {ui.ROUGE}"><h4>⛔ {titre}</h4>
      <div class="sous" style="font-size:.92rem;line-height:1.65">{texte}<br><br>
      <b>Conseil :</b> photographiez une seule fève de cacao, centrée, sur un fond clair et uni.</div></div>""")


def resultat_multiple(c: dict, v: dict, seuil: float):
    """Photo contenant plusieurs fèves : une carte par fève découpée."""
    img = inf.lire_image(c["data"])
    import cv2
    vue = img.copy()
    ep = max(2, int(0.006 * max(img.shape[:2])))
    for i, (x0, y0, x1, y1) in enumerate(v["boites"], 1):
        cv2.rectangle(vue, (x0, y0), (x1, y1), (201, 138, 18), ep)
        cv2.putText(vue, str(i), (x0 + ep * 2, y0 + ep * 12), cv2.FONT_HERSHEY_SIMPLEX, ep / 2.2, (201, 138, 18), ep)
    html(f"""<div class="carte" style="border-left:6px solid {ui.AMBRE}"><h4>🫘 {v['n']} fèves détectées sur la photo</h4>
      <div class="sous" style="font-size:.9rem">Le modèle a été entraîné sur des photos d'une seule fève : chaque fève est
      donc découpée avec une marge de fond, puis classée séparément.</div></div>""")
    st.image(vue, width="stretch")
    tuiles, lignes = [], []
    for i, d in enumerate(etat.decoupes(c["data"]), 1):
        a = etat.analyser(d, False)
        code, lib = gf.verdict(etat.verifier(d))
        tuiles.append((ui.image_b64(inf.agrandir(a.image, 160)), f"Fève {i} · {inf.NOMS[a.classe].replace('Catégorie ', 'Cat. ')} · "
                       f"{a.confiance * 100:.0f} %", inf.COULEURS[a.classe], None if code != "hors" else False))
        lignes.append({"Fève": i, "Catégorie prédite": inf.NOMS[a.classe] if code != "hors" else "—",
                       "Confiance": a.confiance, "Domaine": lib,
                       **{f"P({n})": float(p) for n, p in zip(inf.NOMS, a.probas)}})
    ui.section("Résultat fève par fève", "bordure : couleur de la catégorie prédite")
    ui.apercu_lot(tuiles)
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", column_config={
        "Confiance": st.column_config.ProgressColumn("Confiance", format="percent", min_value=0, max_value=1),
        **{f"P({n})": st.column_config.NumberColumn(format="%.3f") for n in inf.NOMS}})
    st.caption("Limites : les fèves qui se touchent sont comptées comme une seule ; la détection suppose un fond clair et uni.")
    choix = st.selectbox("Voir le détail d'une fève (Grad-CAM, couleur, fiche PDF)", [f"Fève {i}" for i in range(1, v["n"] + 1)],
                         index=None, placeholder="Choisir une fève…")
    if choix:
        i = int(choix.split()[1])
        d = etat.decoupes(c["data"])[i - 1]
        st.session_state.candidat = {"data": d, "nom": f"{c['nom']} · fève {i}", "vraie": None, "source": c["source"],
                                     "cle": etat.cle(d), "taille_ko": len(d) / 1024}
        etat.definir_courant(d, f"{c['nom']} · fève {i}", None, c["source"])
        st.rerun()
    st.button("Nouvelle analyse", icon=":material/restart_alt:", on_click=nouvelle_analyse, key="nv_multi")


def resultat(m, a, c, seuil, avec_carte, opacite, v=None):
    ood = v["ood"] if v else None
    k, vraie = a.classe, c["vraie"]
    texte, style = etat.niveau_confiance(a.confiance, seuil)
    pilules = [(("✓ " if style == "ok" else "! ") + texte, style)]
    indicatif = v is not None and gf.verdict(v)[0] == "eloignee"
    if indicatif:
        pilules.append(("ⓘ Résultat indicatif", "neutre"))
    if vraie is not None:
        pilules.append(("✓ Conforme à la vraie catégorie", "ok") if vraie == k
                       else (f"✗ Vraie catégorie : {inf.NOMS[vraie]}", "erreur"))
    ui.carte_resultat(inf.NOMS[k], inf.COULEURS[k], DESCRIPTIONS[k], a.confiance, pilules,
                      ui.barres_probas(inf.NOMS, a.probas, inf.COULEURS))
    if indicatif:
        st.caption("ⓘ **Résultat indicatif** : cette photo a été prise dans des conditions différentes des images "
                   "d'entraînement (60 × 60 px, fond blanc bleuté, même appareil). Le modèle a été validé sur ces "
                   "conditions (macro-F1 0,952) ; sur une autre photo, sa fiabilité n'est pas mesurée.")
    st.caption(f"Les pourcentages sont les scores de confiance du réseau (softmax), pas des certitudes. Le repère « confiance "
               f"élevée » (≥ {pct(seuil)}) est une convention d'affichage réglable dans le panneau latéral, pas une "
               "validation scientifique.")

    t1, t2 = st.columns(2, gap="medium")
    h, w = a.originale.shape[:2]
    infos = [("Modèle", "EfficientNet-B0 (M3)"), ("Temps d'inférence", f"{fr(a.duree_ms, 1)} ms"),
             ("Image d'origine", f"{w} × {h} px · {a.format}"),
             ("Après prétraitement", f"{m.taille} × {m.taille} px · RGB normalisé"),
             ("Domaine", (gf.verdict(v)[1] if v else "Non vérifié") + (f" (indice {fr(ood['rapport'], 2)})" if ood and not ood.get("vide") else "")),
             ("Identifiant", f"<code>{c['cle']}</code>")]
    with t1:
        html('<div class="carte" style="height:100%"><h4>Informations techniques</h4><table class="metriques">' + "".join(
            f'<tr><td style="color:{ui.GRIS};width:46%">{x}</td><td><b>{y}</b></td></tr>' for x, y in infos) + "</table></div>")
    with t2:
        html(f'<div class="carte" style="height:100%"><h4>Contrôles qualité</h4>{ui.controles(inf.controles_qualite(a, m.taille))}</div>')

    ui.section("Ce que voit le modèle", "de l'image importée à l'explication")
    cases = [(inf.apercu(a.originale), f"<b>Image importée</b> · {w} × {h} px", ""),
             (inf.avec_contour(a.image, a.masque), f"<b>Entrée du modèle</b> · {m.taille} × {m.taille} px, contour de la fève", "")]
    if avec_carte and a.carte is not None:
        cases.append((inf.superposer_carte(a.image, a.carte, alpha=opacite),
                      f"<b>Grad-CAM</b> · régions qui contribuent le plus à « {inf.NOMS[k]} »", ""))
    html(ui.defilement(cases, largeur=220))
    if not (avec_carte and a.carte is not None):
        st.caption("Activez « Explication Grad-CAM » dans le panneau latéral pour voir la carte.")

    st.write("")
    b1, b2, b3 = st.columns(3)
    perf = etat.performances()
    f1_test = perf["global"]["macro_f1"] if perf else m.meta.get("macro_f1_test", float("nan"))
    b1.download_button("Fiche PDF", rapport.fiche_pdf(a, m, c["nom"], vraie, seuil, opacite, f1_test, gf.verdict(v)[1] if v else ""),
                       file_name=f"cacaoscan_{c['nom'].rsplit('.', 1)[0]}_{dt.datetime.now():%Y%m%d_%H%M}.pdf",
                       mime="application/pdf", type="primary", icon=":material/picture_as_pdf:", width="stretch")
    b2.button("Analyse visuelle", icon=":material/palette:", width="stretch",
              on_click=etat.aller, args=("Analyse des images",))
    b3.button("Nouvelle analyse", icon=":material/restart_alt:", width="stretch", on_click=nouvelle_analyse)


# ================================================================ plusieurs fèves
def plusieurs_feves():
    ex = etat.exemples()
    seuil, _, _ = etat.reglages()
    l1, l2 = st.columns([1.4, 1], gap="large")
    with l1:
        fichiers = st.file_uploader("Photos de fèves (JPG, JPEG ou PNG)", type=["jpg", "jpeg", "png"],
                                    accept_multiple_files=True, key="lot")
    with l2:
        html('<div class="carte" style="margin-top:1.7rem"><h4>Pas de photos sous la main ?</h4>'
             '<div class="sous">Simulez un lot avec des fèves du jeu de test : la vraie catégorie est connue, '
             "la justesse sur le lot est calculée.</div></div>")
        n_demo = st.select_slider("Taille du lot", [12, 24, 48, 96], value=24)
        if st.button(":material/casino: Simuler un lot", width="stretch"):
            st.session_state.lot_demo = [int(i) for i in ex.sample(n_demo).index]
    entrees = []
    if fichiers:
        st.session_state.pop("lot_demo", None)
        entrees = [(f.name, f.getvalue(), None) for f in fichiers]
    elif st.session_state.get("lot_demo"):
        entrees = [(ex.path[i].split("/")[-1], etat.octets_exemple(ex.path[i]), int(ex.label[i]))
                   for i in st.session_state.lot_demo]
    if not entrees:
        st.info("Importez plusieurs photos, ou simulez un lot : vous obtiendrez la répartition par catégorie, "
                "les fèves à vérifier et un tableau exportable.")
        return

    lignes, illisibles, vignettes = [], [], []
    barre = st.progress(0.0, text="Analyse des images…")
    for i, (nom, data, vraie) in enumerate(entrees):
        try:
            a = etat.analyser(data, False)
            v = etat.verifier(data)
            code, lib = gf.verdict(v)
            if v["n"] >= 2:
                code, lib = "multi", f"Plusieurs fèves ({v['n']})"
            vignettes.append(ui.image_b64(inf.agrandir(a.image, 160)))
            lignes.append({"Aperçu": ui.image_b64(inf.agrandir(a.image, 64)), "Fichier": nom,
                           "Catégorie prédite": inf.NOMS[a.classe] if code not in ("hors", "multi") else "—",
                           "Confiance": a.confiance,
                           "Statut": ("Hors domaine" if code == "hors" else lib if code == "multi" else
                                      "À vérifier" if (a.confiance < seuil or a.alertes or code == "eloignee") else "Confiance élevée"),
                           **({"Vraie catégorie": inf.NOMS[vraie], "Correct": "✓" if vraie == a.classe else "✗"}
                              if vraie is not None else {}),
                           **{f"P({n})": float(p) for n, p in zip(inf.NOMS, a.probas)},
                           "Inférence (ms)": round(a.duree_ms, 1), "Remarques": " ".join(a.alertes)})
        except ValueError:
            illisibles.append(nom)
        barre.progress((i + 1) / len(entrees), text=f"Analyse des images… {i + 1}/{len(entrees)}")
    barre.empty()
    if illisibles:
        st.error("Images ignorées (illisibles ou format non pris en charge) : " + ", ".join(illisibles))
    if not lignes:
        return

    df = pd.DataFrame(lignes)
    n = len(df)
    cs = st.columns(5)
    with cs[0]:
        ui.kpi(str(n), "fèves analysées")
    for c, nom in zip(cs[1:4], inf.NOMS):
        with c:
            k = int((df["Catégorie prédite"] == nom).sum())
            ui.kpi(str(k), nom, pct(k / n))
    with cs[4]:
        if "Correct" in df:
            ui.kpi(pct((df.Correct == "✓").mean(), 1), "justesse sur le lot",
                   f"{int((df.Statut == 'À vérifier').sum())} à vérifier")
        else:
            ui.kpi(str(int((df.Statut == "À vérifier").sum())), "à vérifier", f"confiance < {pct(seuil)}")

    ui.section("Aperçu du lot", "bordure : couleur de la catégorie prédite" + (" · ✗ : erreur" if "Correct" in df else ""))
    ui.apercu_lot([(vignettes[i], (f'{r["Catégorie prédite"].replace("Catégorie ", "Cat. ")} · {r["Confiance"] * 100:.0f} %'
                     if r["Catégorie prédite"] in inf.NOMS else r["Statut"]),
                    inf.COULEURS[inf.NOMS.index(r["Catégorie prédite"])] if r["Catégorie prédite"] in inf.NOMS else "#B9A898",
                    (r["Correct"] == "✓") if "Correct" in df else None) for i, (_, r) in enumerate(df.iterrows())])
    st.write("")
    g1, g2 = st.columns([1, 1.6], gap="large")
    with g1:
        rep = df["Catégorie prédite"].value_counts().reindex(inf.NOMS, fill_value=0).reset_index()
        rep.columns = ["Catégorie", "Nombre"]
        rep["Part"] = rep.Nombre / n
        donut = alt.Chart(rep).mark_arc(innerRadius=68, outerRadius=115, cornerRadius=4, padAngle=0.02).encode(
            theta="Nombre:Q",
            color=alt.Color("Catégorie:N", scale=alt.Scale(domain=inf.NOMS, range=inf.COULEURS),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Catégorie", "Nombre", alt.Tooltip("Part:Q", format=".0%")])
        st.altair_chart(donut.properties(height=280, title="Répartition prédite"), width="stretch")
    with g2:
        hist = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Confiance:Q", bin=alt.Bin(extent=[0.3, 1], step=0.05), title="Score de confiance",
                    axis=alt.Axis(format="%")),
            y=alt.Y("count():Q", title="Nombre de fèves"),
            color=alt.Color("Catégorie prédite:N", scale=alt.Scale(domain=inf.NOMS, range=inf.COULEURS), legend=None),
            tooltip=["Catégorie prédite", "count()"])
        regle = alt.Chart(pd.DataFrame({"s": [seuil]})).mark_rule(color=ui.ROUGE, strokeDash=[5, 4], size=2).encode(x="s:Q")
        st.altair_chart((hist + regle).properties(height=280, title="Distribution des scores (trait rouge : repère)"),
                        width="stretch")

    filtre = st.segmented_control("Afficher", ["Toutes", "À vérifier"] + (["Erreurs"] if "Correct" in df else []),
                                  default="Toutes", key="filtre_lot")
    vue = df if filtre in (None, "Toutes") else (df[df.Statut == "À vérifier"] if filtre == "À vérifier"
                                                 else df[df.Correct == "✗"])
    st.dataframe(vue, hide_index=True, width="stretch", height=min(42 + 66 * len(vue), 560), row_height=62,
                 column_config={
                     "Aperçu": st.column_config.ImageColumn("Aperçu", width="small"),
                     "Confiance": st.column_config.ProgressColumn("Confiance", format="percent", min_value=0, max_value=1),
                     **{f"P({c})": st.column_config.NumberColumn(f"P({c})", format="%.3f") for c in inf.NOMS}})
    st.download_button(":material/download: Télécharger les résultats (CSV)",
                       df.drop(columns="Aperçu").to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name="classification_lot_feves.csv", mime="text/csv")
