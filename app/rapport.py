"""Fiche de classification au format PDF (ReportLab), générée en mémoire : rien n'est écrit sur le serveur."""
from __future__ import annotations

import datetime as dt
import io

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import inference as inf
from ui import fr, pct

CACAO = colors.HexColor("#5A2A10")
GRIS = colors.HexColor("#7A6A5E")
TRAIT = colors.HexColor("#EEE4D9")


def _img(arr, largeur_cm: float) -> RLImage:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    buf.seek(0)
    return RLImage(buf, width=largeur_cm * cm, height=largeur_cm * cm)


def _barre(p: float, couleur: str, largeur: float = 7 * cm) -> Table:
    plein = max(p * largeur, 0.5)
    t = Table([["", ""]], colWidths=[plein, largeur - plein + 0.01], rowHeights=[0.32 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), colors.HexColor(couleur)),
                           ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#F1E9E0"))]))
    return t


def fiche_pdf(a: inf.Analyse, m: inf.Modele, nom_fichier: str, vraie: int | None, seuil: float,
              opacite: float, f1_test: float, domaine: str = "") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.2 * cm,
                            bottomMargin=1.2 * cm, title="CacaoScan - fiche de classification", author="CacaoScan")
    ss = getSampleStyleSheet()
    titre = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, textColor=colors.white,
                           alignment=0, leading=24, spaceAfter=0)
    sous = ParagraphStyle("s", parent=ss["Normal"], textColor=colors.HexColor("#EADCCD"), fontSize=9.5)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, textColor=CACAO,
                        spaceBefore=9, spaceAfter=5)
    txt = ParagraphStyle("x", parent=ss["Normal"], fontSize=9.5, leading=13)
    petit = ParagraphStyle("p", parent=txt, fontSize=8, textColor=GRIS, leading=11)
    leg = ParagraphStyle("l", parent=petit, alignment=TA_CENTER)
    k = a.classe
    story = []

    # bandeau
    bandeau = Table([[Paragraph("CacaoScan · fiche de classification", titre)],
                     [Paragraph(f"{dt.datetime.now():%d/%m/%Y à %H:%M} · fichier : {nom_fichier}", sous)]],
                    colWidths=[doc.width])
    bandeau.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CACAO), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                                 ("TOPPADDING", (0, 0), (0, 0), 12), ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    story += [bandeau, Spacer(1, 12)]

    # résultat principal
    lab = ParagraphStyle("lab", parent=txt, fontSize=8, textColor=GRIS, leading=11)
    gros = ParagraphStyle("g", parent=txt, fontName="Helvetica-Bold", fontSize=20, leading=25)
    moyen = ParagraphStyle("m", parent=txt, fontName="Helvetica-Bold", fontSize=14, leading=19)
    libelle = "Confiance élevée" if a.confiance >= seuil else "Confiance modérée : résultat à vérifier"
    res = [[[Paragraph("CATÉGORIE PRÉDITE", lab), Paragraph(f'<font color="{inf.COULEURS[k]}">{inf.NOMS[k]}</font>', gros)],
            [Paragraph("SCORE DE CONFIANCE", lab), Paragraph(pct(a.confiance, 1), gros), Paragraph(libelle, petit)]]]
    if vraie is not None:
        res[0].append([Paragraph("VRAIE CATÉGORIE (TEST)", lab), Paragraph(inf.NOMS[vraie], moyen),
                       Paragraph("conforme" if vraie == k else "non conforme", petit)])
    t = Table(res, colWidths=[doc.width / len(res[0])] * len(res[0]))
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, TRAIT), ("INNERGRID", (0, 0), (-1, -1), 0.8, TRAIT),
                           ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t]

    # probabilités
    story.append(Paragraph("Scores de confiance du modèle", h2))
    lignes = [[Paragraph(f'<font color="{c}">■</font> {n}', txt), _barre(p, c), Paragraph(f"<b>{pct(p, 1)}</b>", txt)]
              for n, p, c in zip(inf.NOMS, a.probas, inf.COULEURS)]
    tp = Table(lignes, colWidths=[4 * cm, 7.4 * cm, 2.5 * cm])
    tp.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [tp, Paragraph("Ces scores sont les sorties softmax du réseau : ils traduisent sa confiance, pas une certitude.",
                            petit)]

    # images
    story.append(Paragraph("Images", h2))
    cases = [_img(inf.apercu(a.originale, 240), 4.1), _img(inf.avec_contour(a.image, a.masque), 4.1)]
    legs = [Paragraph("Image importée (carré central)", leg), Paragraph(f"Entrée du modèle ({m.taille} × {m.taille} px)", leg)]
    if a.carte is not None:
        cases.append(_img(inf.superposer_carte(a.image, a.carte, alpha=opacite), 4.1))
        legs.append(Paragraph("Grad-CAM : régions qui contribuent le plus à la prédiction", leg))
    ti = Table([cases, legs], colWidths=[doc.width / 3] * len(cases))
    ti.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(ti)

    # informations techniques et contrôles
    h, w = a.originale.shape[:2]
    infos = [["Modèle", "EfficientNet-B0 (M3), pré-entraîné ImageNet, réajusté sur les fèves"],
             ["Paramètres", f"{fr(m.meta['parametres'] / 1e6, 1)} millions · graine {m.meta.get('graine', '-')}"],
             ["Macro-F1 sur le test", f"{fr(f1_test)} (880 images de 308 fèves)"],
             ["Temps d'inférence", f"{fr(a.duree_ms, 1)} ms (réseau seul)"],
             ["Image d'origine", f"{w} × {h} px · format {a.format}"],
             ["Image après prétraitement", f"{m.taille} × {m.taille} px, RGB, normalisation ImageNet"]]
    if domaine:
        infos.append(["Vérification du domaine", domaine])
    story.append(Paragraph("Informations techniques", h2))
    tt = Table([[Paragraph(f"<b>{x}</b>", txt), Paragraph(y, txt)] for x, y in infos], colWidths=[4.6 * cm, doc.width - 4.6 * cm])
    tt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, TRAIT), ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(tt)
    story.append(Paragraph("Contrôles qualité", h2))
    for ok, titre_c, detail in inf.controles_qualite(a, m.taille):
        story.append(Paragraph(f'<font color="{"#2F7D4F" if ok else "#B26A00"}"><b>{"Conforme" if ok else "Attention"}</b></font>'
                               f" · <b>{titre_c}</b> : {detail}", txt))

    story += [Spacer(1, 8), Paragraph(
        "CacaoScan est un outil expérimental de classification sur les trois catégories du jeu de données. Il ne remplace "
        "ni une expertise professionnelle de la qualité du cacao, ni l'épreuve officielle à la coupe. Les catégories ne sont "
        "pas assimilées à des niveaux de fermentation. Grad-CAM localise les régions qui contribuent à la prédiction ; ce "
        "n'est pas une preuve du raisonnement interne du réseau.", petit), Spacer(1, 6),
        Paragraph("Projet 2 · Deep Learning · Master 2 DSIA · Université Félix Houphouët-Boigny · "
                  "ASSAMOI Amoin Armida Yassine et YAHIRI Boh Daniel", petit)]
    doc.build(story)
    return buf.getvalue()
