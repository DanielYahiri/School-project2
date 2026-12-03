"""Tests de l'application CacaoScan (Partie VIII).

Lancement, depuis la racine du dépôt :  python -m pytest tests -v
Le premier test compare l'application au pipeline d'évaluation des notebooks (src.data + src.dl) : c'est la garantie
que l'application reproduit fidèlement le modèle validé dans le mémoire.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import inference as inf  # noqa: E402
from src import dl  # noqa: E402
from src.data import load_images  # noqa: E402


@pytest.fixture(scope="module")
def m():
    return inf.charger_modele()


@pytest.fixture(scope="module")
def test_set():
    return inf.exemples_test()


def octets(img: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt)
    return buf.getvalue()


# ---------------------------------------------------------------- 1. modèle
def test_modele_charge(m):
    assert m.meta["corps"] == "efficientnet" and m.meta["tete"] == "linear"
    assert m.espaces == ("RGB",) and m.taille == 60
    assert list(m.meta["classes"]) == ["category 1", "category 2", "category 3"]
    assert not m.net.training, "le modèle doit être en mode évaluation"
    assert all(not p.requires_grad or p.grad is None for p in m.net.parameters())


# ---------------------------------------------------------------- 2. fidélité au pipeline d'évaluation
def test_meme_pretraitement_que_l_entrainement(m, test_set):
    """Image redimensionnée par l'application = image chargée par src.data.load_images (notebooks)."""
    ech = test_set.sample(40, random_state=0)
    X_ref, _ = load_images(ech.assign(path=ech.path))
    for x_ref, p in zip(X_ref, ech.path):
        x_app = inf.au_format_modele(inf.lire_image(inf.lire_exemple(p)), m.taille)
        assert np.array_equal(x_app, x_ref)


def test_memes_probabilites_que_le_notebook(m, test_set):
    """Probabilités de l'application = probabilités de src.dl.predict, image par image, sur tout le test."""
    X, y = load_images(test_set)
    ds = dl.BeanDataset(X, y, test_set.groupe, spaces=m.espaces, stats=(m.stats[0], m.stats[1]))
    p_ref = dl.predict(m.net, DataLoader(ds, batch_size=128))
    p_app = np.stack([inf.predire(m, x) for x in X])
    assert np.abs(p_app - p_ref).max() < 1e-4
    assert (p_app.argmax(1) == p_ref.argmax(1)).all()
    f1 = f1_score(y, p_app.argmax(1), average="macro")
    assert abs(f1 - m.meta["macro_f1_test"]) < 1e-3, f"macro-F1 {f1:.4f} au lieu de {m.meta['macro_f1_test']:.4f}"


def test_probabilites_associees_aux_classes(m, test_set):
    for k in range(3):
        p = test_set[test_set.label == k].path.iloc[0]
        a = inf.analyser(m, inf.lire_exemple(p), avec_carte=False)
        assert a.probas.shape == (3,) and abs(a.probas.sum() - 1) < 1e-5
        assert inf.NOMS[a.classe] == f"Catégorie {a.classe + 1}"


def test_poids_inchanges_apres_grad_cam(m, test_set):
    avant = {k: v.clone() for k, v in m.net.state_dict().items()}
    inf.analyser(m, inf.lire_exemple(test_set.path.iloc[0]), avec_carte=True)
    assert all(torch.equal(avant[k], v) for k, v in m.net.state_dict().items())


# ---------------------------------------------------------------- 3. formats et images invalides
def test_jpg_et_png_donnent_le_meme_resultat(m, test_set):
    img = inf.lire_image(inf.lire_exemple(test_set.path.iloc[3]))
    a_png = inf.analyser(m, octets(img, "PNG"), False)
    assert a_png.format == "PNG" and a_png.classe == inf.analyser(m, octets(img, "JPEG"), False).classe


def test_png_transparent_et_grande_image(m):
    rgba = np.zeros((300, 500, 4), np.uint8)
    rgba[100:200, 200:300] = (120, 60, 40, 255)
    a = inf.analyser(m, octets(rgba, "PNG"), True)
    assert a.image.shape == (60, 60, 3) and a.carte.shape == (60, 60)
    assert any("rectangulaire" in i for i in a.infos)


@pytest.mark.parametrize("data, motif", [
    (b"ceci n'est pas une image", "illisible"),
    (octets(np.zeros((60, 60, 3), np.uint8), "GIF"), "non pris en charge"),
    (octets(np.zeros((8, 8, 3), np.uint8), "PNG"), "trop petite"),
])
def test_images_invalides_refusees(m, data, motif):
    with pytest.raises(ValueError, match=motif):
        inf.analyser(m, data)


# ---------------------------------------------------------------- 4. exports
def test_fiche_pdf(m, test_set):
    import rapport
    a = inf.analyser(m, inf.lire_exemple(test_set.path.iloc[0]), True)
    pdf = rapport.fiche_pdf(a, m, "feve.jpg", 0, 0.7, 0.45, 0.952)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 10_000


def test_historique_ne_melange_pas_les_images(test_set):
    import etat
    d1, d2 = inf.lire_exemple(test_set.path.iloc[0]), inf.lire_exemple(test_set.path.iloc[1])
    assert etat.cle(d1) == etat.cle(d1) and etat.cle(d1) != etat.cle(d2)


# ---------------------------------------------------------------- 5. garde-fous (avant la prédiction)
import cv2  # noqa: E402

import garde_fous as gf  # noqa: E402
from src.preprocess import bean_mask  # noqa: E402


@pytest.fixture(scope="module")
def detecteur(m):
    return gf.DetecteurHorsDomaine(m)


def photo_plusieurs_feves(test_set, n, graine=3):
    """Fèves de test collées sur un fond clair et uni, comme une photo de plusieurs fèves sur une feuille."""
    rng = np.random.default_rng(graine)
    fond = inf.couleur_fond_rgb().astype(int)
    toile = np.clip(fond + rng.normal(0, 3, (480, 720, 3)), 0, 255).astype(np.uint8)
    for (x, y), i in zip([(60, 60), (400, 80), (150, 260), (480, 280)][:n], rng.choice(len(test_set), n, replace=False)):
        im = cv2.resize(inf.lire_image(inf.lire_exemple(test_set.path[i])), (160, 160), interpolation=cv2.INTER_CUBIC)
        mk = cv2.resize(bean_mask(cv2.resize(im, (60, 60))).astype(np.uint8), (160, 160)) > 0
        toile[y:y + 160, x:x + 160][mk] = im[mk]
    return toile


def test_une_feve_de_test_n_est_jamais_vue_comme_plusieurs(test_set):
    n = [gf.detecter_feves(inf.lire_image(inf.lire_exemple(p))).n for p in test_set.path]
    assert max(n) <= 1


@pytest.mark.parametrize("n", [2, 3, 4])
def test_plusieurs_feves_detectees_et_decoupees(test_set, n):
    img = photo_plusieurs_feves(test_set, n)
    d = gf.detecter_feves(img)
    assert d.fond_uni and d.n == n
    for b in d.boites:
        c = gf.decouper(img, b)
        assert c.shape[0] == c.shape[1] and c.shape[2] == 3


def test_feves_de_test_rarement_rejetees(m, test_set, detecteur):
    X, _ = load_images(test_set)
    F = np.concatenate([detecteur.caracteristiques(list(X[i:i + 128])) for i in range(0, len(X), 128)])
    maha, knn = detecteur.scores(F)
    rapport = np.maximum(maha / detecteur.seuil_maha, knn / detecteur.seuil_knn)
    assert (rapport > 1).mean() <= 0.015                       # ≈ 1 % signalées « éloignées »
    assert (rapport > gf.SEUIL_HORS_DOMAINE).mean() == 0        # aucune fève de test déclarée hors domaine


def test_images_sans_feve_rejetees(m, detecteur):
    from PIL import Image as Im
    banniere = np.asarray(Im.open(ROOT / "app" / "assets" / "banniere.jpg").convert("RGB"))
    ecran_bruit = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    for img in (banniere, ecran_bruit):
        e = detecteur.evaluer(inf.au_format_modele(img, m.taille))
        assert gf.niveau(e)[0] == "hors"
    assert gf.image_uniforme(np.full((300, 300, 3), 240, np.uint8))


def test_les_feves_de_test_ressemblent_a_une_feve(test_set):
    assert all(gf.ressemble_a_une_feve(gf.objet_principal(inf.lire_image(inf.lire_exemple(p)))) for p in test_set.path)


@pytest.mark.parametrize("fond, encre", [((20, 20, 25), (230, 230, 230)), ((250, 250, 250), (20, 20, 20))])
def test_capture_de_texte_refusee(m, detecteur, fond, encre):
    """Une capture d'écran de texte (fond sombre ou clair) ne reçoit jamais de catégorie."""
    from PIL import Image as Im, ImageDraw, ImageFont
    im = Im.new("RGB", (1080, 2392), fond)
    d = ImageDraw.Draw(im)
    police = ImageFont.load_default(size=34)
    for y in range(80, 2300, 60):
        d.text((40, y), "7 Cependant, nous avons ce trésor dans des vases", fill=encre, font=police)
    img = np.asarray(im)
    e = detecteur.evaluer(inf.au_format_modele(img, m.taille))
    assert gf.niveau(e, gf.objet_principal(img))[0] == "hors"
