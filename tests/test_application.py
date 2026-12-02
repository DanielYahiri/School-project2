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
