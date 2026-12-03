"""Pré-calcule les performances du modèle final sur l'ensemble de test, pour la page « Performances ».

À relancer uniquement si models/modele_final.pt change :  python app/precalcul.py
Sortie : app/assets/performances.json (lu par l'application, aucun calcul au démarrage).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference as inf  # noqa: E402

TAB = inf.ROOT / "results" / "tables"
SORTIE = Path(__file__).resolve().parent / "assets" / "performances.json"


def comparaison() -> list[dict]:
    """Macro-F1 sur le même ensemble de test (880 images) pour chaque famille de modèles."""
    lignes = []
    ml = pd.read_csv(TAB / "04_test.csv")
    for _, r in ml[ml.niveau == "image"].iterrows():
        lignes.append({"modele": r.algorithme, "famille": "Apprentissage classique",
                       "f1": float(r["macro-F1"]), "ecart": None})
    ab = pd.read_csv(TAB / "06_test.csv")
    noms = {"A1": "A1 · CNN de base", "A2": "A2 · + espaces de couleur", "A3": "A3 · multi-échelle",
            "A4": "A4 · siamois", "A5": "A5 · + ANFIS", "A6": "A6 · Transformer + siamois",
            "A7": "A7 · CNN-Transformer-ANFIS"}
    for v, g in ab.groupby("variante"):
        lignes.append({"modele": noms[v], "famille": "CNN entraîné de zéro (3 graines)",
                       "f1": float(g["macro-F1"].mean()), "ecart": float(g["macro-F1"].std())})
    lignes.append({"modele": "M3 · EfficientNet-B0", "famille": "Apprentissage par transfert (3 graines)",
                   "f1": 0.959, "ecart": 0.008})  # chapitre 4, tableau 4.3
    return lignes


def main():
    m = inf.charger_modele()
    ex = inf.exemples_test()
    probas = np.stack([inf.predire(m, inf.au_format_modele(inf.lire_image(inf.lire_exemple(p)), m.taille))
                       for p in ex.path])
    y, pred = ex.label.to_numpy(), probas.argmax(1)

    p, r, f, n = precision_recall_fscore_support(y, pred)
    roc = []
    for k in range(3):
        fpr, tpr, _ = roc_curve(y == k, probas[:, k])
        roc.append({"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist(),
                    "auc": float(roc_auc_score(y == k, probas[:, k]))})

    # vote par fève (moyenne des probabilités des clichés d'une même fève)
    feves = pd.DataFrame(probas).assign(groupe=ex.groupe, y=y).groupby("groupe").mean()
    yf, pf = feves.y.round().astype(int), feves[[0, 1, 2]].to_numpy().argmax(1)

    erreurs = [{"path": ex.path[i], "vraie": int(y[i]), "predite": int(pred[i]),
                "probas": probas[i].round(4).tolist()}
               for i in np.where(pred != y)[0]]
    erreurs.sort(key=lambda e: -max(e["probas"]))

    out = {
        "n_images": int(len(y)), "n_feves": int(ex.groupe.nunique()),
        "global": {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                   "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred),
                   "auc": float(roc_auc_score(y, probas, multi_class="ovr", average="macro")),
                   "macro_f1_feve": f1_score(yf, pf, average="macro"), "accuracy_feve": accuracy_score(yf, pf)},
        "par_classe": [{"precision": float(p[k]), "rappel": float(r[k]), "f1": float(f[k]), "effectif": int(n[k])}
                       for k in range(3)],
        "confusion": confusion_matrix(y, pred).tolist(),
        "roc": roc,
        "confiance": {"correctes": probas.max(1)[pred == y].round(4).tolist(),
                      "erreurs": probas.max(1)[pred != y].round(4).tolist()},
        "erreurs": erreurs,
        "comparaison": comparaison(),
        "repartition_test": np.bincount(y).tolist(),
    }
    SORTIE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    g = out["global"]
    print(f"macro-F1 {g['macro_f1']:.4f} · accuracy {g['accuracy']:.4f} · {len(erreurs)} erreurs -> {SORTIE}")




def precalculer_hors_domaine():
    """Statistiques du détecteur hors domaine (assets/ood.npz), à partir des images d'entraînement."""
    import pandas as pd
    import garde_fous as gf
    m = inf.charger_modele()
    s = pd.read_csv(inf.SPLIT_CSV)
    charge = lambda df: [inf.au_format_modele(inf.lire_image(inf.lire_exemple(p)), m.taille) for p in df.path]
    tr, te = s[s.split == "train"], s[s.split == "test"]
    st = gf.calibrer(m, charge(tr), charge(te), te.label.to_numpy(), tr.label.to_numpy())
    np.savez_compressed(gf.STATS_OOD, **{k: v for k, v in st.items() if k != "rejet_test"})
    print(f"seuils : Mahalanobis {st['seuil_maha']:.2f}, kNN {st['seuil_knn']:.4f} ; "
          f"fèves de test rejetées : {st['rejet_test'] * 100:.2f} %")


if __name__ == "__main__":
    main()
    precalculer_hors_domaine()
