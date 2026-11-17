"""Chargement du dataset, index, regroupement des images d'une même fève et split train/test figé."""
import hashlib
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASSES, DATA, DATA_DIR, IMG_SIZE, MSE_GROUP, ROOT, SEED, SPLIT_CSV, TEST_SIZE, ZIP_PATH


def ensure_dataset():
    """Décompresse data/feve.zip -> data/feve/ si nécessaire."""
    if not DATA_DIR.exists():
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(DATA)


def _is_ok(p):
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False


def mse_matrix(X):
    """MSE pixel entre toutes les paires d'images (n, n)."""
    F = X.reshape(len(X), -1).astype(np.float32)
    n2 = (F ** 2).sum(1)
    M = (n2[:, None] + n2[None] - 2 * F @ F.T) / F.shape[1]
    np.fill_diagonal(M, np.inf)
    return M


def bean_groups(X=None, M=None, mse_max=MSE_GROUP):
    """Composantes connexes des paires quasi identiques -> identifiant de fève."""
    M = mse_matrix(X) if M is None else M
    i, j = np.where(np.triu(M < mse_max, 1))
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=M.shape)
    return connected_components(graph, directed=False)[1]


def build_index():
    """DataFrame : path, label, class, md5, ok (image lisible), groupe (fève)."""
    ensure_dataset()
    rows = []
    for i, c in enumerate(CLASSES):
        for p in sorted((DATA_DIR / c).glob("*.jpg")):
            rows.append({
                "path": p.relative_to(ROOT).as_posix(),
                "label": i,
                "class": c,
                "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                "ok": _is_ok(p),
            })
    df = pd.DataFrame(rows)
    X, _ = load_images(df[df.ok])
    df.loc[df.ok, "groupe"] = bean_groups(X)
    df["groupe"] = df["groupe"].astype("Int64")
    return df


def make_split(df, test_size=TEST_SIZE, seed=SEED):
    """Split 80/20 stratifié ; toutes les images d'une même fève restent dans la même partition."""
    df = df[df.ok].reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=round(1 / test_size), shuffle=True, random_state=seed)
    _, te = next(sgkf.split(df, df.label, groups=df.groupe))
    df["split"] = "train"
    df.loc[te, "split"] = "test"
    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLIT_CSV, index=False)
    return df


def get_split():
    """Split figé, partagé par toutes les expériences (ML, DL, ablation)."""
    ensure_dataset()
    return pd.read_csv(SPLIT_CSV) if SPLIT_CSV.exists() else make_split(build_index())


def load_images(df, size=IMG_SIZE):
    """-> X (n, size, size, 3) uint8 RGB, y (n,)"""
    X = np.stack([
        np.asarray(Image.open(ROOT / p).convert("RGB").resize((size, size)))
        for p in df.path
    ])
    return X, df.label.to_numpy()
