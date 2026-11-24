"""Identification des fèves photographiées plusieurs fois.

1. masque de la fève (fond clair et uniforme)
2. normalisation : centrage, échelle, orientation (grand axe), luminosité
3. candidats : k plus proches voisins (vignette normalisée, vignette brute, couleur)
4. vérification : NCC max sur décalage ±4 px
   - image normalisée : + rotation résiduelle ±10° et retournement 180°
   - image brute filtrée passe-haut (détails de surface, sans la silhouette)
5. groupes : blocs de paires ≥ seuil, puis à l'intérieur de chaque bloc regroupement hiérarchique
   complet (toutes les images d'un groupe se ressemblent deux à deux) + contraintes d'annotation
"""
import cv2
import numpy as np
import pandas as pd
from typing import cast

from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors

from .config import ANNOT_CSV, GROUPS_CSV

def _largest_filled(m) -> np.ndarray:
    """Plus grande composante connexe du masque, trous comblés."""
    lbl, k = cast(tuple, ndimage.label(m))
    lbl = np.asarray(lbl, dtype=np.int64)
    if k:
        m = lbl == (np.argmax(np.bincount(lbl.ravel())[1:]) + 1)
    return np.asarray(ndimage.binary_fill_holes(m), dtype=bool)


S = 64
R = 22.0
SHIFT = 4
ROTS = (-10, -5, 0, 5, 10)


def bean_masks(X):
    n = len(X)
    lab = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2LAB) for x in X]).astype(np.float32)
    masks = np.zeros(X.shape[:3], bool)
    for i in range(n):
        L = lab[i]
        border = np.concatenate([L[:3].reshape(-1, 3), L[-3:].reshape(-1, 3),
                                 L[:, :3].reshape(-1, 3), L[:, -3:].reshape(-1, 3)])
        d = np.linalg.norm(L - np.median(border, 0), axis=-1)
        d8 = ((d - d.min()) / (np.ptp(d) + 1e-6) * 255).astype(np.uint8)
        _, m = cv2.threshold(cv2.GaussianBlur(d8, (3, 3), 0), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masks[i] = _largest_filled(m)
    return masks, lab


def canonicalize(X, masks):
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X]).astype(np.float32)
    canon = np.zeros((len(X), S, S), np.float32)
    for i in range(len(X)):
        m = masks[i].astype(np.uint8)
        M = cv2.moments(m, True)
        if M['m00'] < 20:
            continue
        cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
        ang = 0.5 * np.degrees(np.arctan2(2 * M['mu11'], M['mu20'] - M['mu02']))
        A = cv2.getRotationMatrix2D((cx, cy), ang, R / np.sqrt(M['m00'] / np.pi))
        A[:, 2] += (S / 2 - cx, S / 2 - cy)
        v = gray[i][masks[i]]
        g = (gray[i] - v.mean()) / (v.std() + 1e-6)
        c = cv2.warpAffine(g, A, (S, S), flags=cv2.INTER_LINEAR)
        cm = cv2.warpAffine(m.astype(np.float32), A, (S, S), flags=cv2.INTER_LINEAR)
        canon[i] = c * (cm > 0.5)
    return canon, gray


def sharpness(gray):
    return np.log10([cv2.Laplacian(np.asarray(g, np.uint8), cv2.CV_64F).var() + 1 for g in gray])


def _hist_ab(lab, masks):
    out = []
    for L, m in zip(lab, masks):
        v = L[m] if m.any() else L.reshape(-1, 3)
        h, _, _ = np.histogram2d(v[:, 1], v[:, 2], bins=8, range=[[100, 180], [100, 180]])
        out.append((h / max(h.sum(), 1)).ravel())
    return np.stack(out)


def _thumb(a, k=16):
    t = np.stack([cv2.resize(x, (k, k), interpolation=cv2.INTER_AREA).ravel() for x in a]).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
    return t


def candidate_pairs(canon, gray, lab, masks, k=10):
    H = 2 * _hist_ab(lab, masks)
    c0 = np.hstack([_thumb(canon), H])
    c180 = np.hstack([_thumb(np.rot90(canon, 2, axes=(1, 2))), H])
    raw = _thumb(gray)
    neigh = [set() for _ in range(len(canon))]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(c0)
    for q in (c0, c180):
        for i, row in enumerate(nn.kneighbors(q, return_distance=False)):
            neigh[i].update(int(j) for j in row if j != i)
    for i, row in enumerate(NearestNeighbors(n_neighbors=k + 1).fit(raw).kneighbors(raw, return_distance=False)):
        neigh[i].update(int(j) for j in row if j != i)
    pairs = {(min(i, j), max(i, j)) for i, s in enumerate(neigh) for j in s}
    pairs = np.array(sorted(pairs))
    mutual = np.array([(j in neigh[i]) and (i in neigh[j]) for i, j in pairs])
    return pairs, mutual


def _variants(img, rots=ROTS, flips=(0, 2)):
    out = []
    for f in flips:
        b = np.ascontiguousarray(np.rot90(img, f))
        for r in rots:
            M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), r, 1.0)
            out.append(cv2.warpAffine(b, M, img.shape[::-1]))
    return out


def _ncc(a, variants, c=SHIFT):
    t = a[c:-c, c:-c]
    if t.std() < 1e-6:
        return 0.0
    return max(float(cv2.matchTemplate(v, t, cv2.TM_CCOEFF_NORMED).max()) for v in variants)


def details(gray, sigma=3):
    return np.stack([g - cv2.GaussianBlur(g, (0, 0), sigma) for g in gray])


def pair_scores(pairs, canon, gray):
    Vc = [_variants(c) for c in canon]
    hp = details(gray)
    ncc_c = np.array([_ncc(canon[i], Vc[j]) for i, j in pairs], np.float32)
    ncc_d = np.array([_ncc(hp[i], [hp[j]]) for i, j in pairs], np.float32)
    return ncc_c, ncc_d


def find_pairs(X, k=10):
    """-> DataFrame des paires candidates avec leurs scores, et tableaux utiles (masques, images normalisées, netteté)."""
    masks, lab = bean_masks(X)
    canon, gray = canonicalize(X, masks)
    pairs, mutual = candidate_pairs(canon, gray, lab, masks, k)
    ncc_c, ncc_d = pair_scores(pairs, canon, gray)
    P = pd.DataFrame({'i': pairs[:, 0], 'j': pairs[:, 1], 'ncc_norm': ncc_c, 'ncc_detail': ncc_d,
                      'mutuel': mutual})
    P['score'] = P[['ncc_norm', 'ncc_detail']].max(axis=1)
    return P, {'masks': masks, 'canon': canon, 'gray': gray, 'nettete': sharpness(gray)}


def build_groups(P, n, seuil, seuil_sur=0.95):
    """Arêtes : (score ≥ seuil et voisins mutuels) ou score ≥ seuil_sur."""
    E = P[((P.score >= seuil) & P.mutuel) | (P.score >= seuil_sur)]
    g = coo_matrix((np.ones(len(E)), (E.i, E.j)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def group_report(g, y):
    sz = np.bincount(g)
    multi = np.where(sz > 1)[0]
    mixed = [k for k in multi if len(set(y[g == k])) > 1]
    return {'fèves': len(sz), 'images regroupées': int((sz[g] > 1).sum()),
            'taille max': int(sz.max()), 'groupes mixtes': len(mixed)}, mixed


def redundant_blurry(df, g, nettete, ecart=0.3):
    """Clichés nettement plus flous que le cliché le plus net de leur fève (candidats à supprimer après examen)."""
    d = pd.DataFrame({'groupe': g, 'class': df['class'].values, 'nettete': nettete}, index=df.index)
    d['nettete_max'] = d.groupby('groupe').nettete.transform('max')
    d['taille'] = d.groupby('groupe').nettete.transform('size')
    out: pd.DataFrame = d.loc[(d.taille > 1) & (d.nettete_max - d.nettete >= ecart)]
    return out.sort_values(by=['groupe', 'nettete'])


def save_groups(df, g):
    pd.DataFrame({'path': df.path.values, 'groupe': g}).to_csv(GROUPS_CSV, index=False)


def save_annotations(P, meme_feve, differentes):
    a = pd.concat([P.loc[list(meme_feve), ['i', 'j']].assign(meme_feve=1),
                   P.loc[list(differentes), ['i', 'j']].assign(meme_feve=0)])
    a.rename_axis('paire').to_csv(ANNOT_CSV)
    return a


def load_annotations():
    return pd.read_csv(ANNOT_CSV, index_col='paire') if ANNOT_CSV.exists() else None


def build_groups_complete(P, n, seuil, annotations=None, canon=None, gray=None):
    """Groupes où toutes les images se ressemblent deux à deux (score ≥ seuil), sans effet de chaîne.
    Une paire absente des candidats est considérée comme différente, sauf si canon et gray sont fournis :
    son score est alors calculé (plus lent).
    annotations : DataFrame (i, j, meme_feve) — 1 force le regroupement, 0 l'interdit."""
    E = P[P.score >= seuil]
    comp = connected_components(coo_matrix((np.ones(len(E)), (E.i, E.j)), shape=(n, n)), directed=False)[1]
    known = {(int(i), int(j)): float(s) for i, j, s in zip(P.i, P.j, P.score)}
    if annotations is not None:
        for i, j, m in zip(annotations.i, annotations.j, annotations.meme_feve):
            known[(min(i, j), max(i, j))] = 1.0 if m else -1.0
    exact = canon is not None and gray is not None
    hp = details(gray) if exact else None
    labels = np.full(n, -1)
    nxt = 0
    for k in np.unique(comp):
        idx = np.where(comp == k)[0]
        if len(idx) == 1:
            labels[idx] = nxt
            nxt += 1
            continue
        V = {int(j): _variants(canon[j]) for j in idx} if exact and canon is not None else None
        S = np.eye(len(idx))
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = int(idx[a]), int(idx[b])
                s = known.get((i, j))
                if s is None:
                    if exact and V is not None and hp is not None and canon is not None:
                        s = max(_ncc(canon[i], V[j]), _ncc(hp[i], [hp[j]]))
                    else:
                        s = 0.0
                S[a, b] = S[b, a] = s
        D = np.clip(1 - S, 0, 2)
        np.fill_diagonal(D, 0)
        cl = fcluster(linkage(squareform(D, checks=False), 'complete'), t=1 - seuil + 1e-9, criterion='distance')
        labels[idx] = cl - 1 + nxt
        nxt += cl.max()
    return np.unique(labels, return_inverse=True)[1]
