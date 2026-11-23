"""Métriques (macro), séparabilité des classes, matrices de confusion, ROC multiclasse."""
import numpy as np


def bhattacharyya_gauss(A, B, eps=1e-6):
    """Distance de Bhattacharyya entre deux classes, chacune modélisée par une loi normale multivariée."""
    A = np.atleast_2d(A.T).T
    B = np.atleast_2d(B.T).T
    m = A.mean(0) - B.mean(0)
    S1 = np.atleast_2d(np.cov(A, rowvar=False)) + eps * np.eye(A.shape[1])
    S2 = np.atleast_2d(np.cov(B, rowvar=False)) + eps * np.eye(A.shape[1])
    S = (S1 + S2) / 2
    _, ld = np.linalg.slogdet(S)
    _, l1 = np.linalg.slogdet(S1)
    _, l2 = np.linalg.slogdet(S2)
    return m @ np.linalg.solve(S, m) / 8 + 0.5 * (ld - 0.5 * (l1 + l2))


def jeffries_matusita(A, B):
    """Distance de Jeffries-Matusita, dans [0, 2] : 0 = classes confondues, 2 = parfaitement séparées."""
    return 2 * (1 - np.exp(-bhattacharyya_gauss(A, B)))
