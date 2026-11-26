"""Partie III : modèles classiques (KNN, SVM, Random Forest, XGBoost), réglage par validation croisée
regroupée par fève, évaluation par image et par fève (vote des clichés)."""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ALGOS = ["KNN", "SVM", "Random Forest", "XGBoost"]


def make_model(algo, seed=42):
    """Pipeline et espace de recherche des hyperparamètres."""
    if algo == "KNN":
        pipe = Pipeline([("std", StandardScaler()), ("pca", PCA(random_state=seed)), ("clf", KNeighborsClassifier())])
        space = {"pca__n_components": [10, 20, 40, 0.90, 0.95],
                 "clf__n_neighbors": randint(3, 40), "clf__weights": ["uniform", "distance"]}
    elif algo == "SVM":
        pipe = Pipeline([("std", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=seed))])
        space = {"clf__C": loguniform(0.1, 100), "clf__gamma": loguniform(1e-4, 1e-1)}
    elif algo == "Random Forest":
        pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=seed))])
        space = {"clf__max_features": ["sqrt", "log2", 0.05], "clf__max_depth": [None, 10, 20],
                 "clf__min_samples_leaf": [1, 2, 5]}
    elif algo == "XGBoost":
        pipe = Pipeline([("clf", XGBClassifier(n_estimators=150, tree_method="hist", max_bin=64, n_jobs=-1,
                                               random_state=seed, verbosity=0))])
        space = {"clf__learning_rate": loguniform(0.05, 0.3), "clf__max_depth": randint(2, 6),
                 "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.2, 0.6),
                 "clf__min_child_weight": randint(1, 6)}
    else:
        raise ValueError(algo)
    return pipe, space


def fit_params(algo, y):
    """XGBoost n'a pas d'option 'balanced' : les classes sont pondérées par image."""
    return {"clf__sample_weight": compute_sample_weight("balanced", y)} if algo == "XGBoost" else {}


def search(algo, X, y, groups, n_iter=6, n_splits=3, seed=42):
    """Recherche aléatoire des hyperparamètres, validation croisée regroupée par fève, macro-F1."""
    pipe, space = make_model(algo, seed)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rs = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="f1_macro", cv=cv, random_state=seed,
                            n_jobs=1 if algo in ("Random Forest", "XGBoost") else -1, refit=False)
    rs.fit(X, y, groups=groups, **fit_params(algo, y))
    i = rs.best_index_
    scores = np.array([rs.cv_results_[f"split{k}_test_score"][i] for k in range(n_splits)])
    return rs.best_params_, scores


def fit_best(algo, params, X, y, seed=42):
    pipe, _ = make_model(algo, seed)
    if algo == "SVM":
        pipe.set_params(clf__probability=True)
    pipe.set_params(**params)
    return pipe.fit(X, y, **fit_params(algo, y))


def run_experiment(F, y, groups, configs, path, n_iter=6, seed=42):
    """Exécute les configurations absentes du fichier de résultats (reprise possible après coupure)."""
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["algo", "rep", "kind"])
    key = set(zip(done.algo, done.rep, done["kind"]))
    for algo, rep, kind, cols in configs:
        if (algo, rep, kind) in key:
            continue
        t0 = time.time()
        params, s = search(algo, F[cols].to_numpy(np.float32), y, groups, n_iter=n_iter, seed=seed)
        row = dict(algo=algo, rep=rep, kind=kind, n_feat=len(cols), f1_cv=s.mean(), f1_cv_std=s.std(),
                   params=json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}),
                   duree_s=round(time.time() - t0))
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"{algo:14s} {rep:4s} {kind:9s} macro-F1 = {s.mean():.3f} ± {s.std():.3f}  ({row['duree_s']} s)")
    return done


def bean_vote(proba, groups):
    """Moyenne des probabilités des clichés d'une même fève -> une prédiction par fève."""
    P = pd.DataFrame(proba).groupby(np.asarray(groups)).mean()
    return P.index.to_numpy(), P.to_numpy()
