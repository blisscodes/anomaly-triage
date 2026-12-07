"""Stage 5 templates (unsupervised scorers, higher = more unusual; grid search). Implement each, then: python check.py"""
import itertools

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from metrics import per_day_metrics, summarize_metrics
from provided import IF_PARAMS, N_ALERTS, SEED, TUNE_METRIC


def select_inputs(Z, drop=()):
    # CONCEPT: stage 4 carry-forward: scaled amt == log_amt under log1p. Option to drop the duplicate.
    return Z.drop(columns=list(drop))

def fit_iforest(Z, seed=SEED, n_estimators=IF_PARAMS["n_estimators"], max_samples=IF_PARAMS["max_samples"]):
    # CONCEPT: book "ensembles": many random trees; unusual rows are isolated in few splits. Fit on train only, no labels.
    return IsolationForest(n_estimators=n_estimators, max_samples=max_samples, random_state=seed, n_jobs=-1).fit(Z)


def score_iforest(model, Z):
    # HINT: model.score_samples is higher = more normal; flip the sign.
    return pd.Series(-model.score_samples(Z), index=Z.index)

def fit_mahalanobis(Z, ridge=1e-3):
    # CONCEPT: distance from the train mean, in units of the train covariance. Per-feature parts give reasons later.
    cov = np.cov(Z.to_numpy(), rowvar=False) + ridge * np.eye(Z.shape[1])
    precision = np.linalg.inv(cov)
    return {"mean": Z.mean().to_numpy(), "precision": precision}


def score_mahalanobis(model, Z):
    # HINT: d = Z - mean; squared distance per row = einsum("ij,jk,ik->i", d, precision, d).
    return pd.Series(np.einsum("ij,jk,ik->i", Z.to_numpy() - model["mean"], model["precision"], Z.to_numpy() - model["mean"]), index=Z.index)


def fit_pca(Z, n_components=5, seed=SEED):
    # CONCEPT: normal rows are well described by a few directions; the leftover is the anomaly signal.
    return PCA(n_components=n_components, random_state=seed).fit(Z.to_numpy())

def score_pca(model, Z):
    # HINT: reconstruct = model.inverse_transform(model.transform(a)); score = sum of squared residual per row.
    return pd.Series(np.sum((Z.to_numpy() - model.inverse_transform(model.transform(Z.to_numpy())))**2, axis=1), index=Z.index)


def grid_search(fit, score, grid, Z_tr, Z_va, y_va, days_va, n=N_ALERTS, metric=TUNE_METRIC):
    # CONCEPT: book GridSearchCV, but scored on the validation window (no k-fold). Test is never passed in.
    # HINT: itertools.product over grid.values(); params = dict(zip(grid, combo)); model = fit(Z_tr, **params).
    # HINT: per_day_metrics(score(model, Z_va), y_va, days_va, (n,)) -> summarize_metrics(..., (n,)).loc[n].
    # EXPECTED: DataFrame, one row per combo: the grid keys + p_at_n, recall_at_n, lift, pr_auc; sorted by metric desc.
    rows = []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo))
        model = fit(Z_tr, **params)
        scores = score(model, Z_va)
        per_day = per_day_metrics(scores, y_va, days_va, (n,))
        summary = summarize_metrics(per_day, (n,)).loc[n]
        row = {**params, **summary.to_dict()}
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by=metric, ascending=False).reset_index(drop=True)