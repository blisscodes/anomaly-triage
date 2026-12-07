"""Stage 5 templates (queue metrics + baselines). Implement each function, then run: python check.py"""
import numpy as np
import pandas as pd

from provided import AMT_COL, N_BOOT, N_LEVELS, SEED


def rank_in_day(scores, days):
    # CONCEPT: the queue is built per day: rank 1 = most unusual transaction of that day.
    return scores.groupby(days).rank(method="first", ascending=False).astype(int)


def per_day_metrics(scores, y, days, n_levels=N_LEVELS):
    # CONCEPT: book RMSE -> per-day queue metrics. y is used here for evaluation only.
    frame = pd.DataFrame({"s": np.asarray(scores), "y": np.asarray(y), "d": np.asarray(days)})  # use np.asarray on scores, y, days so a Series or a list both work.
    rows = {}
    for d, g in frame.groupby("d", sort=True) :
        ys = g["y"].to_numpy()[np.argsort(-g["s"].to_numpy(), kind="stable")]                   # HINT: group by day; order y by descending score (stable argsort of -score); 
        n_pos = int(ys.sum())                                                                   # n_pos = sum(y)
        row = {"n_txn": len(ys), "n_pos": n_pos}                                    
        for n in n_levels:
            hits = int(ys[:n].sum())                                                
            row[f"p_at_{n}"] = hits / n                                                         # p_at_N = hits in top N / N; 
            row[f"recall_at_{n}"] = hits / n_pos if n_pos else np.nan                           # recall_at_N = hits / n_pos (NaN if n_pos == 0)
        pos_rank = np.flatnonzero(ys) + 1
        row["ap"] = float(np.mean(np.arange(1, n_pos + 1) / pos_rank)) if n_pos else np.nan     # ap (day PR-AUC) = mean over positives of (k-th positive's count / its rank); NaN if n_pos == 0.
        rows[d] = row

    # EXPECTED: DataFrame indexed by day (name "day"); columns n_txn, n_pos, p_at_<N>, recall_at_<N> per N, ap.
    #           Ex: scores [5,4,3,2,1], y [1,0,1,0,0], N=2 -> p 0.5, recall 0.5, ap 0.8333.
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("day")


def summarize_metrics(per_day, n_levels=N_LEVELS):
    # CONCEPT: decision 2026-12-01: mean over days with >= 1 positive; report the no-positive share beside it.

    has = per_day[per_day["n_pos"] > 0]                                                 # has = per_day[n_pos > 0]
    base = (has["n_pos"] / has["n_txn"]).mean()                                         # base = mean(n_pos / n_txn) over has-days
    share = float((per_day["n_pos"] == 0).mean())
    rows = {}
    for n in n_levels:
        p = float(has[f"p_at_{n}"].mean())
        rows[n] = {"p_at_n": p, "recall_at_n": float(has[f"recall_at_{n}"].mean()),     
                    "lift": p / base, "pr_auc": float(has["ap"].mean()),                # lift = mean P@N / base. pr_auc = mean ap. share_days_no_pos over ALL days.
                    "share_days_no_pos": share, "n_days_used": len(has)}
    # EXPECTED: DataFrame indexed by n (name "n"); columns p_at_n, recall_at_n, lift, pr_auc,
    #           share_days_no_pos, n_days_used.
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("n")


def bootstrap_days(per_day, column, n_boot=N_BOOT, seed=SEED):
    # CONCEPT: replaces the book's cross-validation std: the spread comes from days, not random folds.
    v = per_day.loc[per_day["n_pos"] > 0, column].to_numpy()
    means = np.random.default_rng(seed).choice(v, size=(n_boot, len(v))).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

def amount_baseline(X):
    # CONCEPT: baseline 1: rank by amount. Same metrics, same rules as the model.
    return X[AMT_COL].copy()


def random_baseline(index, seed=SEED):
    # CONCEPT: baseline 2: random scores. Lift should sit near 1.
    return pd.Series(np.random.default_rng(seed).random(len(index)), index=index)