"""Stage 3 templates. Implement each function, then run: python check.py"""
import numpy as np
import pandas as pd

from provided import AMT_COL, CARD_COL, FEATURE_COLS, LABEL_COL, TS_COL


def explore_sample(df, frac, seed):
    # CONCEPT: book "sample an exploration set" when the train set is large. Plots only; day stats use full train.
    return df.sample(frac=frac, random_state=seed).sort_index()


def haversine_km(lat1, lon1, lat2, lon2):
    # CONCEPT: replaces the book's geographic scatter. Distance home -> merchant, so no home map is drawn.
    # HINT: radians; a = sin^2(dlat/2) + cos(lat1) cos(lat2) sin^2(dlon/2); d = 2 R arcsin(sqrt(a)); R = 6371.0088 km.
    # HINT: vectorised (numpy ufuncs only); clip a to [0, 1].
    # EXPECTED: same shape as the inputs, km, never negative; (0,0)->(0,1) is about 111.2 km.

    R = 6371.0088  # Earth radius in km
    lat1, lon1, lat2, lon2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    a = np.clip(a, 0, 1)
    d = 2 * R * np.arcsin(np.sqrt(a))

    return d


def corr_table(df, cols, method="pearson"):
    # CONCEPT: book "Look for Correlations", but label-free: is_fraud is evaluation only.
    if LABEL_COL in cols:
        raise ValueError("label is evaluation only: not allowed in label-free correlations")
    else:
        return df[cols].corr(method=method) 

def add_features(df):
    # CONCEPT: book "Experiment with Attribute Combinations": ratios beat raw totals. Frame must be time-sorted.

    df = df.copy()
    df["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    df["log_amt"] = np.log1p(df[AMT_COL])
    df["hour"] = df[TS_COL].dt.hour
    df["dow"] = df[TS_COL].dt.dayofweek
    group = df.groupby(CARD_COL)[AMT_COL]
    past_n = group.cumcount()
    past_mean = (group.cumsum() - df[AMT_COL]) / past_n.where(past_n > 0)
    df["amt_vs_card_mean"] = (df[AMT_COL] / past_mean).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    return df


def split_xy(df):
    # CONCEPT: book "separate predictors and labels"; here the label is kept aside for evaluation only.
    # HINT: X = df[FEATURE_COLS], y = df[LABEL_COL]; raise KeyError naming missing feature columns.
    # EXPECTED: (X, y); same index; X has exactly FEATURE_COLS, no label, no lat/long, no IDs, no timestamp.

    missing_cols = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing feature columns: {missing_cols}")
    return df[FEATURE_COLS], df[LABEL_COL]