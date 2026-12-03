"""One check per function. Run: python check.py  |  python check.py --solution"""
import importlib
import sys

import numpy as np
import pandas as pd

from provided import (DAY_COL, FEATURE_COLS, GAP_DAYS, LABEL_COL, SEED, TS_COL, make_toy_geo, make_toy_transactions)

D = importlib.import_module("solutions.data_solution" if "--solution" in sys.argv else "data")
# No model numbers this stage, so no tolerance bands; exact counts and small float tolerances only.

F = importlib.import_module("solutions.features_solution" if "--solution" in sys.argv else "features")


def check_quick_look():
    df = make_toy_transactions(seed=SEED)
    r = D.quick_look(df)
    assert r["n_rows"] == len(df) and r["n_days"] == 60 and r["n_cols"] == df.shape[1]
    assert r["date_min"] == df[DAY_COL].min() and r["date_max"] == df[DAY_COL].max()
    assert r["nulls"] == {"category": 5}, r["nulls"]
    assert r["n_cards"] == df["card_id"].nunique()


def check_daily_counts():
    df = make_toy_transactions(seed=SEED)
    a = D.daily_counts(df)
    assert list(a.columns) == ["n_txn"] and a["n_txn"].sum() == len(df) and len(a) == 60
    b = D.daily_counts(df, LABEL_COL)
    assert b["n_pos"].sum() == df[LABEL_COL].sum()
    gone = df[df[DAY_COL] != df[DAY_COL].min()]
    assert len(D.daily_counts(gone)) == 59


def check_time_split():
    df = make_toy_transactions(seed=SEED)
    tr, va, te = D.time_split(df, (0.6, 0.2, 0.2), 7)
    assert not (set(tr.index) & set(va.index)) and not (set(va.index) & set(te.index))
    assert not (set(tr.index) & set(te.index))
    assert tr[DAY_COL].max() < va[DAY_COL].min() and va[DAY_COL].max() < te[DAY_COL].min()
    assert 27 <= tr[DAY_COL].nunique() <= 29, tr[DAY_COL].nunique()   # 0.6 * 46 usable days
    assert 8 <= va[DAY_COL].nunique() <= 10, va[DAY_COL].nunique()    # 0.2 * 46
    assert len(tr) + len(va) + len(te) < len(df)                      # gap days dropped


def check_assert_windows():
    df = make_toy_transactions(seed=SEED)
    tr, va, te = D.time_split(df, (0.6, 0.2, 0.2), 7)
    g = D.assert_windows(tr, va, te, 7)
    assert g["gap_train_val"] >= 7 and g["gap_val_test"] >= 7
    for bad in ((va, tr, te), ):                                       # out of order
        try:
            D.assert_windows(*bad, 7)
        except AssertionError:
            pass
        else:
            raise AssertionError("order violation not caught")
    s_tr, s_va, s_te = D.time_split(df, (0.6, 0.2, 0.2), 2)
    try:
        D.assert_windows(s_tr, s_va, s_te, 7)
    except AssertionError:
        pass
    else:
        raise AssertionError("short gap not caught")


def check_window_summary():
    df = make_toy_transactions(seed=SEED)
    tr, va, te = D.time_split(df, (0.6, 0.2, 0.2), 7)
    s = D.window_summary(tr, va, te)
    assert list(s.index) == ["train", "val", "test"]
    assert s.loc["train", "n_rows"] == len(tr) and s.loc["test", "n_rows"] == len(te)
    assert abs(s.loc["train", "base_rate"] - tr[LABEL_COL].mean()) < 1e-9
    assert abs(s.loc["val", "pos_per_day"] - va[LABEL_COL].sum() / va[DAY_COL].nunique()) < 1e-9
    assert np.isnan(s.loc["test", "base_rate"]) and np.isnan(s.loc["test", "pos_per_day"])


def check_capacity_fit():
    daily = pd.DataFrame({"n_txn": [100, 100, 100, 100], "n_pos": [0, 10, 50, 200]})
    r = D.capacity_fit(daily, (25, 50))
    assert list(r.index) == [25, 50]
    assert (r["min_txn_per_day"] == 100).all() and (r["share_days_no_pos"] == 0.25).all()
    assert r.loc[50, "share_days_pos_gt_n"] == 0.25
    assert abs(r.loc[50, "max_p_at_n"] - 0.7333) < 1e-3 and abs(r.loc[50, "max_recall_at_n"] - 0.75) < 1e-3
    assert abs(r.loc[25, "max_p_at_n"] - 0.8) < 1e-3 and abs(r.loc[25, "max_recall_at_n"] - 0.5417) < 1e-3

def check_spike_days():
    daily = pd.DataFrame({"n_txn": [100] * 8 + [300, 250]}, index=pd.date_range("2020-12-20", periods=10))
    s = D.spike_days(daily, 2.0)
    assert list(s.index) == list(daily.index) and s.dtype == bool
    assert s.sum() == 2 and s.iloc[-2:].all()
    assert D.spike_days(daily, 4.0).sum() == 0


def check_explore_sample():
    df = make_toy_geo(seed=SEED)
    a, b = F.explore_sample(df, 0.1, SEED), F.explore_sample(df, 0.1, SEED)
    assert abs(len(a) - 0.1 * len(df)) <= 1 and a.index.equals(b.index)
    assert a.index.is_monotonic_increasing and set(a.index) <= set(df.index)


def check_haversine_km():
    d = F.haversine_km(pd.Series([0.0, 10.0]), pd.Series([0.0, 20.0]), pd.Series([0.0, 10.0]), pd.Series([1.0, 20.0]))
    assert abs(d.iloc[0] - 111.19) < 0.5 and abs(d.iloc[1]) < 1e-6 and (d >= 0).all()
    assert abs(float(F.haversine_km(0, 0, 0, 180)) - 20015.1) < 5     # half the circumference


def check_corr_table():
    x = np.arange(1, 201, dtype=float)
    df = pd.DataFrame({"a": x, "b": x ** 5, "c": x[::-1]})
    cols = ["a", "b", "c"]
    p, s = F.corr_table(df, cols, "pearson"), F.corr_table(df, cols, "spearman")
    assert np.allclose(np.diag(p), 1) and np.allclose(p, p.T) and list(p.index) == cols
    assert abs(s.loc["a", "b"] - 1) < 1e-9 and p.loc["a", "b"] < 0.99   # nonlinear: Spearman sees it, Pearson less
    assert abs(s.loc["a", "c"] + 1) < 1e-9
    df[LABEL_COL] = 0
    try:
        F.corr_table(df, ["a", LABEL_COL], "pearson")
    except ValueError:
        pass
    else:
        raise AssertionError("label column not blocked")


def check_add_features():
    df = make_toy_geo(seed=SEED)
    before = df.copy()
    out = F.add_features(df)
    assert df.equals(before), "input frame was modified"
    new = ["distance_km", "log_amt", "hour", "dow", "amt_vs_card_mean"]
    assert set(new) <= set(out.columns) and out.index.equals(df.index) and len(out) == len(df)
    assert not out[new].isna().any().any() and (out["distance_km"] >= 0).all()
    first = df.drop_duplicates("card_id").index
    assert (out.loc[first, "amt_vs_card_mean"] == 1.0).all(), "first txn of a card must be 1.0"
    cut = sorted(df[DAY_COL].unique())[30]                             # look-ahead guard
    early = df[df[DAY_COL] <= cut]
    assert np.allclose(out.loc[early.index, "amt_vs_card_mean"], F.add_features(early)["amt_vs_card_mean"])


def check_split_xy():
    df = F.add_features(make_toy_geo(seed=SEED))
    X, y = F.split_xy(df)
    assert list(X.columns) == FEATURE_COLS and X.index.equals(y.index) and y.equals(df[LABEL_COL])
    banned = {LABEL_COL, "lat", "long", "merch_lat", "merch_long", TS_COL, DAY_COL, "card_id"}
    assert not banned & set(X.columns)
    try:
        F.split_xy(df.drop(columns=["distance_km"]))
    except KeyError:
        pass
    else:
        raise AssertionError("missing feature not caught")


if __name__ == "__main__":
    bad = 0
    for name, fn in [(k, v) for k, v in sorted(globals().items()) if k.startswith("check_")]:
        try:
            fn(); print(f"PASS {name}")
        except NotImplementedError:
            print(f"TODO {name}"); bad += 1
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e}"); bad += 1
    sys.exit(1 if bad else 0)