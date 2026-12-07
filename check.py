"""One check per function. Run: python check.py  |  python check.py --solution"""
import importlib
import sys

import numpy as np
import pandas as pd

from provided import (CLIP_Q, DAY_COL, FEATURE_COLS, GAP_DAYS, LABEL_COL, NUM_FEATURES, NUM_OPTIONS, SEED, TS_COL, DROP_DUP, 
                      make_toy_scores, make_toy_features, make_toy_geo, make_toy_transactions)

D = importlib.import_module("practice.data_solution" if "--solution" in sys.argv else "data")
F = importlib.import_module("practice.features_solution" if "--solution" in sys.argv else "features")
P = importlib.import_module("practice.prep_solution" if "--solution" in sys.argv else "prep")
E = importlib.import_module("practice.metrics_solution" if "--solution" in sys.argv else "metrics")
M = importlib.import_module("practice.scorers_solution" if "--solution" in sys.argv else "scorers")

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
    assert D.spike_days(daily, 2.0, threshold=250).sum() == 1          # frozen threshold wins; 250 > 250 is False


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

def check_null_report():
    X = make_toy_features(seed=SEED)
    assert P.null_report(X).to_dict() == {"category": 3, "distance_km": 2}
    assert P.null_report(X.dropna()).empty


def check_log1p_func():
    a = np.array([[0.0, 1.0], [np.e - 1, 10.0]])
    assert np.allclose(P.log1p_func(a), np.log1p(a)) and P.log1p_func(a).shape == a.shape
    assert np.isfinite(P.log1p_func(np.array([[-0.5]]))).all()         # negatives clipped to 0


def check_quantile_clipper():
    X = np.random.default_rng(SEED).normal(size=(1000, 2))
    X[0] = [50, -50]
    c = P.QuantileClipper(CLIP_Q)
    assert c.fit(X) is c and c.lo_.shape == (2,) and c.n_features_in_ == 2
    out = c.transform(X)
    assert out.shape == X.shape and out[0, 0] < 50 and out[0, 1] > -50
    assert np.allclose(c.transform(np.array([[1e6, -1e6]])), [[c.hi_[0], c.lo_[1]]]), "clip with train quantiles"
    assert list(c.get_feature_names_out(["a", "b"])) == ["a", "b"]


def check_build_preprocessor():
    X = make_toy_features(seed=SEED)
    tr, va = X.iloc[:1200], X.iloc[1200:]
    banned = {LABEL_COL, "lat", "long", "merch_lat", "merch_long", TS_COL, DAY_COL, "card_id"}
    for opt in NUM_OPTIONS:
        pre = P.build_preprocessor(opt).fit(tr)
        Z = pre.transform(tr)
        names = list(pre.get_feature_names_out())
        assert Z.shape == (len(tr), len(names)) and not np.isnan(Z).any(), opt
        assert set(NUM_FEATURES) <= set(names) and len(set(names)) == len(names) and not banned & set(names)
        cat = [i for i, n in enumerate(names) if n.startswith("category_")]
        assert len(cat) == tr["category"].nunique() and (Z[:, cat].sum(axis=1) == 1).all(), opt
        for f in NUM_FEATURES:
            col = Z[:, names.index(f)]
            assert abs(col.mean()) < 1e-6 and abs(col.std() - 1) < 1e-6, (opt, f)
        shifted = va.copy()
        shifted["distance_km"] += 1000                                  # scaler must not re-fit on new data
        assert pre.transform(shifted)[:, names.index("distance_km")].mean() > 10, opt
        unseen = va.copy()
        unseen["category"] = "crypto"                                   # unknown category -> all zeros
        assert pre.transform(unseen)[:, cat].sum() == 0, opt
    try:
        P.build_preprocessor("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("bad option not caught")


def check_to_frame():
    X = make_toy_features(seed=SEED)
    pre = P.build_preprocessor().fit(X)
    Z = P.to_frame(pre, X.iloc[10:20])
    assert isinstance(Z, pd.DataFrame) and Z.index.equals(X.index[10:20])
    assert list(Z.columns) == list(pre.get_feature_names_out()) and not Z.isna().any().any()

def _toy_Z(n=2000):
    X = make_toy_features(n=n, seed=SEED)
    return P.to_frame(P.build_preprocessor("log1p").fit(X), X)


def _planted():
    Z = _toy_Z()
    Z.iloc[0] = 10.0                                                   # row 0 is an obvious outlier
    return Z


def _rank0(s):
    return int(s.rank(ascending=False).iloc[0])


def _per_day(t, col, levels=(25, 50)):
    return E.per_day_metrics(pd.Series(t[col]), t["y"], t["day"], levels)


def check_rank_in_day():
    t = make_toy_scores(seed=SEED)
    r = E.rank_in_day(pd.Series(t["good"]), t["day"])
    g = r.groupby(t["day"])
    assert r.index.equals(t.index) and (g.min() == 1).all() and (g.max() == 200).all() and (g.nunique() == 200).all()
    assert (r[t["y"] == 1] <= 4).all()


def check_per_day_metrics():
    t = make_toy_scores(seed=SEED)
    g = _per_day(t, "good")
    assert len(g) == 30 and g.index.name == "day"
    assert {"n_txn", "n_pos", "p_at_25", "recall_at_25", "p_at_50", "recall_at_50", "ap"} <= set(g.columns)
    has = g[g["n_pos"] > 0]
    assert len(has) == 29 and np.allclose(has["p_at_25"], 0.16) and np.allclose(has["recall_at_25"], 1)
    assert np.allclose(has["ap"], 1)
    assert g["n_pos"].iloc[0] == 0 and np.isnan(g["recall_at_25"].iloc[0]) and np.isnan(g["ap"].iloc[0])
    b = _per_day(t, "bad")
    assert (b.loc[b["n_pos"] > 0, "p_at_50"] == 0).all()
    tiny = E.per_day_metrics(pd.Series([5., 4, 3, 2, 1]), [1, 0, 1, 0, 0], pd.Series(["a"] * 5), (2,))
    assert abs(tiny["p_at_2"].iloc[0] - 0.5) < 1e-9 and abs(tiny["recall_at_2"].iloc[0] - 0.5) < 1e-9
    assert abs(tiny["ap"].iloc[0] - 5 / 6) < 1e-9


def check_summarize_metrics():
    t = make_toy_scores(seed=SEED)
    s = E.summarize_metrics(_per_day(t, "good"), (25, 50))
    assert list(s.index) == [25, 50] and (s["n_days_used"] == 29).all()
    assert abs(s.loc[25, "p_at_n"] - 0.16) < 1e-9 and abs(s.loc[50, "p_at_n"] - 0.08) < 1e-9
    assert abs(s.loc[25, "recall_at_n"] - 1) < 1e-9 and abs(s.loc[25, "lift"] - 8.0) < 1e-6
    assert abs(s.loc[25, "pr_auc"] - 1) < 1e-9 and abs(s.loc[50, "share_days_no_pos"] - 1 / 30) < 1e-9
    assert 0.3 < E.summarize_metrics(_per_day(t, "rand"), (25, 50)).loc[25, "lift"] < 2.5
    assert E.summarize_metrics(_per_day(t, "bad"), (25, 50)).loc[50, "recall_at_n"] == 0


def check_bootstrap_days():
    t = make_toy_scores(seed=SEED)
    m, lo, hi = E.bootstrap_days(_per_day(t, "good"), "p_at_25", 200, SEED)
    assert abs(m - 0.16) < 1e-9 and lo - 1e-9 <= m <= hi + 1e-9
    r = _per_day(t, "rand")
    a = E.bootstrap_days(r, "p_at_25", 200, SEED)
    assert a == E.bootstrap_days(r, "p_at_25", 200, SEED) and a[2] > a[1]


def check_baselines():
    X = make_toy_features(seed=SEED)
    before = X.copy()
    a = E.amount_baseline(X)
    assert a.equals(X["amt"]) and a.index.equals(X.index) and X.equals(before)
    r = E.random_baseline(X.index, SEED)
    assert r.index.equals(X.index) and r.between(0, 1).all() and (r == E.random_baseline(X.index, SEED)).all()
    assert not (r == E.random_baseline(X.index, SEED + 1)).all()


def check_select_inputs():
    Z = _toy_Z()
    out = M.select_inputs(Z, DROP_DUP)
    assert list(out.columns) == [c for c in Z.columns if c not in DROP_DUP] and list(M.select_inputs(Z).columns) == list(Z.columns)
    try:
        M.select_inputs(Z, ("nope",))
    except KeyError:
        pass
    else:
        raise AssertionError("missing column not caught")


def check_iforest():
    Z = _planted()
    s = M.score_iforest(M.fit_iforest(Z, SEED), Z)
    assert isinstance(s, pd.Series) and s.index.equals(Z.index) and np.isfinite(s).all() and _rank0(s) <= 5
    assert np.allclose(s, M.score_iforest(M.fit_iforest(Z, SEED), Z))
    assert not np.allclose(s, M.score_iforest(M.fit_iforest(Z, SEED + 1), Z))


def check_mahalanobis():
    Z = _planted()
    m = M.fit_mahalanobis(Z)
    s = M.score_mahalanobis(m, Z)
    assert m["mean"].shape == (Z.shape[1],) and m["precision"].shape == (Z.shape[1],) * 2
    assert s.index.equals(Z.index) and (s >= -1e-9).all() and _rank0(s) <= 5
    d = Z.assign(dup=Z["amt"])                                         # duplicate column must not break the inverse
    assert np.isfinite(M.score_mahalanobis(M.fit_mahalanobis(d), d)).all()


def check_pca():
    Z = _planted()
    s5 = M.score_pca(M.fit_pca(Z, 5, SEED), Z)
    s10 = M.score_pca(M.fit_pca(Z, 10, SEED), Z)
    assert s5.index.equals(Z.index) and (s5 >= 0).all() and _rank0(s5) <= 5 and s10.mean() < s5.mean()


def check_grid_search():
    t = make_toy_scores(seed=SEED)
    Z = _toy_Z(n=len(t))
    r = M.grid_search(M.fit_pca, M.score_pca, {"n_components": [2, 5, 8]}, Z, Z, t["y"], t["day"], 50)
    assert len(r) == 3 and {"n_components", "p_at_n", "recall_at_n", "lift", "pr_auc"} <= set(r.columns)
    assert r["p_at_n"].is_monotonic_decreasing and set(r["n_components"]) == {2, 5, 8}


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