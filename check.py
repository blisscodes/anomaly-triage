"""One check per function. Run: python check.py  |  python check.py --solution"""
import importlib
import sys

import numpy as np
import pandas as pd

from provided import DAY_COL, GAP_DAYS, LABEL_COL, SEED, make_toy_transactions

D = importlib.import_module("solutions.data_solution" if "--solution" in sys.argv else "data")
# No model numbers this stage, so no tolerance bands; exact counts and small float tolerances only.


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