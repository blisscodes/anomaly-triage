"""Stage 2 templates. Implement each function, then run: python check.py"""
import numpy as np
import pandas as pd

from provided import CARD_COL, DAY_COL, GAP_DAYS, LABEL_COL, N_LEVELS, SPLIT_FRACS


def quick_look(df):
    # CONCEPT: book "Take a Quick Look": structure only (size, span, missing). No label values.

    nulls = df.isna().sum()
    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],

        "n_days": int(df[DAY_COL].nunique()),
        "date_min": df[DAY_COL].min(),
        "date_max": df[DAY_COL].max(),

        "n_cards": int(df[CARD_COL].nunique()),
        "nulls": nulls[nulls > 0].to_dict(),
    }


def daily_counts(df, label_col=None):
    # CONCEPT: the queue is built per day, so every volume/base-rate number is per day.

    groups = df.groupby(DAY_COL)
    out = pd.DataFrame({"n_txn": groups.size()})
    if label_col is not None:
        out["n_pos"] = groups[label_col].sum()

    return out


def time_split(df, fracs=SPLIT_FRACS, gap_days=GAP_DAYS):
    # CONCEPT: replaces the book's random/stratified/hash split. Windows follow calendar order, with gaps.

    idx = (df[DAY_COL] - df[DAY_COL].min()).dt.days
    usable = idx.max() + 1 - 2 * gap_days
    t = round(fracs[0] * usable)
    v = round(fracs[1] * usable)
    test_start = t + 2 * gap_days + v

    train = df[idx < t]
    val = df[(idx >= t + gap_days) & (idx < t + gap_days + v)]
    test = df[idx >= test_start]

    return train, val, test


def assert_windows(train, val, test, gap_days=GAP_DAYS):
    # CONCEPT: leakage guard. Windows must be ordered and separated by at least gap_days empty days.

    gap_train_val = (val[DAY_COL].min() - train[DAY_COL].max()).days - 1
    gap_val_test = (test[DAY_COL].min() - val[DAY_COL].max()).days - 1

    if gap_train_val < 0 or gap_val_test < 0:
        raise AssertionError("Windows overlap or are not properly separated.")

    if min(gap_train_val, gap_val_test) < gap_days:
        raise AssertionError(f"Gap between windows is too short: {gap_train_val}, {gap_val_test} < {gap_days}")

    return {"gap_train_val": gap_train_val, "gap_val_test": gap_val_test}


def window_summary(train, val, test, label_col=LABEL_COL):
    # CONCEPT: test set touched once. Report test rows and days only; never read its label.
    # HINT: for train and val: base_rate = label mean; pos_per_day = label sum / n_days.
    # HINT: for test leave base_rate and pos_per_day as NaN.
    # EXPECTED: DataFrame, rows train/val/test; columns n_rows, n_days, first_day, last_day, base_rate, pos_per_day.

    rows = {}
    for name, window in (("train", train), ("val", val), ("test", test)):
        n_days = window[DAY_COL].nunique()
        row = {
            "n_rows": len(window),
            "n_days": n_days,
            "first_day": window[DAY_COL].min(),
            "last_day": window[DAY_COL].max(),
            "base_rate": np.nan,
            "pos_per_day": np.nan
        }

        if name != "test":
            row["base_rate"] = float(window[label_col].mean())
            row["pos_per_day"] = float(window[label_col].sum() / n_days)

        rows[name] = row

    return pd.DataFrame.from_dict(rows, orient="index")

def capacity_fit(daily, n_levels=N_LEVELS):
    # CONCEPT: check N = 50 against real volume and positives. Ceiling of a perfect ranker, per day.
    # HINT: keep days with n_txn > 0; has = n_pos > 0; capped = min(N, n_pos) on has-days.
    # HINT: max_p_at_n = mean(capped / N); max_recall_at_n = mean(capped / n_pos); both over has-days.
    # EXPECTED: DataFrame indexed by n; columns min_txn_per_day, share_days_no_pos,
    #           share_days_pos_gt_n, max_p_at_n, max_recall_at_n.

    rows = {}
    d = daily[daily["n_txn"] > 0]
    pos = d["n_pos"]
    has = pos > 0
    for n in n_levels:
        capped = np.minimum(n, pos[has])
        rows[n] = {
            "min_txn_per_day": int(d["n_txn"].min()),
            "share_days_no_pos": float((~has).mean()),
            "share_days_pos_gt_n": float((pos > n).mean()),
            "max_p_at_n": float((capped / n).mean()),
            "max_recall_at_n": float((capped / pos[has]).mean()),
        }

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("n")


def spike_days(daily, mult=2.0):
    # CONCEPT: "spike day" = unusually high volume (Dec). Defined from volume only, on train, before any test look.
    return daily["n_txn"] > mult * daily["n_txn"].median()