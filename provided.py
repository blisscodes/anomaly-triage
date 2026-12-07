"""Non-learning code: constants, raw loading, pseudonymizing, plot helpers, toy data."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
N_ALERTS = 50                      # 1 analyst x 5 h x 60 / 6 min
N_LEVELS = (25, 50, 100)           # N/2, N, 2N

DATA_DIR = Path("data/raw")        # git-ignored
RAW_FILES = ("fraudTrain.csv", "fraudTest.csv")

DATASET = "kartik2112/fraud-detection"

def fetch_data() -> Path:
    """Download via kagglehub (cached outside the repo) and return the folder holding the CSVs."""
    import kagglehub
    return Path(kagglehub.dataset_download(DATASET))

TS_COL = "trans_date_trans_time"
DAY_COL = "day"
LABEL_COL = "is_fraud"             # evaluation only, never a training input
AMT_COL = "amt"
CARD_COL = "card_id"               # salted hash of cc_num
ID_COLS = ["Unnamed: 0", "first", "last", "street", "city", "zip", "dob", "trans_num"]
NUM_COLS = ["amt", "city_pop", "lat", "long", "merch_lat", "merch_long"]

SPLIT_FRACS = (0.6, 0.2, 0.2)      # train / val / test share of usable days
GAP_DAYS = 7                       # empty days between windows
CARD_SALT = "anomaly-triage-synthetic-v1"   # synthetic data only


def _hash_cards(cc: pd.Series) -> pd.Series:
    table = {c: hashlib.sha256(f"{CARD_SALT}{c}".encode()).hexdigest()[:12] for c in cc.unique()}
    return cc.map(table)


def load_raw(data_dir: Path | None = None) -> pd.DataFrame:
    """Load both Kaggle files (kagglehub download unless data_dir is given), drop ID columns, hash cc_num, add DAY_COL, sort by time."""
    data_dir = Path(data_dir) if data_dir else fetch_data()
    frames = []
    for name in RAW_FILES:
        path = Path(data_dir) / name
        if not path.is_file():
                        raise FileNotFoundError(f"{path} missing: check the kagglehub download folder")
        f = pd.read_csv(path, parse_dates=[TS_COL])
        frames.append(f.drop(columns=ID_COLS, errors="ignore"))
    df = pd.concat(frames, ignore_index=True)
    df[CARD_COL] = _hash_cards(df.pop("cc_num"))
    df[DAY_COL] = df[TS_COL].dt.normalize()
    df = df.sort_values(TS_COL, kind="stable").reset_index(drop=True)
    assert not set(ID_COLS) & set(df.columns), "identifying column left in frame"
    return df


def make_toy_transactions(n_days: int = 60, per_day: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Small synthetic frame with the real column names, for check.py."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    day = pd.DatetimeIndex(np.repeat(pd.date_range("2020-01-01", periods=n_days, freq="D"), per_day))
    ts = day + pd.to_timedelta(rng.integers(0, 86400, n), unit="s")
    df = pd.DataFrame({
        TS_COL: ts,
        AMT_COL: rng.lognormal(3.5, 1.0, n).round(2),
        CARD_COL: rng.integers(0, 200, n).astype(str),
        "category": rng.choice(["grocery", "travel", "gas", "online", "food"], n),
        LABEL_COL: (rng.random(n) < 0.02).astype(int),
    })
    df[DAY_COL] = df[TS_COL].dt.normalize()
    df = df.sort_values(TS_COL).reset_index(drop=True)
    df.loc[:4, "category"] = None          # exactly 5 nulls
    return df


def split_row(s: pd.DataFrame) -> dict:
    """One comparison-table row from a window_summary frame. Test label stats are never read."""
    return {
        "train_days": s.loc["train", "n_days"], "val_days": s.loc["val", "n_days"],
        "test_days": s.loc["test", "n_days"],
        "train_rows": s.loc["train", "n_rows"], "val_rows": s.loc["val", "n_rows"],
        "test_rows": s.loc["test", "n_rows"],
        "train_base_rate": round(s.loc["train", "base_rate"], 5),
        "val_base_rate": round(s.loc["val", "base_rate"], 5),
        "val_pos_per_day": round(s.loc["val", "pos_per_day"], 1),
    }


def plot_windows(daily_txn: pd.Series, splits: dict):
    """One figure, one subplot per option: daily volume with train/val/test shaded."""
    fig, axes = plt.subplots(len(splits), 1, figsize=(10, 2.2 * len(splits)), sharex=True, squeeze=False)
    for ax, (name, wins) in zip(axes[:, 0], splits.items()):
        ax.plot(daily_txn.index, daily_txn.values, lw=0.8, color="gray")
        for w, color in zip(wins, ("tab:blue", "tab:orange", "tab:green")):
            ax.axvspan(w[DAY_COL].min(), w[DAY_COL].max(), color=color, alpha=0.25)
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    return fig


def plot_hist_grid(df: pd.DataFrame, cols, bins: int = 50):
    """Book Figure 2-8 style: one histogram per numeric column."""
    ax = df[list(cols)].hist(bins=bins, figsize=(12, 8))
    plt.tight_layout()
    return ax



# ---- stage 3 additions ----
NUM_FEATURES = ["amt", "log_amt", "distance_km", "hour", "dow", "amt_vs_card_mean"]
CAT_FEATURES = ["category"]
FEATURE_COLS = NUM_FEATURES + CAT_FEATURES   # model inputs: no label, no raw lat/long, no IDs
HOME_COLS = ["lat", "long"]                  # home location: used only for distance_km, never plotted


def make_toy_geo(n_days: int = 60, per_day: int = 300, seed: int = SEED) -> pd.DataFrame:
    """make_toy_transactions plus lat/long/merch_lat/merch_long/city_pop, for stage 3 checks."""
    df = make_toy_transactions(n_days, per_day, seed)
    rng = np.random.default_rng(seed + 1)
    n = len(df)
    df["lat"] = rng.uniform(30, 45, n)
    df["long"] = rng.uniform(-120, -75, n)
    df["merch_lat"] = df["lat"] + rng.normal(0, 0.3, n)
    df["merch_long"] = df["long"] + rng.normal(0, 0.3, n)
    df["city_pop"] = rng.integers(500, 2_000_000, n)
    return df


def _no_home(cols):
    bad = set(cols) & set(HOME_COLS)
    if bad:
        raise ValueError(f"home location is never plotted: {sorted(bad)}")


def corr_summary(m: pd.DataFrame, name: str, thr: float = 0.8) -> dict:
    """One comparison-table row from a correlation matrix (off-diagonal pairs only)."""
    vals = m.abs().values[np.triu_indices(len(m), 1)]
    return {"method": name, "max_abs_r": round(float(vals.max()), 3), f"pairs_gt_{thr}": int((vals > thr).sum())}


def plot_scatter(df: pd.DataFrame, x: str, y: str, alpha: float = 0.1):
    """Book Fig 2-12 idea: low alpha shows density. Refuses home lat/long."""
    _no_home([x, y])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[x], df[y], s=4, alpha=alpha)
    ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(True)
    return fig


def plot_scatter_matrix(df: pd.DataFrame, cols):
    """Book Fig 2-14: scatter matrix of a few columns. Refuses home lat/long."""
    from pandas.plotting import scatter_matrix
    _no_home(cols)
    return scatter_matrix(df[list(cols)], figsize=(10, 7), alpha=0.1)


def plot_corr_grid(mats: dict):
    """One figure, one heatmap subplot per option (name -> correlation matrix)."""
    fig, axes = plt.subplots(1, len(mats), figsize=(5.5 * len(mats), 5), squeeze=False)
    for ax, (name, m) in zip(axes[0], mats.items()):
        im = ax.imshow(m.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(m))); ax.set_xticklabels(m.columns, rotation=90, fontsize=8)
        ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=8)
        ax.set_title(name, fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
    return fig

# ---- stage 4 additions ----
HEAVY_COLS = ["amt", "amt_vs_card_mean"]      # right-skewed numeric inputs: the columns the scaling options differ on
NUM_OPTIONS = ("standardize", "log1p", "clip")
CLIP_Q = (0.001, 0.999)                       # QuantileClipper default: learned on train only


def make_toy_features(n: int = 2000, seed: int = SEED) -> pd.DataFrame:
    """Toy X with the FEATURE_COLS names (3 NaN in category, 2 in distance_km), for stage 4 checks."""
    rng = np.random.default_rng(seed)
    amt = rng.lognormal(3.5, 1.0, n).round(2)
    X = pd.DataFrame({
        "amt": amt, "log_amt": np.log1p(amt),
        "distance_km": rng.uniform(0, 148, n),
        "hour": rng.integers(0, 24, n), "dow": rng.integers(0, 7, n),
        "amt_vs_card_mean": rng.lognormal(0, 1.2, n),
        "category": rng.choice(["grocery", "travel", "gas", "online", "food"], n),
    })
    X.loc[X.index[:3], "category"] = None
    X.loc[X.index[3:5], "distance_km"] = np.nan
    return X[FEATURE_COLS]


def tail_row(Z: pd.DataFrame, name: str, thr: float = 5.0) -> dict:
    """One comparison-table row from a scaled numeric frame. Label-free tail statistics."""
    z = Z.abs()
    return {"option": name,
            "max_abs_skew": round(float(Z.skew().abs().max()), 2),
            "max_abs_z": round(float(z.values.max()), 1),
            f"share_abs_z_gt_{thr:g}": round(float((z > thr).values.mean()), 5)}


def plot_tail_grid(frames: dict, col: str, bins: int = 60):
    """One figure, one histogram subplot per option (name -> scaled frame) for one column."""
    fig, axes = plt.subplots(1, len(frames), figsize=(4.5 * len(frames), 3.5), squeeze=False)
    for ax, (name, Z) in zip(axes[0], frames.items()):
        ax.hist(Z[col], bins=bins)
        ax.set_title(f"{name}: {col}", fontsize=9)
    fig.tight_layout()
    return fig

# ---- stage 5 additions ----
SPIKE_THRESHOLD = 4514                       # frozen 2026-12-04: 2 x train median daily volume
DROP_DUP = ("log_amt",)                      # equals scaled amt under log1p: option to drop for covariance models
IF_PARAMS = {"n_estimators": 100, "max_samples": 256}
N_BOOT = 1000                                # day-bootstrap resamples
SEEDS = (42, 43, 44)                         # seed-spread check for stochastic models
TUNE_METRIC = "p_at_n"                       # tuning criterion on validation, at N = N_ALERTS


def cached(name: str, fn, *args, **kw):
    """Pickle fn(*args) under cache/ (git-ignored). Delete the file to recompute."""
    import joblib
    path = Path("cache") / f"{name}.joblib"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return joblib.load(path)
    out = fn(*args, **kw)
    joblib.dump(out, path)
    return out


def make_toy_scores(n_days: int = 30, per_day: int = 200, pos_per_day: int = 4, seed: int = SEED) -> pd.DataFrame:
    """Toy day/y/score frame for metric checks. Day 0 has no positives.
    'good' ranks every positive above every negative, 'bad' is the reverse, 'rand' is noise."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    y = np.zeros(n, dtype=int)
    for d in range(1, n_days):
        y[d * per_day + rng.choice(per_day, pos_per_day, replace=False)] = 1
    good = y + rng.random(n) * 0.5
    return pd.DataFrame({"day": pd.date_range("2020-01-01", periods=n_days).repeat(per_day),
                         "y": y, "good": good, "bad": -good, "rand": rng.random(n)})


def metric_row(name: str, summ: pd.DataFrame) -> dict:
    """One comparison-table row from a summarize_metrics frame (index = N)."""
    row = {"option": name}
    for n in summ.index:
        row[f"P@{n}"] = round(float(summ.loc[n, "p_at_n"]), 4)
    for n in summ.index:
        row[f"R@{n}"] = round(float(summ.loc[n, "recall_at_n"]), 4)
    row[f"lift@{N_ALERTS}"] = round(float(summ.loc[N_ALERTS, "lift"]), 2)
    row["pr_auc"] = round(float(summ["pr_auc"].iloc[0]), 4)
    row["share_no_pos"] = round(float(summ["share_days_no_pos"].iloc[0]), 4)
    return row


def plot_metric_bars(table: pd.DataFrame, metrics=("P@50", "R@50", "pr_auc")):
    """One figure, one subplot per metric: a bar per option."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        ax.bar(table["option"], table[m])
        ax.set_title(m, fontsize=9)
        ax.tick_params(axis="x", rotation=60, labelsize=8)
    fig.tight_layout()
    return fig