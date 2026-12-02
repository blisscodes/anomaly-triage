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