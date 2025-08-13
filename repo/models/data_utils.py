from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cv.time_split import generate_time_folds


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    datetime: pd.Series
    symbol: pd.Series


def load_full_features(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path, engine="fastparquet")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df


def select_feature_columns(df: pd.DataFrame, target_col: str = "fwd_24h_return") -> list[str]:
    # Prefer cross-sectional standardized features and residualized versions; include externals
    exclude = {"datetime", "symbol", target_col}
    cols: list[str] = []
    for c in df.columns:
        if c in exclude:
            continue
        if df[c].dtype.kind in ("f", "i"):
            cols.append(c)
    return cols


def build_dataset(
    df: pd.DataFrame, feature_cols: list[str], target_col: str = "fwd_24h_return"
) -> Dataset:
    X = df[feature_cols]
    y = df[target_col]
    return Dataset(X=X, y=y, datetime=df["datetime"], symbol=df["symbol"])


def build_cv_masks(df: pd.DataFrame, cfg_path: str) -> list[tuple[pd.Series, pd.Series, str]]:
    folds = generate_time_folds(df, "datetime", cfg_path)
    return [(f.train_mask, f.val_mask, f.name) for f in folds]


def compute_rank_tail_weights(y: pd.Series, datetimes: pd.Series) -> np.ndarray:
    # Per-timestamp: w_i=(2*((rank-1)/(n-1))-1)^2
    weights = np.zeros(len(y), dtype=np.float32)
    for _dt, g_idx in datetimes.groupby(datetimes):
        idx = g_idx.index
        n = len(idx)
        if n <= 1:
            weights[idx] = 1.0
            continue
        ranks = y.loc[idx].rank(ascending=False, method="average").to_numpy()
        w = (2 * ((ranks - 1) / max(n - 1, 1)) - 1) ** 2
        weights[idx] = w.astype(np.float32)
    return weights
