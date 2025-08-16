from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common.logging_utils import get_logger

logger = get_logger(__name__)


def _daily_groups(
    df: pd.DataFrame, datetime_col: str = "datetime"
) -> pd.core.groupby.DataFrameGroupBy:
    dates = pd.to_datetime(df[datetime_col], utc=True).dt.floor("D")
    return df.groupby(dates)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def daily_spearman(
    df: pd.DataFrame, y_true: str, y_pred: str, datetime_col: str = "datetime"
) -> tuple[np.ndarray, float]:
    """Compute daily Spearman rank correlation (via ranks + Pearson)."""
    cors = []
    for _, g in _daily_groups(df, datetime_col):
        if g[y_true].nunique() <= 1 or g[y_pred].nunique() <= 1:
            cors.append(np.nan)
            continue
        rt = g[y_true].rank(method="average").to_numpy()
        rp = g[y_pred].rank(method="average").to_numpy()
        cors.append(_pearson(rt, rp))
    arr = np.array(cors, dtype=float)
    return arr, np.nanmean(arr)


def daily_weighted_spearman(
    df: pd.DataFrame,
    y_true: str,
    y_pred: str,
    datetime_col: str = "datetime",
) -> tuple[np.ndarray, float]:
    """Compute daily weighted Spearman correlation.

    Aligned with utils.weighted_spearmanr:
    - Rank y_true and y_pred in descending order (rank=1 is max)
    - Compute weights from transformed true ranks: x = 2*(r_true-1)/(n-1)-1; w = x**2
    - Compute weighted Pearson correlation on ranks using w
    """
    cors = []
    for _, g in _daily_groups(df, datetime_col):
        n = len(g)
        if n < 2:
            cors.append(np.nan)
            continue
        # Descending ranks so highest value has rank 1
        r_true = g[y_true].rank(ascending=False, method="average").to_numpy()
        r_pred = g[y_pred].rank(ascending=False, method="average").to_numpy()
        # Weights emphasizing extremes
        x = 2 * (r_true - 1) / max(n - 1, 1) - 1
        w = x**2
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            cors.append(np.nan)
            continue
        mu_true = float(np.sum(w * r_true) / w_sum)
        mu_pred = float(np.sum(w * r_pred) / w_sum)
        cov = float(np.sum(w * (r_true - mu_true) * (r_pred - mu_pred)))
        var_true = float(np.sum(w * (r_true - mu_true) ** 2))
        var_pred = float(np.sum(w * (r_pred - mu_pred) ** 2))
        den = np.sqrt(var_true * var_pred)
        cors.append(float(cov / den) if den > 0 else np.nan)
    arr = np.array(cors, dtype=float)
    return arr, np.nanmean(arr)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Compute daily metrics on a parquet file")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--y_true", type=str, default="fwd_24h_return")
    parser.add_argument("--y_pred", type=str, required=True)
    args = parser.parse_args()
    df = pd.read_parquet(args.data, engine="fastparquet")
    arr_s, mean_s = daily_spearman(df, args.y_true, args.y_pred)
    arr_ws, mean_ws = daily_weighted_spearman(df, args.y_true, args.y_pred)
    print(f"Daily Spearman mean: {mean_s:.5f}")
    print(f"Daily weighted Spearman mean: {mean_ws:.5f}")


if __name__ == "__main__":
    cli()
