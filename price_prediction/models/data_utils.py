from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
    p = Path(path)
    if p.is_file():
        df = pd.read_parquet(str(p), engine="fastparquet")
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    # If a directory is provided, prefer the consolidated file if present
    base_dir = p if p.is_dir() else p.parent
    consolidated = base_dir / "full_features.parquet"
    if consolidated.exists():
        df = pd.read_parquet(consolidated, engine="fastparquet")
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    # Try to resolve phase5 directory and full_parts
    parts_dir = base_dir / "full_parts"
    if parts_dir.exists():
        parts = sorted(parts_dir.glob("full_part_*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No full_parts found in {parts_dir}")
        dfs = []
        for fp in parts:
            dfs.append(pd.read_parquet(fp, engine="fastparquet"))
        df = pd.concat(dfs, axis=0, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    # Fallback: read any parquet files under directory
    cands = sorted(base_dir.glob("*.parquet"))
    if cands:
        # Prefer a single file named like full_features if present among candidates
        preferred = [c for c in cands if c.name.startswith("full_features")] or cands
        df = pd.concat(
            [pd.read_parquet(fp, engine="fastparquet") for fp in preferred],
            axis=0,
            ignore_index=True,
        )
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    raise FileNotFoundError(f"Could not load features from {path}")


def select_feature_columns(
    df: pd.DataFrame, target_col: str = "fwd_24h_return", exclude_targets: bool = True
) -> list[str]:
    """
    Select feature columns with support for advanced features and cross-sectional strategy.

    Compatible with:
    - Advanced features (regime_*, volume_momentum_*, liquidity_*, etc.)
    - Cross-sectional features (*_cs)
    - External features (ext_*)
    - Base technical features
    """
    # Base exclusions
    exclude = {"datetime", "symbol"}
    if exclude_targets:
        exclude.add(target_col)

    # Collect all numeric feature columns
    cols: list[str] = []
    for c in df.columns:
        if c in exclude:
            continue
        if df[c].dtype.kind in ("f", "i"):
            cols.append(c)

    # Optional logging (can be enabled for debugging)
    # logger.info(f"Feature categories: {[(k, len(v)) for k, v in feature_categories.items()]}")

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
