from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureBuildOutputs:
    features_parquet_path: Path


FWD_HORIZON_STEPS = 96  # 24h at 15m


def load_canonical_table(path: Path) -> pd.DataFrame:
    """Load canonical aligned table produced earlier.

    Expected columns: datetime, symbol, vwap, open, high, low, close, amount, ret15m
    """
    logger.info("Loading canonical table from %s", path)
    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except Exception:
        df = pd.read_parquet(path)
    # Ensure timezone aware UTC
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    logger.info("Loaded %d rows", len(df))
    return df


def compute_forward_return(df: pd.DataFrame, steps_ahead: int = FWD_HORIZON_STEPS) -> pd.Series:
    """Compute forward return using competition format: (vwap[t+steps]/vwap[t]) - 1.

    Uses simple percentage return to match competition evaluation format.
    Assumes df is not including the last `steps_ahead` rows per symbol (so shift is valid).
    """
    logger.info("Computing forward return with horizon=%d steps (competition format)", steps_ahead)
    future_vwap = df.groupby("symbol")["vwap"].shift(-steps_ahead)
    fwd = (future_vwap / df["vwap"]) - 1  # Competition format: simple percentage return
    return fwd


def compute_log_returns(
    df: pd.DataFrame, horizons: Iterable[int], col: str = "vwap"
) -> pd.DataFrame:
    """Compute end-at-t log returns over specified horizons for the given column.

    For each horizon h, returns log(col[t]/col[t-h]).
    """
    logger.info("Computing base log returns for horizons=%s on column=%s", list(horizons), col)
    out = pd.DataFrame(index=df.index)
    for h in horizons:
        prev = df.groupby("symbol")[col].shift(h)
        out[f"logret_{col}_{h}"] = np.log(df[col] / prev)  # type: ignore[arg-type]
    logger.info("Computed %d return features", out.shape[1])
    return out


def assert_end_at_t_windows(
    df: pd.DataFrame, feature_cols: Iterable[str], col: str = "vwap"
) -> None:
    """Basic leakage check: features must not use future data.

    For each horizon h in the feature column name suffix, verify the first h rows per
    symbol are NaN, and spot-check equality vs recomputation.
    """
    logger.info("Validating end-at-t windows for %d features", len(list(feature_cols)))
    # Parse horizons from column names like logret_vwap_96
    horizons: list[int] = []
    for name in feature_cols:
        try:
            horizons.append(int(name.rsplit("_", 1)[-1]))
        except Exception as exc:  # pragma: no cover
            raise ValueError(f"Feature column name does not end with horizon: {name}") from exc

    for sym, g in df.groupby("symbol"):
        g = g.sort_values("datetime")
        for name, h in zip(feature_cols, horizons, strict=False):
            head_vals = g[name].head(h)
            if not head_vals.isna().all():
                raise AssertionError(
                    f"Lookahead risk: {name} has values in first {h} rows for {sym}"
                )
            prev = g[col].shift(h)
            expected = np.log(g[col] / prev)
            mask = ~(expected.isna() | g[name].isna())
            if not np.allclose(g.loc[mask, name].values, expected.loc[mask].values, atol=1e-12):
                raise AssertionError(f"Mismatch in {name} for symbol {sym}")
    logger.info("End-at-t validation passed")


def drop_rows_with_any_na(df: pd.DataFrame, required_cols: Iterable[str]) -> pd.DataFrame:
    before = len(df)
    mask = ~df[list(required_cols)].isna().any(axis=1)
    out = df.loc[mask].copy()
    logger.info("Dropped %d rows with NA in required columns", before - len(out))
    return out


def save_features(df: pd.DataFrame, out_dir: Path) -> FeatureBuildOutputs:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "base_features.parquet"
    try:
        df.to_parquet(out_path, engine="pyarrow", index=False, compression="zstd")
    except Exception:
        df.to_parquet(out_path, index=False)
    logger.info("Wrote features to %s with %d rows and %d columns", out_path, len(df), df.shape[1])
    return FeatureBuildOutputs(features_parquet_path=out_path)


def build_features(config_path: str) -> FeatureBuildOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"]) / "phase3"
    canonical_path = Path(cfg["output"]["artifacts_dir"]) / "phase2" / "canonical_15m.parquet"

    df = load_canonical_table(canonical_path)

    horizons = cfg["features"]["windows_15m"]["returns"]

    df["fwd_24h_return"] = compute_forward_return(df, steps_ahead=FWD_HORIZON_STEPS)
    feat_df = compute_log_returns(df, horizons=horizons, col="vwap")

    out_df = pd.concat(
        [df[["datetime", "symbol", "vwap", "amount", "ret15m", "fwd_24h_return"]], feat_df], axis=1
    )

    feature_cols = [f"logret_vwap_{h}" for h in horizons]
    assert_end_at_t_windows(out_df, feature_cols, col="vwap")

    required_cols = ["fwd_24h_return", *feature_cols]
    out_df = drop_rows_with_any_na(out_df, required_cols)

    return save_features(out_df, artifacts_dir)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Feature engineering: target and base returns")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()
    outputs = build_features(args.config)
    print(f"Wrote features to: {outputs.features_parquet_path}")


if __name__ == "__main__":
    cli()
