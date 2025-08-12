from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

from common.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ExternalOutputs:
    features_parquet_path: Path
    manifest_json_path: Path


def load_canonical_timestamps(canonical_path: Path) -> pd.DataFrame:
    logger.info("Loading timestamps and symbols from %s", canonical_path)
    df = pd.read_parquet(canonical_path, engine="fastparquet")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df[["datetime", "symbol"]]


def load_external_parquet(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        logger.warning("External file missing: %s", path)
        return None
    df = pd.read_parquet(path, engine="fastparquet")
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df


def align_daily_series(
    df_daily: pd.DataFrame, timestamps: pd.DatetimeIndex, column: str
) -> pd.Series:
    # Use previous day's value for all bars of current day
    logger.info("Aligning daily series for column=%s using previous-day value", column)
    daily = df_daily.set_index(pd.to_datetime(df_daily["date"], utc=True) if "date" in df_daily.columns else df_daily["datetime"]).sort_index()  # type: ignore[index]
    daily = daily[[column]].rename(columns={column: f"ext_{column}"})
    # Map to dates using floor to day
    ts_dates = pd.DatetimeIndex(pd.to_datetime(timestamps)).floor("D")
    aligned = daily.reindex(ts_dates, method="ffill").shift(1)  # prior-day value
    aligned.index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    return aligned.iloc[:, 0]


def align_intraday_series(
    df_intra: pd.DataFrame, timestamps: pd.DatetimeIndex, column: str
) -> pd.Series:
    # Use last-known value ≤ t
    logger.info("Aligning intraday series for column=%s using last-known <= t", column)
    intra = df_intra.set_index(pd.to_datetime(df_intra["datetime"], utc=True)).sort_index()
    intra = intra[[column]].rename(columns={column: f"ext_{column}"})
    aligned = intra.reindex(timestamps, method="ffill")
    return aligned.iloc[:, 0]


def build_external_features(config_path: str) -> ExternalOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"]) / "phase4"
    canonical_path = Path(cfg["output"]["artifacts_dir"]) / "phase2" / "canonical_15m.parquet"
    externals_path = Path(cfg["data"]["external_path"])  # expected folder with cached externals

    logger.info("Starting external data merge from %s", externals_path)
    df_idx = load_canonical_timestamps(canonical_path)
    timestamps = df_idx["datetime"].drop_duplicates().sort_values()

    # Load cached external datasets if present
    # Expected filenames (you can place parquet with columns [datetime or date, value])
    files: Dict[str, Path] = {
        "fear_greed": externals_path / "fear_greed.parquet",  # daily
        "vix": externals_path / "vix.parquet",  # daily
        "btc_iv": externals_path / "btc_iv.parquet",  # intraday or daily
        "eth_iv": externals_path / "eth_iv.parquet",  # intraday or daily
        "funding": externals_path / "funding.parquet",  # intraday
        "open_interest": externals_path / "open_interest.parquet",  # intraday
    }

    series = {}

    # Daily series
    fg = load_external_parquet(files["fear_greed"])  # expects columns: date or datetime, fg_index
    if fg is not None and ("fg_index" in fg.columns):
        series["ext_fear_greed"] = align_daily_series(fg, timestamps, "fg_index")

    vix = load_external_parquet(files["vix"])  # expects columns: date or datetime, vix
    if vix is not None and ("vix" in vix.columns):
        series["ext_vix"] = align_daily_series(vix, timestamps, "vix")

    # Intraday or daily IV
    btc_iv = load_external_parquet(files["btc_iv"])  # expects columns: datetime, iv
    if btc_iv is not None and ("iv" in btc_iv.columns):
        col = align_intraday_series(btc_iv, timestamps, "iv")
        series["ext_btc_iv"] = col

    eth_iv = load_external_parquet(files["eth_iv"])  # expects columns: datetime, iv
    if eth_iv is not None and ("iv" in eth_iv.columns):
        col = align_intraday_series(eth_iv, timestamps, "iv")
        series["ext_eth_iv"] = col

    # Intraday funding and OI (per-symbol if provided or market-wide summary)
    funding = load_external_parquet(files["funding"])  # expects columns: datetime, funding
    if funding is not None and ("funding" in funding.columns):
        series["ext_funding"] = align_intraday_series(funding, timestamps, "funding")

    oi = load_external_parquet(files["open_interest"])  # expects columns: datetime, open_interest
    if oi is not None and ("open_interest" in oi.columns):
        series["ext_open_interest"] = align_intraday_series(oi, timestamps, "open_interest")

    # Build DataFrame indexed by timestamps, then join to symbol index
    ext_df = pd.DataFrame(index=timestamps)
    for name, s in series.items():
        ext_df[name] = s

    # Broadcast external features to each symbol row (same values per timestamp)
    joined = df_idx.merge(
        ext_df.reset_index().rename(columns={"index": "datetime"}), on="datetime", how="left"
    )

    # Save outputs and a simple manifest
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    features_path = artifacts_dir / "external_features.parquet"
    manifest_path = artifacts_dir / "manifest.json"
    joined.to_parquet(features_path, engine="fastparquet", index=False)
    manifest = {k: str(v) for k, v in files.items()}
    manifest["note"] = (
        "Paths expected; any missing files were skipped. Alignment rules applied: daily prior-day value; intraday last-known <= t."
    )
    manifest_path.write_text(json.dumps(manifest, indent=2))

    logger.info(
        "Wrote external features to %s (%d rows, %d cols)",
        features_path,
        len(joined),
        joined.shape[1],
    )
    logger.info("Wrote external data manifest to %s", manifest_path)
    return ExternalOutputs(features_parquet_path=features_path, manifest_json_path=manifest_path)


def cli() -> None:
    parser = argparse.ArgumentParser(description="External data merge and alignment")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()
    outputs = build_external_features(args.config)
    print(f"Wrote external features to: {outputs.features_parquet_path}")
    print(f"Wrote manifest to: {outputs.manifest_json_path}")


if __name__ == "__main__":
    cli()
