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
    return df


def _to_utc_datetime(series: pd.Series) -> pd.Series:
    """Convert a time-like series to UTC datetime, handling epoch seconds or ms.

    - If numeric and max > 1e11, assume milliseconds
    - If numeric and max <= 1e11, assume seconds
    - If strings of digits, infer by length (13 -> ms, 10 -> s)
    - Else, parse with pandas
    """
    s = series
    if pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
        maxv = pd.to_numeric(s, errors="coerce").max()
        unit = "ms" if pd.notna(maxv) and maxv > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True)
    if pd.api.types.is_string_dtype(s):
        stripped = s.str.strip()
        if stripped.str.fullmatch(r"\d+").all():
            lens = stripped.str.len()
            # Heuristic: 13 -> ms, 10 -> s
            unit = "ms" if (lens.median() >= 13) else "s"
            return pd.to_datetime(stripped.astype("int64"), unit=unit, utc=True)
    return pd.to_datetime(s, utc=True)


def align_daily_series(
    df_daily: pd.DataFrame, timestamps: pd.DatetimeIndex, column: str
) -> pd.Series:
    # Use previous day's value for all bars of current day
    logger.info("Aligning daily series for column=%s using previous-day value", column)
    time_col = "date" if "date" in df_daily.columns else "datetime"
    daily = df_daily.copy()
    daily[time_col] = _to_utc_datetime(daily[time_col])
    daily = daily.set_index(daily[time_col]).sort_index()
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
    df = df_intra.copy()
    dt_col = "datetime"
    df[dt_col] = _to_utc_datetime(df[dt_col])
    intra = df.set_index(df[dt_col]).sort_index()
    intra = intra[[column]].rename(columns={column: f"ext_{column}"})
    aligned = intra.reindex(timestamps, method="ffill")
    return aligned.iloc[:, 0]


def build_external_features(config_path: str) -> ExternalOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"]) / "phase4"
    canonical_path = Path(cfg["output"]["artifacts_dir"]) / "phase2" / "canonical_15m.parquet"
    externals_path = Path(cfg["data"]["external_path"])  # expected folder with cached externals
    external_datasets_path = externals_path / "external_datasets"

    def prefer_dataset(fname: str) -> Path:
        cand = external_datasets_path / fname
        return cand if cand.exists() else externals_path / fname

    logger.info("Starting external data merge from %s", externals_path)
    df_idx = load_canonical_timestamps(canonical_path)
    timestamps = df_idx["datetime"].drop_duplicates().sort_values()

    # Load cached external datasets if present (prefer external_datasets/ where you placed files)
    files: Dict[str, Path] = {
        "fear_greed": prefer_dataset("fear_greed.parquet"),  # daily
        "vix": prefer_dataset("vix.parquet"),  # daily
        "btc_iv": prefer_dataset("btc_iv.parquet"),  # intraday or daily
        "eth_iv": prefer_dataset("eth_iv.parquet"),  # intraday or daily
        "funding": prefer_dataset("funding.parquet"),  # intraday
        "open_interest": prefer_dataset("open_interest.parquet"),  # intraday
        # On-chain daily BTC metrics (already in external_datasets)
        "btc_unique_addresses": external_datasets_path / "btc_unique_addresses.parquet",
        "btc_confirmed_transactions": external_datasets_path / "btc_confirmed_transactions.parquet",
        "btc_mvrv": external_datasets_path / "btc_mvrv.parquet",
    }

    series = {}

    fg = load_external_parquet(files["fear_greed"])  # expects columns: date or datetime, fg_index
    if fg is not None and ("fg_index" in fg.columns):
        series["ext_fear_greed"] = align_daily_series(fg, timestamps, "fg_index")

    vix = load_external_parquet(files["vix"])  # expects columns: date or datetime, vix
    if vix is not None and ("vix" in vix.columns):
        series["ext_vix"] = align_daily_series(vix, timestamps, "vix")

    btc_iv = load_external_parquet(files["btc_iv"])  # expects columns: datetime, iv
    if btc_iv is not None and ("iv" in btc_iv.columns):
        series["ext_btc_iv"] = align_intraday_series(btc_iv, timestamps, "iv")

    eth_iv = load_external_parquet(files["eth_iv"])  # expects columns: datetime, iv
    if eth_iv is not None and ("iv" in eth_iv.columns):
        series["ext_eth_iv"] = align_intraday_series(eth_iv, timestamps, "iv")

    funding = load_external_parquet(files["funding"])  # expects columns: datetime, funding
    if funding is not None and ("funding" in funding.columns):
        series["ext_funding"] = align_intraday_series(funding, timestamps, "funding")

    oi = load_external_parquet(files["open_interest"])  # expects columns: datetime, open_interest
    if oi is not None and ("open_interest" in oi.columns):
        series["ext_open_interest"] = align_intraday_series(oi, timestamps, "open_interest")

    # On-chain BTC metrics (daily), column already named ext_btc_*
    for key in ["btc_unique_addresses", "btc_confirmed_transactions", "btc_mvrv"]:
        df = load_external_parquet(files[key])
        if df is None:
            continue
        # detect the value column (first column starting with 'ext_btc_')
        val_cols = [c for c in df.columns if c.startswith("ext_btc_")]
        if not val_cols:
            logger.warning("No ext_btc_* column found in %s", files[key])
            continue
        val_col = val_cols[0]
        aligned = align_daily_series(
            df[["datetime", val_col]].rename(columns={val_col: val_col}), timestamps, val_col
        )
        aligned.name = val_col  # restore desired name
        series[val_col] = aligned

    ext_df = pd.DataFrame(index=timestamps)
    for name, s in series.items():
        ext_df[name] = s

    joined = df_idx.merge(
        ext_df.reset_index().rename(columns={"index": "datetime"}), on="datetime", how="left"
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    features_path = artifacts_dir / "external_features.parquet"
    manifest_path = artifacts_dir / "manifest.json"
    joined.to_parquet(features_path, engine="fastparquet", index=False)
    manifest = {k: str(v) for k, v in files.items()}
    manifest["note"] = (
        "Alignment rules: daily prior-day value; intraday last-known <= t. "
        "Datetime parsing supports epoch seconds and milliseconds."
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
