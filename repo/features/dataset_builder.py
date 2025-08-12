from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.logging_utils import get_logger

# Ensure root-level utils.py importable if needed
from common.path_bootstrap import ensure_project_root_on_sys_path

ensure_project_root_on_sys_path()

logger = get_logger(__name__)

FIFTEEN_MINUTES_MS = 15 * 60 * 1000
FWD_HORIZON_STEPS = 96  # 24h at 15m


@dataclass
class IngestionOutputs:
    canonical_parquet_path: Path
    coverage_csv_path: Path


def build_canonical_index(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DatetimeIndex:
    idx = pd.date_range(start=start_ts, end=end_ts, freq="15min", tz="UTC")
    return idx


def load_all_symbols(
    raw_path: str,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    # Import here after path bootstrap to satisfy linter import-order rules
    import utils  # type: ignore  # competition-provided utilities

    logger.info("Loading all symbols from %s", raw_path)
    return utils.get_all_symbol_kline(raw_path)


def assemble_long_table(
    symbols: list[str],
    time_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    vwap_arr: np.ndarray,
    amount_arr: np.ndarray,
    return_arr: np.ndarray,
) -> pd.DataFrame:
    logger.info("Assembling long table for %d symbols", len(symbols))
    # Convert time array to UTC-aware timestamps (competition utils returns ms epoch)
    dt_index = pd.to_datetime(time_arr, utc=True)

    frames: list[pd.DataFrame] = []
    for col_idx, sym in enumerate(symbols):
        df_sym = pd.DataFrame(
            {
                "open": open_arr[:, col_idx],
                "high": high_arr[:, col_idx],
                "low": low_arr[:, col_idx],
                "close": close_arr[:, col_idx],
                "vwap": vwap_arr[:, col_idx],
                "amount": amount_arr[:, col_idx],
                "ret15m": return_arr[:, col_idx],
            },
            index=dt_index,
        )
        df_sym.index.name = "datetime"
        df_sym["symbol"] = sym
        frames.append(df_sym.reset_index())

    long_df = pd.concat(frames, axis=0, ignore_index=True)
    logger.info("Constructed long table with %d rows", len(long_df))

    # Enforce UTC and 15m grid without forward-fill: we'll align later
    long_df["datetime"] = pd.to_datetime(long_df["datetime"], utc=True)

    return long_df


def align_to_canonical_grid(long_df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    logger.info("Aligning to canonical 15m grid between %s and %s", start, end)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    canonical_idx = build_canonical_index(start_ts, end_ts)

    # Reindex per symbol without forward fill; we only keep rows that exist on canonical grid
    long_df = long_df.set_index(["datetime", "symbol"]).sort_index()
    long_df = long_df.loc[long_df.index.get_level_values("datetime").isin(canonical_idx)]

    # Assert monotonic timestamps within symbol
    for sym, df_sym in long_df.groupby(level="symbol"):
        times = df_sym.index.get_level_values("datetime")
        if not times.is_monotonic_increasing:
            raise ValueError(f"Non-monotonic timestamps for symbol {sym}")

    logger.info("Aligned table has %d rows", len(long_df))
    return long_df.reset_index()


def right_edge_truncate(long_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Dropping last %d bars per symbol (right-edge truncation)", FWD_HORIZON_STEPS)

    def drop_tail(g: pd.DataFrame) -> pd.DataFrame:
        if len(g) <= FWD_HORIZON_STEPS:
            return g.iloc[0:0]
        return g.iloc[:-FWD_HORIZON_STEPS]

    truncated = (
        long_df.sort_values(["symbol", "datetime"])
        .groupby("symbol", as_index=False, group_keys=True)
        .apply(drop_tail)
    )
    truncated = truncated.reset_index(drop=True)
    logger.info("Truncated table has %d rows", len(truncated))
    return truncated


def compute_coverage(long_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing coverage report by symbol")
    cov = (
        long_df.groupby("symbol").agg(
            n_rows=("datetime", "size"),
            start_ts=("datetime", "min"),
            end_ts=("datetime", "max"),
            n_na_total=("vwap", lambda s: s.isna().sum()),
        )
    ).reset_index()
    logger.info("Coverage includes %d symbols", len(cov))
    return cov


def resolve_raw_path(config_raw_path: str) -> str:
    cfg_path = Path(config_raw_path)
    if cfg_path.exists():
        # If the provided path points directly to a directory of parquet files, use it
        if cfg_path.is_dir():
            has_parquet = any(p.suffix == ".parquet" for p in cfg_path.iterdir())
            if has_parquet:
                logger.info("Resolved raw path directly: %s", cfg_path)
                return str(cfg_path)
            # Common layout: kline_data/train_data/*.parquet
            nested = cfg_path / "train_data"
            if nested.exists() and nested.is_dir():
                has_nested_parquet = any(p.suffix == ".parquet" for p in nested.iterdir())
                if has_nested_parquet:
                    logger.info("Resolved raw path via nested train_data: %s", nested)
                    return str(nested)
        logger.info("Resolved raw path: %s", cfg_path)
        return str(cfg_path)
    # Fallback to repo-local avenir-hku-web/kline_data/train_data
    repo_dir = Path(__file__).resolve().parents[1]
    fallback = repo_dir / "avenir-hku-web" / "kline_data" / "train_data"
    if fallback.exists() and any(p.suffix == ".parquet" for p in fallback.iterdir()):
        logger.info("Resolved raw path via fallback: %s", fallback)
        return str(fallback)
    raise FileNotFoundError(
        f"Data path not found. Tried: {cfg_path} and fallback: {fallback}. Update config.data.raw_path."
    )


def save_outputs(long_df: pd.DataFrame, cov_df: pd.DataFrame, out_dir: Path) -> IngestionOutputs:
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical_parquet = out_dir / "canonical_15m.parquet"
    coverage_csv = out_dir / "coverage_report.csv"

    long_df.to_parquet(canonical_parquet, engine="fastparquet", index=False)
    cov_df.to_csv(coverage_csv, index=False)
    logger.info("Wrote canonical table to %s", canonical_parquet)
    logger.info("Wrote coverage report to %s", coverage_csv)

    return IngestionOutputs(
        canonical_parquet_path=canonical_parquet, coverage_csv_path=coverage_csv
    )


def build_dataset(config_path: str) -> IngestionOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    raw_path_cfg = cfg["data"]["raw_path"]
    raw_path = resolve_raw_path(raw_path_cfg)
    start = cfg["data"]["start"]
    end = cfg["data"]["end"]
    artifacts_dir = Path(cfg["output"]["artifacts_dir"]) / "phase2"

    logger.info("Starting dataset build")
    (
        symbols,
        time_arr,
        open_arr,
        high_arr,
        low_arr,
        close_arr,
        vwap_arr,
        amount_arr,
        return_arr,
    ) = load_all_symbols(raw_path)

    long_df = assemble_long_table(
        symbols, time_arr, open_arr, high_arr, low_arr, close_arr, vwap_arr, amount_arr, return_arr
    )

    aligned = align_to_canonical_grid(long_df, start, end)
    aligned_no_na = aligned.dropna()

    truncated = right_edge_truncate(aligned_no_na)

    cov_df = compute_coverage(truncated)

    return save_outputs(truncated, cov_df, artifacts_dir)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Data ingestion and alignment")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()
    outputs = build_dataset(args.config)
    print(f"Wrote canonical table to: {outputs.canonical_parquet_path}")
    print(f"Wrote coverage report to: {outputs.coverage_csv_path}")


if __name__ == "__main__":
    cli()
