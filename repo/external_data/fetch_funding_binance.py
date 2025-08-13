from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd
import requests
import yaml

# Ensure project root on sys.path to import common.*
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)

BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def fetch_funding_binance(
    symbol: str, start_ms: int, end_ms: int, limit: int = 1000, pause_s: float = 0.2
) -> pd.DataFrame:
    """Fetch full funding rate history for a symbol within [start_ms, end_ms]."""
    rows: List[dict] = []
    cursor = start_ms
    while True:
        params = {
            "symbol": symbol,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": limit,
        }
        r = requests.get(BINANCE_FUNDING_URL, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        rows.extend(data)
        last_time = int(data[-1]["fundingTime"])  # ms
        next_cursor = last_time + 1
        if next_cursor > end_ms:
            break
        if len(data) < limit:
            break
        cursor = next_cursor
        time.sleep(pause_s)

    if not rows:
        return pd.DataFrame(columns=["symbol", "fundingTime", "fundingRate"])

    df = pd.DataFrame(rows)
    df["fundingTime"] = pd.to_numeric(df["fundingTime"], errors="coerce")
    df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str)
    return df[["symbol", "fundingTime", "fundingRate"]]


def load_canonical_index(canonical_path: Path) -> pd.DatetimeIndex:
    df = pd.read_parquet(
        canonical_path, engine="fastparquet", columns=["datetime"]
    )  # memory-friendly
    idx = pd.DatetimeIndex(pd.to_datetime(df["datetime"], utc=True).drop_duplicates()).sort_values()
    return idx


def align_funding_to_15m(df_funding: pd.DataFrame, idx_15m: pd.DatetimeIndex) -> pd.DataFrame:
    s = pd.to_datetime(df_funding["fundingTime"], unit="ms", utc=True)
    df = pd.DataFrame(
        {
            "datetime": s,
            "funding": df_funding["fundingRate"].astype(float),
            "symbol": df_funding["symbol"].astype(str),
        }
    ).sort_values("datetime")

    out_frames = []
    for sym, g in df.groupby("symbol"):
        g = g.set_index("datetime").sort_index()
        g = g.reindex(idx_15m, method="ffill")
        g = g.rename(columns={"funding": f"funding_{sym}"})
        out_frames.append(g[[f"funding_{sym}"]])

    if not out_frames:
        return pd.DataFrame(columns=["datetime", "funding"])

    wide = pd.concat(out_frames, axis=1)
    wide = wide.reset_index().rename(columns={"index": "datetime"})

    value_cols = [c for c in wide.columns if c.startswith("funding_")]
    wide["funding"] = wide[value_cols].mean(axis=1, skipna=True)

    out = wide[["datetime", "funding"]].copy()
    return out


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="fastparquet", index=False)
    logger.info("Saved %s rows=%d cols=%d", path, len(df), df.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Binance USDⓈ-M funding and align to 15m")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument(
        "--symbols", type=str, nargs="*", default=["BTCUSDT", "ETHUSDT"]
    )  # Binance perps
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    canonical_path = Path(cfg["output"]["artifacts_dir"]) / "phase2" / "canonical_15m.parquet"
    start_ms = int(pd.Timestamp(cfg["data"]["start"]).tz_localize("UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(cfg["data"]["end"]).tz_localize("UTC").timestamp() * 1000)

    logger.info("Time range ms: %d -> %d", start_ms, end_ms)

    all_records = []
    for sym in args.symbols:
        logger.info("Fetching funding for %s", sym)
        df_sym = fetch_funding_binance(sym, start_ms, end_ms)
        logger.info("%s records: %d", sym, len(df_sym))
        all_records.append(df_sym)

    if all_records:
        df_all = pd.concat(all_records, ignore_index=True)
    else:
        df_all = pd.DataFrame(columns=["symbol", "fundingTime", "fundingRate"])

    idx_15m = load_canonical_index(canonical_path)
    df_aligned = align_funding_to_15m(df_all, idx_15m)

    save_parquet(df_aligned, Path("external_data") / "funding.parquet")


if __name__ == "__main__":
    main()
