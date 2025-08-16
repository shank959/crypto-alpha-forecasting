from __future__ import annotations

import argparse
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import yaml

from common.logging_utils import get_logger

logger = get_logger(__name__)

FNG_API = "https://api.alternative.me/fng/"
STOOQ_VIX_CSV = "https://stooq.com/q/d/l/?s=^vix&i=d"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def fetch_fear_greed(start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    logger.info("Fetching Fear & Greed index from Alternative.me API")
    params = {"format": "json", "limit": 5000}
    r = requests.get(FNG_API, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()["data"]
    df = pd.DataFrame(data)
    # API returns 'timestamp' (unix) and 'value' (string)
    df["datetime"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True)
    df["fg_index"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["datetime", "fg_index"]].sort_values("datetime")
    if start:
        df = df[df["datetime"] >= parse_date(start)]
    if end:
        df = df[df["datetime"] <= parse_date(end)]
    # Consolidate to one per calendar day
    df["date"] = df["datetime"].dt.floor("D")
    df = df.groupby("date", as_index=False)["fg_index"].last()
    logger.info("Fetched %d daily Fear & Greed records", len(df))
    return df


def fetch_vix(start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    logger.info("Fetching VIX daily from Stooq")
    r = requests.get(STOOQ_VIX_CSV, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    # Columns: Date, Open, High, Low, Close, Volume
    df.rename(columns={"Date": "date", "Close": "vix"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    out = df[["date", "vix"]].dropna().sort_values("date")
    if start:
        out = out[out["date"] >= parse_date(start)]
    if end:
        out = out[out["date"] <= parse_date(end)]
    logger.info("Fetched %d daily VIX records", len(out))
    return out


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_parquet(path, engine="fastparquet", index=False)
    logger.info("Saved %s (%d rows, %d cols)", path, len(df), df.shape[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch external datasets and cache as parquet")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ext_dir = Path(cfg["data"]["external_path"]).resolve()

    # Fear & Greed (daily)
    try:
        fg_df = fetch_fear_greed(
            args.start or cfg["data"].get("start"), args.end or cfg["data"].get("end")
        )
        save_parquet(fg_df, ext_dir / "fear_greed.parquet")
    except Exception as exc:
        logger.warning("Fear & Greed fetch failed: %s", exc)

    # VIX (daily)
    try:
        vix_df = fetch_vix(
            args.start or cfg["data"].get("start"), args.end or cfg["data"].get("end")
        )
        save_parquet(vix_df, ext_dir / "vix.parquet")
    except Exception as exc:
        logger.warning("VIX fetch failed: %s", exc)

    logger.info("External fetch complete")


if __name__ == "__main__":
    main()
