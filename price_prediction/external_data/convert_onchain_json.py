from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert on-chain JSON metrics to parquet (BTC)")
    p.add_argument("--config", type=str, default="config/run.yaml", help="Path to config YAML")
    p.add_argument(
        "--src_dir",
        type=str,
        default="external_data/on-chain-metrics",
        help="Directory containing JSON metric files",
    )
    p.add_argument(
        "--dst_dir",
        type=str,
        default="external_data/external_datasets",
        help="Output directory for parquet files",
    )
    return p.parse_args()


def load_config_dates(cfg_path: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    start = pd.Timestamp(cfg["data"]["start"], tz="UTC")
    end = pd.Timestamp(cfg["data"]["end"], tz="UTC")
    return start, end


def detect_series_keys(obj: Dict) -> List[str]:
    keys: List[str] = []
    for k, v in obj.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and ("x" in v[0] and "y" in v[0]):
            keys.append(k)
    return keys


def metric_name_from_filename(filename: str) -> str:
    lower = filename.lower()
    if "unique" in lower:
        return "unique_addresses"
    if "transactions" in lower:
        return "confirmed_transactions"
    if "mvrv" in lower or "realised" in lower or "realized" in lower:
        return "mvrv"
    return "unknown"


def column_name(metric_name: str) -> str:
    if metric_name == "unique_addresses":
        return "ext_btc_unique_addresses"
    if metric_name == "confirmed_transactions":
        return "ext_btc_confirmed_transactions"
    if metric_name == "mvrv":
        return "ext_btc_mvrv"
    return f"ext_btc_{metric_name}"


def convert_json_file(
    json_path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> Optional[Tuple[pd.DataFrame, str]]:
    try:
        data = json.loads(json_path.read_text())
    except Exception as e:
        print(f"Failed to read {json_path}: {e}")
        return None

    series_keys = detect_series_keys(data)
    if not series_keys:
        print(f"No time series found in {json_path}")
        return None

    # Prefer the specific metric over market-price
    metric_key = None
    preferred_order = [
        "n-unique-addresses",
        "n-transactions",
        "mvrv",
        "market-value-to-realised-value",
        "market-value-to-realized-value",
    ]
    for pref in preferred_order:
        if pref in series_keys:
            metric_key = pref
            break
    if metric_key is None:
        # Fallback: first non market-price key
        non_market = [k for k in series_keys if k != "market-price"]
        metric_key = non_market[0] if non_market else series_keys[0]

    metric = metric_name_from_filename(json_path.name)
    col = column_name(metric)

    rows = data.get(metric_key, [])
    df = pd.DataFrame(rows)
    if not {"x", "y"}.issubset(df.columns):
        print(f"Series {metric_key} in {json_path} lacks x/y columns")
        return None

    # Convert x epoch ms -> UTC datetime
    x = pd.to_numeric(df["x"], errors="coerce")
    unit = "ms" if pd.to_numeric(x, errors="coerce").max() and x.max() > 1e11 else "s"
    df["datetime"] = pd.to_datetime(x, unit=unit, utc=True)
    df[col] = pd.to_numeric(df["y"], errors="coerce")
    out = df[["datetime", col]].dropna(subset=["datetime"]).sort_values("datetime")
    # Clip to training window
    out = out[(out["datetime"] >= start) & (out["datetime"] <= end)]
    # Drop duplicates, keep last
    out = out.drop_duplicates(subset=["datetime"], keep="last")

    if not out["datetime"].is_monotonic_increasing:
        out = out.sort_values("datetime")
    print(f"{json_path.name} → {len(out)} rows in window [{start.date()},{end.date()}]")
    return out, col


def main() -> int:
    args = parse_args()
    start, end = load_config_dates(args.config)
    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in src_dir.glob("*.json")])
    if not files:
        print(f"No JSON files found in {src_dir}")
        return 1

    written = 0
    for fp_json in files:
        conv = convert_json_file(fp_json, start, end)
        if conv is None:
            continue
        df, col = conv
        base = col.replace("ext_btc_", "btc_")
        out_path = dst_dir / f"{base}.parquet"
        df.to_parquet(out_path, engine="fastparquet", index=False)
        print(f"Wrote {out_path} ({len(df)} rows, col={col})")
        written += 1

    if written == 0:
        print("No metrics written.")
        return 1
    print(f"Done. Metrics written: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
