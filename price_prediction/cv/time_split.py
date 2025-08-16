from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd
import yaml

from common.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class Fold:
    train_mask: pd.Series
    val_mask: pd.Series
    name: str


@dataclass
class FoldBoundary:
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def _parse_folds(cfg_path: str) -> tuple[list[FoldBoundary], int, int]:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    folds_cfg = cfg["cv"]["folds"]
    purge_hours = int(cfg["cv"].get("purge_hours", 24))
    embargo_hours = int(cfg["cv"].get("embargo_hours", 24))
    bounds: list[FoldBoundary] = []
    for _i, fold in enumerate(folds_cfg):
        bounds.append(
            FoldBoundary(
                train_end=pd.Timestamp(fold["train_end"], tz="UTC"),
                val_start=pd.Timestamp(fold["val_start"], tz="UTC"),
                val_end=pd.Timestamp(fold["val_end"], tz="UTC"),
            )
        )
    return bounds, purge_hours, embargo_hours


def generate_time_folds(
    df: pd.DataFrame,
    datetime_col: str,
    cfg_path: str,
) -> list[Fold]:
    """Generate time-based folds with purge and embargo.

    - Train window: up to fold.train_end inclusive, excluding [val_start - purge, val_end + embargo].
    - Validation window: [val_start, val_end] inclusive.
    """
    bounds, purge_hours, embargo_hours = _parse_folds(cfg_path)
    dt = pd.to_datetime(df[datetime_col], utc=True)
    folds: list[Fold] = []
    for i, b in enumerate(bounds, 1):
        val_mask = (dt >= b.val_start) & (dt <= b.val_end)
        purge_start = b.val_start - pd.Timedelta(hours=purge_hours)
        embargo_end = b.val_end + pd.Timedelta(hours=embargo_hours)
        train_core = dt <= b.train_end
        train_exclude = (dt >= purge_start) & (dt <= embargo_end)
        train_mask = train_core & (~train_exclude) & (~val_mask)
        folds.append(Fold(train_mask=train_mask, val_mask=val_mask, name=f"fold_{i}"))
        logger.info(
            "%s: train_end=%s, val=[%s..%s], purge_hours=%d, embargo_hours=%d, train=%d, val=%d",
            folds[-1].name,
            b.train_end.date(),
            b.val_start.date(),
            b.val_end.date(),
            purge_hours,
            embargo_hours,
            int(train_mask.sum()),
            int(val_mask.sum()),
        )
    return folds


def cli() -> None:
    parser = argparse.ArgumentParser(description="Time CV splitter with purge/embargo")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--data", type=str, default="artifacts/phase5/full_features.parquet")
    parser.add_argument("--datetime-col", type=str, default="datetime")
    args = parser.parse_args()
    df = pd.read_parquet(args.data, engine="fastparquet", columns=[args.datetime_col])
    folds = generate_time_folds(df, args.datetime_col, args.config)
    for f in folds:
        print(f"{f.name}: train={int(f.train_mask.sum())}, val={int(f.val_mask.sum())}")


if __name__ == "__main__":
    cli()
