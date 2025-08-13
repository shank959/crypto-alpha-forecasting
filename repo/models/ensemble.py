from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.logging_utils import get_logger
from metrics.metrics import daily_weighted_spearman

logger = get_logger(__name__)


@dataclass
class EnsembleConfig:
    weights: dict[str, float]
    artifacts_dir: Path


def _load_cfg(cfg_path: str) -> EnsembleConfig:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    ens = cfg.get("ensemble", {}) or {}
    weights = ens.get("weights", {}) or {}
    out_dir = Path(cfg.get("output", {}).get("artifacts_dir", "./artifacts/"))
    return EnsembleConfig(weights=weights, artifacts_dir=out_dir)


def _read_xgb_oof(xgb_dir: Path) -> pd.DataFrame | None:
    if not xgb_dir.exists():
        logger.warning("XGB OOF directory does not exist: %s", xgb_dir)
        return None
    parts: list[pd.DataFrame] = []
    for p in sorted(xgb_dir.glob("oof_*.parquet")):
        try:
            parts.append(pd.read_parquet(p, engine="fastparquet"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read %s: %s", p, exc)
    if not parts:
        logger.warning("No XGB OOF files found under %s", xgb_dir)
        return None
    df = pd.concat(parts, axis=0, ignore_index=True)
    if "pred_xgb" not in df.columns:
        logger.error("XGB OOF missing 'pred_xgb' column")
        return None
    return df


def _read_lgbm_oof(paths_to_try: list[Path]) -> pd.DataFrame | None:
    for p in paths_to_try:
        if p.exists():
            try:
                df = pd.read_parquet(p, engine="fastparquet")
                if "pred_lgbm" in df.columns:
                    return df
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to read %s: %s", p, exc)
    # Try a broader search
    roots = {p.parent for p in paths_to_try if p.parent.exists()}
    for root in roots:
        for p in root.rglob("lgbm_rank_oof.parquet"):
            try:
                df = pd.read_parquet(p, engine="fastparquet")
                if "pred_lgbm" in df.columns:
                    return df
            except Exception:  # noqa: BLE001
                continue
    logger.warning(
        "No LightGBM OOF found at provided paths: %s", ", ".join(str(p) for p in paths_to_try)
    )
    return None


def _merge_oof(xgb_df: pd.DataFrame | None, lgbm_df: pd.DataFrame | None) -> pd.DataFrame:
    if xgb_df is None and lgbm_df is None:
        raise FileNotFoundError("No OOF predictions found for ensembling")

    def _key_cols(df: pd.DataFrame) -> list[str]:
        keys = ["datetime"]
        if "symbol" in df.columns:
            keys.append("symbol")
        return keys

    base: pd.DataFrame | None = None
    for df in [xgb_df, lgbm_df]:
        if df is None:
            continue
        cols_keep = [c for c in ["datetime", "symbol", "fwd_24h_return"] if c in df.columns]
        pred_cols = [c for c in df.columns if c.startswith("pred_")]
        slim = df[cols_keep + pred_cols].copy()
        if base is None:
            base = slim
        else:
            # Merge on available keys
            keys = list(set(_key_cols(base)) & set(_key_cols(slim)))
            if not keys:
                # Fallback to positional concat if keys missing
                base = pd.concat(
                    [base.reset_index(drop=True), slim[pred_cols].reset_index(drop=True)], axis=1
                )
            else:
                base = base.merge(slim, on=keys, how="inner")
    assert base is not None
    # Deduplicate potential duplicate target columns
    if "fwd_24h_return_x" in base.columns and "fwd_24h_return_y" in base.columns:
        base["fwd_24h_return"] = base["fwd_24h_return_x"].fillna(base["fwd_24h_return_y"])
        base = base.drop(columns=["fwd_24h_return_x", "fwd_24h_return_y"])
    return base


def _percentile_within_timestamp(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("datetime")[col].rank(pct=True, method="average")


def _blend_percentiles(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if not pred_cols:
        raise ValueError("No prediction columns found to blend")

    # Compute per-timestamp percentiles for each prediction column
    for c in pred_cols:
        pcol = f"pct_{c}"
        df[pcol] = _percentile_within_timestamp(df, c)

    pct_cols = [f"pct_{c}" for c in pred_cols]

    # Normalize weights for available columns
    w = np.array([float(weights.get(c.replace("pred_", ""), 1.0)) for c in pred_cols], dtype=float)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()

    df["pred_ens"] = np.average(df[pct_cols].to_numpy(), axis=1, weights=w)
    return df


def run_ensemble(
    cfg_path: str, xgb_oof_dir: str | None = None, lgbm_oof_path: str | None = None
) -> Path:
    ecfg = _load_cfg(cfg_path)

    # Locate OOF files
    xgb_dir = Path(xgb_oof_dir) if xgb_oof_dir else ecfg.artifacts_dir.joinpath("phase7")
    lgbm_paths = []
    if lgbm_oof_path:
        lgbm_paths.append(Path(lgbm_oof_path))
    # Common default
    lgbm_paths.append(ecfg.artifacts_dir.joinpath("models", "lgbm_rank_oof.parquet"))

    xgb_df = _read_xgb_oof(xgb_dir)
    lgbm_df = _read_lgbm_oof(lgbm_paths)

    df = _merge_oof(xgb_df, lgbm_df)

    # Evaluate individual models if present
    eval_rows: list[str] = []
    if "pred_xgb" in df.columns:
        _, mean_ws = daily_weighted_spearman(
            df.dropna(subset=["pred_xgb"]), "fwd_24h_return", "pred_xgb"
        )
        eval_rows.append(f"XGB OOF daily weighted Spearman: {mean_ws:.5f}")
    if "pred_lgbm" in df.columns:
        _, mean_ws = daily_weighted_spearman(
            df.dropna(subset=["pred_lgbm"]), "fwd_24h_return", "pred_lgbm"
        )
        eval_rows.append(f"LGBM OOF daily weighted Spearman: {mean_ws:.5f}")

    # Blend
    df = _blend_percentiles(df, ecfg.weights)
    _, mean_ws_ens = daily_weighted_spearman(df, "fwd_24h_return", "pred_ens")
    eval_rows.append(f"Ensemble (percentile-avg) OOF daily weighted Spearman: {mean_ws_ens:.5f}")

    out_dir = ecfg.artifacts_dir.joinpath("phase9")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir.joinpath("ensemble_oof.parquet")
    df.to_parquet(oof_path, engine="fastparquet", index=False)

    report_path = out_dir.joinpath("ensemble_report.txt")
    report_path.write_text("\n".join(eval_rows) + "\n", encoding="utf-8")

    logger.info("Wrote ensemble OOF to %s", oof_path)
    for line in eval_rows:
        logger.info(line)
    return oof_path


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Blend per-timestamp percentile predictions from multiple models"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--xgb_oof_dir",
        default=None,
        help="Directory containing XGB OOF parquet files (oof_*.parquet)",
    )
    parser.add_argument(
        "--lgbm_oof_path", default=None, help="Path to LightGBM OOF parquet (lgbm_rank_oof.parquet)"
    )
    args = parser.parse_args()
    run_ensemble(args.config, args.xgb_oof_dir, args.lgbm_oof_path)


if __name__ == "__main__":
    cli()
