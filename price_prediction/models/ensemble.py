from __future__ import annotations

import argparse
import re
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


def _detect_market_regime(df: pd.DataFrame, lookback_days: int = 7) -> pd.Series:
    """
    Detect market regime based on volatility and momentum indicators.

    Returns regime state:
    0 = Stable (low volatility, consistent trends)
    1 = Transitional (medium volatility, mixed signals)
    2 = Stressed (high volatility, erratic patterns)
    """
    if "fwd_24h_return" not in df.columns:
        # Fallback to equal weighting if no target available
        return pd.Series(1, index=df.index)  # Default to transitional

    # Use 15-minute lookback window (4 * 24 * lookback_days)
    window = 4 * 24 * lookback_days

    # Regime indicators
    returns = df["fwd_24h_return"]

    # 1. Volatility regime (normalized by rolling mean)
    vol = returns.rolling(window, min_periods=window // 2).std()
    vol_ma = vol.rolling(window * 2, min_periods=window).mean()
    vol_ratio = vol / vol_ma.replace(0, np.nan)

    # 2. Momentum consistency (directional stability)
    momentum = returns.rolling(window // 2, min_periods=window // 4).mean()
    momentum_stability = 1.0 / (1.0 + momentum.rolling(window // 2).std().fillna(1.0))

    # 3. Tail risk (extreme return frequency)
    ret_abs = returns.abs()
    tail_threshold = ret_abs.rolling(window * 2, min_periods=window).quantile(0.95)
    tail_freq = (ret_abs > tail_threshold).rolling(window // 2, min_periods=window // 4).mean()

    # Composite regime score (higher = more stressed)
    regime_score = (
        0.4 * vol_ratio.fillna(1.0)
        + 0.3 * (1.0 - momentum_stability.fillna(0.5))
        + 0.3 * tail_freq.fillna(0.1)
    )

    # Classify regimes based on score thresholds
    conditions = [
        regime_score <= 0.3,  # Stable
        (regime_score > 0.3) & (regime_score <= 0.7),  # Transitional
        regime_score > 0.7,  # Stressed
    ]
    regime_labels = [0, 1, 2]

    return pd.Series(np.select(conditions, regime_labels, default=1), index=df.index)


def _extract_fold_performance(report_paths: list[Path]) -> dict[int, dict]:
    """Extract fold performance metrics from XGB report files."""
    fold_perf = {}

    for report_path in report_paths:
        try:
            # Extract fold number from path (e.g., fold_1, fold_2, etc.)
            fold_match = re.search(r"fold_(\d+)", str(report_path))
            if not fold_match:
                continue

            fold_num = int(fold_match.group(1))

            # Read report file
            content = report_path.read_text(encoding="utf-8")

            # Extract weighted spearman correlation
            spearman_match = re.search(r"daily weighted Spearman:\s*([-\d.]+)", content)
            if spearman_match:
                fold_perf[fold_num] = {"weighted_spearman": float(spearman_match.group(1))}

        except Exception as e:
            logger.warning(f"Could not parse fold performance from {report_path}: {e}")

    return fold_perf


def _dynamic_blend_percentiles(
    df: pd.DataFrame, weights: dict[str, float], fold_performance: dict[str, dict] = None
) -> pd.DataFrame:
    """
    Dynamic ensemble blending based on recent performance and market regime.

    Research-backed approach:
    1. Weight models based on recent validation performance
    2. Adjust weights based on current market regime
    3. Apply temporal decay to older fold performance
    """
    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if not pred_cols:
        raise ValueError("No prediction columns found to blend")

    # Compute per-timestamp percentiles for each prediction column
    for c in pred_cols:
        pcol = f"pct_{c}"
        df[pcol] = _percentile_within_timestamp(df, c)

    pct_cols = [f"pct_{c}" for c in pred_cols]

    # Base weights
    base_weights = np.array(
        [float(weights.get(c.replace("pred_", ""), 1.0)) for c in pred_cols], dtype=float
    )
    if base_weights.sum() <= 0:
        base_weights = np.ones_like(base_weights)

    # Detect market regime
    regime = _detect_market_regime(df, lookback_days=7)

    # Initialize dynamic weights array
    dynamic_weights = np.tile(base_weights.reshape(1, -1), (len(df), 1))

    # Apply performance-based weighting if fold performance available
    if fold_performance:
        for i, pred_col in enumerate(pred_cols):
            model_name = pred_col.replace("pred_", "")

            if model_name in fold_performance:
                perf_data = fold_performance[model_name]

                # Weight by recent performance (exponentially decay older folds)
                fold_weights = []
                total_decay = 0

                for fold_idx in sorted(perf_data.keys()):
                    fold_score = perf_data[fold_idx].get("weighted_spearman", 0.0)
                    decay_factor = 0.8 ** (
                        max(perf_data.keys()) - fold_idx
                    )  # Recent folds get higher weight
                    fold_weights.append(fold_score * decay_factor)
                    total_decay += decay_factor

                if total_decay > 0:
                    avg_performance = sum(fold_weights) / total_decay
                    # Normalize performance to [0.5, 1.5] range to avoid extreme weights
                    perf_multiplier = 0.5 + max(0, min(1.0, avg_performance))
                    dynamic_weights[:, i] *= perf_multiplier

    # Apply regime-based adjustments
    for idx in df.index:
        current_regime = regime.loc[idx]

        if current_regime == 0:  # Stable regime
            # Favor models with better momentum/trend following in stable periods
            # XGB typically better at trend following
            if "pred_xgb" in pred_cols:
                xgb_idx = pred_cols.index("pred_xgb")
                dynamic_weights[idx, xgb_idx] *= 1.2

        elif current_regime == 2:  # Stressed regime
            # Favor models with better volatility/risk handling in stressed periods
            # LGBM ranking often better at extreme conditions
            if "pred_lgbm" in pred_cols:
                lgbm_idx = pred_cols.index("pred_lgbm")
                dynamic_weights[idx, lgbm_idx] *= 1.3

        # Normalize weights for this timestamp
        row_sum = dynamic_weights[idx].sum()
        if row_sum > 0:
            dynamic_weights[idx] /= row_sum

    # Compute dynamic ensemble predictions
    pct_array = df[pct_cols].to_numpy()
    df["pred_ens"] = np.sum(pct_array * dynamic_weights, axis=1)

    # Add regime information for analysis
    df["regime_state"] = regime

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

    # Check if dynamic weighting is enabled
    ensemble_cfg = ecfg.config.get("ensemble", {})
    dynamic_cfg = ensemble_cfg.get("dynamic_weighting", {})
    use_dynamic = dynamic_cfg.get("enable", False)

    if use_dynamic:
        # Try to load fold performance data for dynamic weighting
        fold_performance = {}
        try:
            # Load XGB fold performance if available
            if xgb_dir.exists():
                xgb_reports = list(xgb_dir.glob("fold_*/report.txt"))
                if xgb_reports:
                    fold_performance["xgb"] = _extract_fold_performance(xgb_reports)

            # For now, use None for LGBM - can be extended later
            # fold_performance["lgbm"] = ...

        except Exception as e:
            logger.warning(f"Could not load fold performance data: {e}")
            fold_performance = {}

        # Use dynamic blending
        df = _dynamic_blend_percentiles(df, ecfg.weights, fold_performance)
        _, mean_ws_ens = daily_weighted_spearman(df, "fwd_24h_return", "pred_ens")
        eval_rows.append(
            f"Ensemble (dynamic-weighted) OOF daily weighted Spearman: {mean_ws_ens:.5f}"
        )

        # Report regime distribution
        if "regime_state" in df.columns:
            regime_dist = df["regime_state"].value_counts().sort_index()
            eval_rows.append(
                f"Regime distribution - Stable: {regime_dist.get(0, 0)}, Transitional: {regime_dist.get(1, 0)}, Stressed: {regime_dist.get(2, 0)}"
            )
    else:
        # Use static blending
        df = _blend_percentiles(df, ecfg.weights)
        _, mean_ws_ens = daily_weighted_spearman(df, "fwd_24h_return", "pred_ens")
        eval_rows.append(
            f"Ensemble (percentile-avg) OOF daily weighted Spearman: {mean_ws_ens:.5f}"
        )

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
