from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from common.logging_utils import get_logger
from cv.time_split import generate_time_folds
from metrics.metrics import daily_weighted_spearman
from models.data_utils import load_full_features, select_feature_columns

logger = get_logger(__name__)


@dataclass
class LGBMRegConfig:
    params: dict
    early_stopping_rounds: int = 100
    num_boost_round: int = 3000
    target_col: str = "fwd_24h_return"


def _load_cfg(cfg_path: str) -> tuple[LGBMRegConfig, Path]:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    params = cfg.get("model", {}).get("lgbm_rank", {})  # Reuse lgbm_rank config

    # Safe defaults for regression
    params.setdefault("objective", "regression")
    params.setdefault("metric", "rmse")
    params.setdefault("learning_rate", 0.02)
    params.setdefault("num_leaves", 128)
    params.setdefault("max_depth", 8)
    params.setdefault("min_child_samples", 20)
    params.setdefault("subsample", 0.8)
    params.setdefault("colsample_bytree", 0.8)
    params.setdefault("reg_alpha", 1.0)
    params.setdefault("reg_lambda", 3.0)
    params.setdefault("boosting_type", "gbdt")
    params.setdefault("feature_fraction", 0.8)
    params.setdefault("bagging_fraction", 0.8)
    params.setdefault("bagging_freq", 5)
    params.setdefault("min_data_in_leaf", 15)
    params.setdefault("verbose", -1)
    params.setdefault("random_state", 42)

    # Remove ranking-specific parameters
    params.pop("eval_at", None)

    early_stopping = cfg.get("model", {}).get("lgbm_rank", {}).get("early_stopping_rounds", 100)
    num_boost_round = params.pop("n_estimators", 3000)

    lgbm_cfg = LGBMRegConfig(
        params=params,
        early_stopping_rounds=early_stopping,
        num_boost_round=num_boost_round,
    )
    artifacts_dir = Path(cfg["output"]["artifacts_dir"])
    return lgbm_cfg, artifacts_dir


def train_lgbm_reg_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    cfg: LGBMRegConfig,
    train_mask: pd.Series,
    val_mask: pd.Series,
    has_symbol: bool,
) -> tuple[dict, dict[str, float]]:
    """
    Train LGBM regression model for a single fold.

    Improvements over ranking approach:
    1. Use continuous target values (no ranking conversion)
    2. Add sample weights based on return magnitude
    3. Better regularization for crypto volatility
    """

    # Prepare data
    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()

    X_train = train_df[feature_cols]
    y_train = train_df[cfg.target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[cfg.target_col]

    # Add sample weights based on return magnitude (emphasize extreme returns)
    train_weights = np.abs(y_train) + 0.01  # Small constant to avoid zero weights
    train_weights = train_weights / train_weights.mean()  # Normalize

    # Create datasets
    train_data = lgb.Dataset(
        X_train, label=y_train, weight=train_weights, feature_name=feature_cols
    )
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data, feature_name=feature_cols)

    # Train model
    callbacks = [
        lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False),
        lgb.log_evaluation(period=0),
    ]

    model = lgb.train(
        cfg.params,
        train_data,
        num_boost_round=cfg.num_boost_round,
        valid_sets=[train_data, val_data],
        valid_names=["train", "valid"],
        callbacks=callbacks,
    )

    # Evaluate
    val_pred = model.predict(X_val, num_iteration=model.best_iteration)
    val_df_dict = {
        "datetime": val_df["datetime"].values,
        cfg.target_col: y_val.values,
        "pred_lgbm": val_pred,
    }
    if has_symbol:
        val_df_dict["symbol"] = val_df["symbol"].values
    val_eval_df = pd.DataFrame(val_df_dict)

    _, mean_ws = daily_weighted_spearman(val_eval_df, cfg.target_col, "pred_lgbm")

    # Feature importance
    feat_names = model.feature_name()
    gains = model.feature_importance(importance_type="gain")
    imp = {name: float(g) for name, g in zip(feat_names, gains, strict=False)}

    res = {
        "val_pred": val_pred,
        "val_eval_df": val_eval_df,
        "best_iteration": model.best_iteration if hasattr(model, "best_iteration") else None,
        "mean_ws": float(mean_ws) if mean_ws is not None else np.nan,
        "model": model,
    }
    return res, imp


def run_lgbm_regression_cv(cfg_path: str) -> Path:
    """Run LGBM regression with improved cross-validation."""

    cfg, artifacts_dir = _load_cfg(cfg_path)
    logger.info("Loading features for LGBM regression...")

    # Load data
    df, has_symbol = load_full_features(artifacts_dir)
    feature_cols = select_feature_columns(df, exclude_targets=True)

    logger.info(f"Using {len(feature_cols)} features for LGBM regression")
    logger.info(f"Data shape: {df.shape}")

    # Generate folds
    folds = generate_time_folds(df, "datetime", cfg_path)
    logger.info(f"Generated {len(folds)} CV folds")

    # Train folds
    all_val_dfs = []
    all_importances = []
    fold_reports = []

    for i, fold in enumerate(folds, 1):
        logger.info(f"Training LGBM regression fold {i}/{len(folds)}")

        res, imp = train_lgbm_reg_fold(
            df, feature_cols, cfg, fold.train_mask, fold.val_mask, has_symbol
        )

        all_val_dfs.append(res["val_eval_df"])
        all_importances.append(imp)

        fold_report = {
            "fold": i,
            "train_samples": int(fold.train_mask.sum()),
            "val_samples": int(fold.val_mask.sum()),
            "best_iteration": res["best_iteration"],
            "weighted_spearman": res["mean_ws"],
        }
        fold_reports.append(fold_report)

        logger.info(f"Fold {i}: Weighted Spearman = {res['mean_ws']:.5f}")

    # Combine results
    oof_df = pd.concat(all_val_dfs, ignore_index=True)

    # Overall evaluation
    _, overall_ws = daily_weighted_spearman(oof_df, cfg.target_col, "pred_lgbm")
    logger.info(f"Overall LGBM regression weighted Spearman: {overall_ws:.5f}")

    # Aggregate importance
    all_features = set()
    for imp in all_importances:
        all_features.update(imp.keys())

    agg_imp = {}
    for feat in all_features:
        values = [imp.get(feat, 0.0) for imp in all_importances]
        agg_imp[feat] = sum(values) / len(values)

    # Save results
    out_dir = artifacts_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    oof_path = out_dir / "lgbm_reg_oof.parquet"
    oof_df.to_parquet(oof_path, engine="fastparquet", index=False)

    imp_path = out_dir / "lgbm_reg_importance.json"
    with open(imp_path, "w") as f:
        json.dump(agg_imp, f, indent=2)

    # Report
    report_lines = [
        "LGBM Regression Cross-Validation Report",
        "=" * 50,
        f"Overall OOF daily weighted Spearman: {overall_ws:.5f}",
        "",
        "Per-fold results:",
    ]

    for fold_report in fold_reports:
        report_lines.append(
            f"Fold {fold_report['fold']}: "
            f"WS={fold_report['weighted_spearman']:.5f}, "
            f"best_iter={fold_report['best_iteration']}, "
            f"train_n={fold_report['train_samples']}, "
            f"val_n={fold_report['val_samples']}"
        )

    report_lines.extend(
        [
            "",
            "Top 10 most important features:",
        ]
    )

    sorted_imp = sorted(agg_imp.items(), key=lambda x: x[1], reverse=True)
    for feat, importance in sorted_imp[:10]:
        report_lines.append(f"  {feat}: {importance:.2f}")

    report_path = out_dir / "lgbm_reg_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    logger.info(f"LGBM regression OOF saved to: {oof_path}")
    logger.info(f"LGBM regression report saved to: {report_path}")

    return oof_path


def cli() -> None:
    parser = argparse.ArgumentParser(description="Train LGBM regression model")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()

    run_lgbm_regression_cv(args.config)


if __name__ == "__main__":
    cli()
