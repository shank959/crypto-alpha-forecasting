from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from common.logging_utils import get_logger
from metrics.metrics import daily_weighted_spearman
from models.data_utils import (
    build_cv_masks,
    compute_rank_tail_weights,
    load_full_features,
    select_feature_columns,
)

logger = get_logger(__name__)


@dataclass
class XGBConfig:
    params: dict
    early_stopping_rounds: int = 100
    num_boost_round: int = 2000
    target_col: str = "fwd_24h_return"
    prune_enable: bool = False
    prune_top_k: int = 300


def _aggregate_importance(booster: xgb.Booster) -> dict[str, float]:
    imp = booster.get_score(importance_type="gain")
    return {k: float(v) for k, v in imp.items()}


def _load_prior_topk(path: Path, top_k: int) -> list[str]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    keep = df.sort_values("gain", ascending=False)["feature"].head(top_k).tolist()
    return keep


def _write_importance(imp_list: list[dict[str, float]], out_path: Path) -> None:
    agg: dict[str, float] = {}
    for imp in imp_list:
        for k, v in imp.items():
            agg[k] = agg.get(k, 0.0) + float(v)
    df = pd.DataFrame({"feature": list(agg.keys()), "gain": list(agg.values())})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote feature importances to %s", out_path)


def train_xgb_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    cfg: XGBConfig,
    train_mask: pd.Series,
    val_mask: pd.Series,
    has_symbol: bool,
) -> tuple[dict, dict[str, float]]:
    # Build matrices
    X_train = df.loc[train_mask, feature_cols]
    y_train = df.loc[train_mask, cfg.target_col]
    X_val = df.loc[val_mask, feature_cols]
    y_val = df.loc[val_mask, cfg.target_col]
    w = compute_rank_tail_weights(
        df[cfg.target_col], df["datetime"]
    )  # weights aligned to full index

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w[train_mask])
    dvalid = xgb.DMatrix(X_val, label=y_val)

    watchlist = [(dtrain, "train"), (dvalid, "valid")]
    booster = xgb.train(
        {
            **{k: v for k, v in cfg.params.items() if k != "n_estimators"},
            **(
                {"eval_metric": cfg.params.get("eval_metric", "rmse")}
                if "eval_metric" not in cfg.params
                else {}
            ),
        },
        dtrain,
        num_boost_round=cfg.num_boost_round,
        evals=watchlist,
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose_eval=False,
    )
    val_pred = booster.predict(dvalid, iteration_range=(0, booster.best_iteration + 1))
    val_df_dict = {
        "datetime": df.loc[val_mask, "datetime"].values,
        cfg.target_col: y_val.values,
        "pred_xgb": val_pred,
    }
    if has_symbol:
        val_df_dict["symbol"] = df.loc[val_mask, "symbol"].values
    val_df = pd.DataFrame(val_df_dict)
    _, mean_ws = daily_weighted_spearman(val_df, cfg.target_col, "pred_xgb")
    logger.info("Fold weighted Spearman: %.5f (best_iteration=%d)", mean_ws, booster.best_iteration)
    imp = _aggregate_importance(booster)
    return {
        "model": booster,
        "val_df": val_df,
        "weighted_spearman": mean_ws,
        "best_iteration": booster.best_iteration,
    }, imp


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Train XGBoost regressor with rank-tail sample weights"
    )
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--data", type=str, default="artifacts/phase5/full_features.parquet")
    args = parser.parse_args()

    df_raw = load_full_features(args.data)
    feature_cols_all = select_feature_columns(df_raw)

    # Load params from config
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    xgb_params = cfg["model"]["xgb"]
    prune_cfg = cfg.get("features", {}).get("prune", {})
    xcfg = XGBConfig(
        params=xgb_params,
        early_stopping_rounds=100,
        num_boost_round=xgb_params.get("n_estimators", 2000),
        prune_enable=bool(prune_cfg.get("enable", False)),
        prune_top_k=int(prune_cfg.get("top_k", 300)),
    )

    imp_path = Path("artifacts") / "phase7" / "feature_importance.csv"
    feature_cols = feature_cols_all
    if xcfg.prune_enable:
        prior = _load_prior_topk(imp_path, xcfg.prune_top_k)
        if prior:
            feature_cols = [c for c in feature_cols_all if c in prior]
            logger.info(
                "Pruning enabled: using top-%d features (from prior importances)", len(feature_cols)
            )
        else:
            logger.warning(
                "Pruning enabled but no prior importances found at %s; using all features", imp_path
            )

    # Drop rows with any NaN across chosen features + target to comply with competition guidance
    has_symbol = "symbol" in df_raw.columns
    cols_for_train = [xcfg.target_col, *feature_cols, "datetime"] + (
        ["symbol"] if has_symbol else []
    )
    df = df_raw[cols_for_train].dropna().reset_index(drop=True)
    logger.info(
        "Training frame after dropna: rows=%d, features=%d, has_symbol=%s",
        len(df),
        len(feature_cols),
        has_symbol,
    )

    # Build folds on the cleaned frame
    folds = build_cv_masks(df, args.config)
    scores: list[float] = []
    imp_list: list[dict[str, float]] = []
    for _i, (train_mask, val_mask, name) in enumerate(folds, 1):
        logger.info("Training %s", name)
        res, imp = train_xgb_fold(df, feature_cols, xcfg, train_mask, val_mask, has_symbol)
        scores.append(res["weighted_spearman"])
        imp_list.append(imp)
        out_path = Path("artifacts") / "phase7" / f"oof_{name}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res["val_df"].to_parquet(out_path, engine="fastparquet", index=False)

    logger.info("Mean weighted Spearman across folds: %.5f", float(np.nanmean(np.array(scores))))
    _write_importance(imp_list, imp_path)


if __name__ == "__main__":
    cli()
