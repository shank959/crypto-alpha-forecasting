from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from common.logging_utils import get_logger
from metrics.metrics import daily_weighted_spearman
from models.data_utils import build_cv_masks, compute_rank_tail_weights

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
    imp = _aggregate_importance(booster)
    return {
        "model": booster,
        "val_df": val_df,
        "weighted_spearman": float(mean_ws) if mean_ws is not None else np.nan,
        "best_iteration": int(booster.best_iteration),
    }, imp


def _resolve_data_source(path_str: str) -> tuple[str, Path]:
    p = Path(path_str)
    if p.is_file():
        return ("file", p)
    # Prefer consolidated file
    cand = p / "full_features.parquet"
    if cand.exists():
        return ("file", cand)
    # Support parts directory
    parts_dir = p / "full_parts"
    if parts_dir.exists():
        return ("parts", parts_dir)
    raise FileNotFoundError(f"Could not resolve data source from: {path_str}")


def _infer_feature_columns_from_schema(columns: list[str], target_col: str) -> list[str]:
    exclude = {"datetime", "symbol", target_col, "date"}
    cols = [c for c in columns if c not in exclude]
    cs_cols = [c for c in cols if c.endswith("_cs")]
    return cs_cols if len(cs_cols) >= 50 else cols


def _load_df_selected_columns(
    kind: str, src: Path, feature_cols: list[str], include_symbol: bool
) -> pd.DataFrame:
    base_cols = ["fwd_24h_return", "datetime"]
    read_cols = base_cols + feature_cols + (["symbol"] if include_symbol else [])
    if kind == "file":
        df = pd.read_parquet(src, engine="fastparquet", columns=read_cols)
    else:
        parts = sorted(src.glob("full_part_*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No parts found in {src}")
        dfs = []
        for fp in parts:
            dfs.append(pd.read_parquet(fp, engine="fastparquet", columns=read_cols))
        df = pd.concat(dfs, axis=0, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    # Downcast floats to reduce memory
    for c in feature_cols + ["fwd_24h_return"]:
        if c in df.columns and pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float32")
    return df


def _evaluate_params_across_folds(
    df: pd.DataFrame,
    feature_cols: list[str],
    include_symbol: bool,
    base_cfg: XGBConfig,
    params_override: dict[str, Any],
) -> tuple[float, list[int]]:
    cfg = XGBConfig(
        params={**base_cfg.params, **params_override},
        early_stopping_rounds=base_cfg.early_stopping_rounds,
        num_boost_round=params_override.get(
            "n_estimators", base_cfg.params.get("n_estimators", base_cfg.num_boost_round)
        ),
        target_col=base_cfg.target_col,
        prune_enable=False,
    )
    folds = build_cv_masks(df, args.config)
    scores: list[float] = []
    best_iters: list[int] = []
    for train_mask, val_mask, _name in [(f[0], f[1], f[2]) for f in folds]:
        res, _imp = train_xgb_fold(df, feature_cols, cfg, train_mask, val_mask, include_symbol)
        scores.append(res["weighted_spearman"])
        best_iters.append(res["best_iteration"])
    return float(np.nanmean(np.array(scores))), best_iters


def _random_param_samples(seed: int, n: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    space = {
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "max_depth": [4, 6, 8],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_alpha": [0.0, 0.5, 1.0],
        "reg_lambda": [1.0, 2.0, 4.0],
        "n_estimators": [800, 1200, 2000, 3000],
    }
    keys = list(space.keys())
    samples: list[dict[str, Any]] = []
    for _ in range(n):
        params = {k: rng.choice(space[k]) for k in keys}
        # XGB requires integers for these
        params["max_depth"] = int(params["max_depth"])
        params["min_child_weight"] = int(params["min_child_weight"])
        params["n_estimators"] = int(params["n_estimators"])
        samples.append(params)
    return samples


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Train XGBoost regressor with rank-tail sample weights"
    )
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--data", type=str, default="artifacts/phase5/full_features.parquet")
    parser.add_argument("--tune", action="store_true", help="Run randomized hyperparameter tuning")
    parser.add_argument("--tune-trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args_local = parser.parse_args()
    global args
    args = args_local

    kind, src = _resolve_data_source(args.data)

    # Determine schema/columns
    all_cols: list[str]
    include_symbol = False
    try:
        import fastparquet  # type: ignore

        if kind == "file":
            pf = fastparquet.ParquetFile(str(src))
        else:
            # Inspect first part for schema
            first = sorted(src.glob("full_part_*.parquet"))[0]
            pf = fastparquet.ParquetFile(str(first))
        all_cols = list(pf.columns)
        include_symbol = "symbol" in all_cols
    except Exception:
        # Fallback: read minimal columns to construct schema
        if kind == "file":
            tmp = pd.read_parquet(src, engine="fastparquet")
        else:
            first = sorted(src.glob("full_part_*.parquet"))[0]
            tmp = pd.read_parquet(first, engine="fastparquet")
        all_cols = list(tmp.columns)
        include_symbol = "symbol" in tmp.columns
        del tmp

    feature_cols = _infer_feature_columns_from_schema(all_cols, target_col="fwd_24h_return")

    df = _load_df_selected_columns(kind, src, feature_cols, include_symbol)
    # Ensure XGBoost gets only numeric features (drop accidental datetime/object columns like 'date')
    numeric_feature_cols = [
        c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if len(numeric_feature_cols) != len(feature_cols):
        dropped = sorted(set(feature_cols) - set(numeric_feature_cols))
        if dropped:
            logger.info("Dropping non-numeric feature columns: %s", ", ".join(dropped))
        feature_cols = numeric_feature_cols

    logger.info(
        "Selected %d features (cs_only=%s)",
        len(feature_cols),
        all(c.endswith("_cs") for c in feature_cols) and len(feature_cols) > 0,
    )

    # Load params from config
    import yaml

    with open(args.config) as f:
        cfg_all = yaml.safe_load(f)
    xgb_params = cfg_all["model"]["xgb"].copy()
    prune_cfg = cfg_all.get("features", {}).get("prune", {})
    base_cfg = XGBConfig(
        params=xgb_params,
        early_stopping_rounds=100,
        num_boost_round=xgb_params.get("n_estimators", 2000),
        prune_enable=bool(prune_cfg.get("enable", False)),
        prune_top_k=int(prune_cfg.get("top_k", 300)),
    )

    if args.tune:
        out_dir = Path("artifacts") / "phase7"
        out_dir.mkdir(parents=True, exist_ok=True)
        trials = _random_param_samples(args.seed, args.tune_trials)
        rows = []
        best_score = -1e9
        best_params = None
        for i, p in enumerate(trials, 1):
            logger.info("[TUNE %d/%d] Testing params: %s", i, len(trials), json.dumps(p))
            score, best_iters = _evaluate_params_across_folds(
                df, feature_cols, include_symbol, base_cfg, p
            )
            rows.append({"trial": i, **p, "mean_ws": score, "best_iters": json.dumps(best_iters)})
            if score > best_score:
                best_score = score
                best_params = p.copy()
                logger.info(
                    "New best: mean_ws=%.5f with params=%s", best_score, json.dumps(best_params)
                )
        res_df = pd.DataFrame(rows)
        res_csv = out_dir / "xgb_tuning.csv"
        res_df.to_csv(res_csv, index=False)
        best_yaml = out_dir / "xgb_best_params.yaml"
        with open(best_yaml, "w") as f:
            import yaml as _yaml

            _yaml.safe_dump({"xgb": best_params, "mean_ws": float(best_score)}, f)
        logger.info(
            "Tuning complete. Best mean_ws=%.5f. Results: %s, Best params: %s",
            best_score,
            res_csv,
            best_yaml,
        )
        return

    # Regular training path
    imp_path = Path("artifacts") / "phase7" / "feature_importance.csv"
    models_dir = Path("artifacts") / "phase7" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Persist feature columns once for inference
    (models_dir / "feature_cols.json").write_text(json.dumps(feature_cols), encoding="utf-8")
    meta: dict[str, Any] = {}

    if base_cfg.prune_enable:
        prior = _load_prior_topk(imp_path, base_cfg.prune_top_k)
        if prior:
            feature_cols = [c for c in feature_cols if c in prior]
            logger.info(
                "Pruning enabled: using top-%d features (from prior importances)", len(feature_cols)
            )
        else:
            logger.warning(
                "Pruning enabled but no prior importances found at %s; using current selection",
                imp_path,
            )

    # Drop rows with any NaN across chosen features + target
    cols_for_train = ["fwd_24h_return", *feature_cols, "datetime"] + (
        ["symbol"] if include_symbol else []
    )
    df = df[cols_for_train].dropna().reset_index(drop=True)
    logger.info(
        "Training frame after dropna: rows=%d, features=%d, has_symbol=%s",
        len(df),
        len(feature_cols),
        include_symbol,
    )

    # Build folds on the cleaned frame
    folds = build_cv_masks(df, args.config)
    scores: list[float] = []
    imp_list: list[dict[str, float]] = []
    for _i, (train_mask, val_mask, name) in enumerate(folds, 1):
        logger.info("Training %s", name)
        res, imp = train_xgb_fold(df, feature_cols, base_cfg, train_mask, val_mask, include_symbol)
        scores.append(res["weighted_spearman"])
        imp_list.append(imp)
        out_path = Path("artifacts") / "phase7" / f"oof_{name}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res["val_df"].to_parquet(out_path, engine="fastparquet", index=False)
        # Persist model
        fold_model_path = models_dir / f"xgb_{name}.json"
        res["model"].save_model(str(fold_model_path))
        meta[name] = {"best_iteration": res["best_iteration"]}

    # Save meta
    (models_dir / "xgb_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    logger.info("Mean weighted Spearman across folds: %.5f", float(np.nanmean(np.array(scores))))
    _write_importance(imp_list, imp_path)


if __name__ == "__main__":
    cli()
