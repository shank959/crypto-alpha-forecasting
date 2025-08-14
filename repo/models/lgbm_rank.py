from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from cv.time_split import generate_time_folds
from metrics.metrics import daily_weighted_spearman
from models.data_utils import load_full_features, select_feature_columns


@dataclass
class LGBMConfig:
    params: dict
    early_stopping_rounds: int = 100
    num_boost_round: int = 2000
    target_col: str = "fwd_24h_return"


def _compute_group_sizes(datetimes_sorted: pd.Series) -> list[int]:
    # datetimes_sorted must be sorted by time; counts in order of appearance
    values = datetimes_sorted.to_numpy()
    if len(values) == 0:
        return []
    # Use numpy to compute run-length counts
    change = np.ones(len(values), dtype=bool)
    change[1:] = values[1:] != values[:-1]
    idx = np.flatnonzero(change)
    idx_end = np.append(idx[1:], len(values))
    counts = (idx_end - idx).tolist()
    return counts


def _load_cfg(cfg_path: str) -> tuple[LGBMConfig, Path]:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    params = cfg.get("model", {}).get("lgbm_rank", {})
    # Safe defaults if missing
    params.setdefault("objective", "lambdarank")
    params.setdefault("metric", "ndcg")
    params.setdefault("eval_at", [10, 20])
    params.setdefault("learning_rate", 0.03)
    params.setdefault("min_child_samples", 100)
    params.setdefault("reg_lambda", 1.0)
    params.setdefault("subsample", params.get("subsample", 0.8))
    params.setdefault("colsample_bytree", params.get("colsample_bytree", 0.8))

    out_dir = Path(cfg.get("output", {}).get("artifacts_dir", "./artifacts/"))
    out_dir = out_dir.joinpath("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    lc = LGBMConfig(params=params)
    return lc, out_dir


def _sort_by_datetime(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["datetime"]).reset_index(drop=True)


# Keep utility in case we want discrete ranks later


def _rank_within_timestamp(df: pd.DataFrame, target_col: str) -> pd.Series:
    # Larger label should indicate higher relevance for LambdaRank; using continuous labels preferred.
    # Convert to integer per-timestamp ranks with larger rank = higher relevance
    return df.groupby("datetime")[target_col].rank(method="first", ascending=True).astype(int)


def train_lambdarank_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    cfg: LGBMConfig,
    train_mask: pd.Series,
    val_mask: pd.Series,
    has_symbol: bool,
) -> tuple[dict, dict[str, float]]:
    # Prepare train/val frames sorted by datetime so groups are contiguous
    train_df = _sort_by_datetime(
        df.loc[
            train_mask,
            [*feature_cols, cfg.target_col, "datetime"] + (["symbol"] if has_symbol else []),
        ]
    )
    val_df = _sort_by_datetime(
        df.loc[
            val_mask,
            [*feature_cols, cfg.target_col, "datetime"] + (["symbol"] if has_symbol else []),
        ]
    )

    # Use continuous labels directly for LambdaRank (higher = more relevant)
    # Convert to integer per-timestamp ranks with larger rank = higher relevance
    train_labels = _rank_within_timestamp(train_df, cfg.target_col)
    val_labels = _rank_within_timestamp(val_df, cfg.target_col)
    X_train = train_df[feature_cols]
    y_train = train_labels
    X_val = val_df[feature_cols]
    y_val = val_labels

    group_train = _compute_group_sizes(train_df["datetime"])
    group_val = _compute_group_sizes(val_df["datetime"])

    ranker = lgb.LGBMRanker(**cfg.params)
    callbacks = [
        lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False),
        lgb.log_evaluation(period=0),
    ]
    ranker.fit(
        X_train,
        y_train,
        group=group_train,
        eval_set=[(X_val, y_val)],
        eval_group=[group_val],
        callbacks=callbacks,
    )

    # Evaluate using original continuous labels for Spearman
    val_pred = ranker.predict(X_val, raw_score=True)
    val_df_dict = {
        "datetime": val_df["datetime"].values,
        cfg.target_col: val_df[cfg.target_col].values,
        "pred_lgbm": val_pred,
    }
    if has_symbol:
        val_df_dict["symbol"] = val_df["symbol"].values
    val_eval_df = pd.DataFrame(val_df_dict)
    _, mean_ws = daily_weighted_spearman(val_eval_df, cfg.target_col, "pred_lgbm")

    # Importance (gain)
    booster = ranker.booster_
    feat_names = booster.feature_name()
    gains = booster.feature_importance(importance_type="gain")
    imp = {name: float(g) for name, g in zip(feat_names, gains, strict=False)}

    res = {
        "val_pred": val_pred,
        "val_eval_df": val_eval_df,
        "best_iteration": (
            int(ranker.best_iteration_)
            if getattr(ranker, "best_iteration_", None) is not None
            else None
        ),
        "mean_ws": float(mean_ws) if mean_ws is not None else np.nan,
    }
    return res, imp


def _random_param_samples(seed: int, n: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    space = {
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "num_leaves": [31, 63, 127],
        "max_depth": [4, 6, 8, -1],
        "n_estimators": [800, 1200, 2000, 3000],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.7, 0.85, 1.0],  # bagging_fraction
        "colsample_bytree": [0.7, 0.85, 1.0],  # feature_fraction alias
        "reg_alpha": [0.0, 0.5, 1.0],
        "reg_lambda": [0.0, 1.0, 2.0],
    }
    keys = list(space.keys())
    samples: list[dict[str, Any]] = []
    for _ in range(n):
        params = {k: rng.choice(space[k]) for k in keys}
        params["num_leaves"] = int(params["num_leaves"])
        params["max_depth"] = int(params["max_depth"]) if params["max_depth"] != -1 else -1
        params["n_estimators"] = int(params["n_estimators"])
        params["min_child_samples"] = int(params["min_child_samples"])
        # Fixed for ranking
        params["objective"] = "lambdarank"
        params.setdefault("metric", "ndcg")
        params.setdefault("eval_at", [10, 20])
        samples.append(params)
    return samples


def _evaluate_params_across_folds(
    df: pd.DataFrame,
    feature_cols: list[str],
    lc: LGBMConfig,
) -> float:
    has_symbol = "symbol" in df.columns
    folds = generate_time_folds(df, "datetime", args.config)
    scores: list[float] = []
    for fold in folds:
        res, _imp = train_lambdarank_fold(
            df, feature_cols, lc, fold.train_mask, fold.val_mask, has_symbol
        )
        scores.append(res["mean_ws"])
    return float(np.nanmean(np.array(scores)))


def cli() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM LambdaRank baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tune", action="store_true", help="Run randomized hyperparameter tuning")
    parser.add_argument("--tune-trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args_local = parser.parse_args()
    global args
    args = args_local

    lc, out_dir = _load_cfg(args.config)
    df_raw = load_full_features(args.data)
    feature_cols_all = select_feature_columns(df_raw, target_col=lc.target_col)
    # Prefer cross-sectional standardized features for ranking
    feature_cols_cs = [c for c in feature_cols_all if c.endswith("_cs")]
    feature_cols = feature_cols_cs if len(feature_cols_cs) >= 20 else feature_cols_all

    has_symbol = "symbol" in df_raw.columns
    cols_for_train = [lc.target_col, *feature_cols, "datetime"] + (["symbol"] if has_symbol else [])
    df = df_raw[cols_for_train].dropna().reset_index(drop=True)

    if args.tune:
        trials = _random_param_samples(args.seed, args.tune_trials)
        rows: list[dict[str, Any]] = []
        best_score = -1e9
        best_params: dict[str, Any] | None = None
        for i, p in enumerate(trials, 1):
            print(f"[TUNE {i}/{len(trials)}] Testing params: {json.dumps(p)}")
            lc_trial = LGBMConfig(params=p, early_stopping_rounds=lc.early_stopping_rounds)
            mean_ws = _evaluate_params_across_folds(df, feature_cols, lc_trial)
            rows.append({"trial": i, **p, "mean_ws": mean_ws})
            if mean_ws > best_score:
                best_score = mean_ws
                best_params = p.copy()
                print(f"New best: mean_ws={best_score:.5f} with params={json.dumps(best_params)}")
        res_df = pd.DataFrame(rows)
        res_csv = out_dir / "lgbm_rank_tuning.csv"
        res_df.to_csv(res_csv, index=False)
        best_yaml = out_dir / "lgbm_rank_best_params.yaml"
        with open(best_yaml, "w") as f:
            yaml.safe_dump({"lgbm_rank": best_params, "mean_ws": float(best_score)}, f)
        print(
            f"Tuning complete. Best mean_ws={best_score:.5f}. Results: {res_csv}, Best params: {best_yaml}"
        )
        return

    folds = generate_time_folds(df, "datetime", args.config)

    all_oof: list[pd.DataFrame] = []
    all_imps: list[dict[str, float]] = []
    for fold in folds:
        print(f"Training {fold.name}")
        res, imp = train_lambdarank_fold(
            df, feature_cols, lc, fold.train_mask, fold.val_mask, has_symbol
        )
        print(f"{fold.name} weighted Spearman: {res['mean_ws']:.5f}")
        all_oof.append(res["val_eval_df"])
        all_imps.append(imp)

    # Save OOF
    oof_df = pd.concat(all_oof, axis=0).reset_index(drop=True)
    oof_path = out_dir / "lgbm_rank_oof.parquet"
    oof_df.to_parquet(oof_path, index=False)
    print(f"Saved OOF predictions to {oof_path}")

    # Aggregate and save importance
    agg: dict[str, float] = {}
    for d in all_imps:
        for k, v in d.items():
            agg[k] = agg.get(k, 0.0) + float(v)
    imp_df = pd.DataFrame({"feature": list(agg.keys()), "gain": list(agg.values())})
    imp_df = imp_df.sort_values("gain", ascending=False)
    imp_path = out_dir / "lgbm_rank_importance.csv"
    imp_df.to_csv(imp_path, index=False)
    print(f"Saved feature importance to {imp_path}")


if __name__ == "__main__":
    cli()
