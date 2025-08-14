from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from common.logging_utils import get_logger

logger = get_logger(__name__)


def _resolve_features_path(path_str: str) -> tuple[str, Path]:
    p = Path(path_str)
    if p.is_file():
        return ("file", p)
    cand = p / "full_features.parquet"
    if cand.exists():
        return ("file", cand)
    parts_dir = p / "full_parts"
    if parts_dir.exists():
        return ("parts", parts_dir)
    raise FileNotFoundError(f"Could not resolve features from: {path_str}")


def _schema_columns(kind: str, src: Path) -> list[str]:
    try:
        import fastparquet  # type: ignore

        if kind == "file":
            pf = fastparquet.ParquetFile(str(src))
        else:
            first = sorted(src.glob("full_part_*.parquet"))[0]
            pf = fastparquet.ParquetFile(str(first))
        return list(pf.columns)
    except Exception:
        if kind == "file":
            tmp = pd.read_parquet(src, engine="fastparquet")
        else:
            first = sorted(src.glob("full_part_*.parquet"))[0]
            tmp = pd.read_parquet(first, engine="fastparquet")
        cols = list(tmp.columns)
        del tmp
        return cols


def _infer_feature_cols(all_cols: list[str], target_col: str = "fwd_24h_return") -> list[str]:
    exclude = {"datetime", "symbol", target_col, "date"}
    cols = [c for c in all_cols if c not in exclude]
    cs_cols = [c for c in cols if c.endswith("_cs")]
    return cs_cols if len(cs_cols) >= 50 else cols


def _load_df(kind: str, src: Path, feature_cols: list[str], include_symbol: bool) -> pd.DataFrame:
    base = ["fwd_24h_return", "datetime"]
    use_cols = base + feature_cols + (["symbol"] if include_symbol else [])
    if kind == "file":
        df = pd.read_parquet(src, engine="fastparquet", columns=use_cols)
    else:
        dfs = []
        for fp in sorted(src.glob("full_part_*.parquet")):
            dfs.append(pd.read_parquet(fp, engine="fastparquet", columns=use_cols))
        df = pd.concat(dfs, axis=0, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for c in feature_cols + ["fwd_24h_return"]:
        if c in df.columns and pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float32")
    return df


def _load_submission_ids(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "id" not in df.columns:
        raise ValueError("submission id file must contain 'id' column")
    return df[["id"]].copy()


def _split_id(id_str: str) -> tuple[pd.Timestamp, str]:
    ts_str, sym = id_str.rsplit("_", 1)
    dt = pd.to_datetime(ts_str, utc=True)
    return dt, sym


def _build_submission_frame(ids_df: pd.DataFrame) -> pd.DataFrame:
    parts = ids_df["id"].apply(_split_id)
    dt = parts.apply(lambda t: t[0])
    sym = parts.apply(lambda t: t[1])
    out = pd.DataFrame({"id": ids_df["id"], "datetime": dt, "symbol": sym})
    return out


def _avg_xgb_fold_predictions(df_feat: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    models_dir = Path("artifacts") / "phase7" / "models"
    meta_path = models_dir / "xgb_meta.json"
    feat_path = models_dir / "feature_cols.json"
    if not meta_path.exists() or not feat_path.exists():
        raise FileNotFoundError(
            "Missing saved fold models or feature_cols.json. Re-run `make train_xgb` first."
        )
    meta = json.loads(meta_path.read_text())
    preds_sum = np.zeros(len(df_feat), dtype=np.float32)
    n = 0
    dtest = xgb.DMatrix(df_feat[feature_cols])
    for fold_name, info in meta.items():
        model_path = models_dir / f"xgb_{fold_name}.json"
        if not model_path.exists():
            continue
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        best_it = int(info.get("best_iteration", 0))
        if best_it > 0:
            preds = booster.predict(dtest, iteration_range=(0, best_it + 1))
        else:
            preds = booster.predict(dtest)
        preds_sum += preds.astype(np.float32)
        n += 1
    if n == 0:
        raise FileNotFoundError("No fold boosters found matching meta entries")
    return preds_sum / n


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Generate submission CSV by averaging CV fold models"
    )
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--data", type=str, default="artifacts/phase5")
    parser.add_argument("--submission-id", type=str, default="avenir-hku-web/submission_id.csv")
    parser.add_argument("--out", type=str, default="submission_team.csv")
    parser.add_argument("--model", type=str, default="xgb", choices=["xgb"])  # fold-avg XGB only
    args = parser.parse_args()

    # Resolve features and schema
    kind, src = _resolve_features_path(args.data)
    all_cols = _schema_columns(kind, src)
    include_symbol = "symbol" in all_cols

    # Prefer saved feature columns from training
    models_dir = Path("artifacts") / "phase7" / "models"
    feat_path = models_dir / "feature_cols.json"
    if feat_path.exists():
        feature_cols = json.loads(feat_path.read_text())
    else:
        feature_cols = _infer_feature_cols(all_cols, target_col="fwd_24h_return")

    # Load features
    df_all = _load_df(kind, src, feature_cols, include_symbol)

    # Keep only numeric features
    feature_cols = [
        c for c in feature_cols if c in df_all.columns and pd.api.types.is_numeric_dtype(df_all[c])
    ]

    # Prepare submission ids
    sub_path = Path(args.submission_id)
    ids_df = _load_submission_ids(sub_path)
    sub_idx = _build_submission_frame(ids_df)

    # Merge features for those ids
    key_cols = ["datetime", "symbol"] if include_symbol else ["datetime"]
    df_join = sub_idx.merge(
        df_all[key_cols + feature_cols + ["fwd_24h_return"]], on=key_cols, how="left"
    )

    # Predict using averaged fold models where features are present
    has_feat = df_join[feature_cols].notna().all(axis=1)
    preds = np.zeros(len(df_join), dtype=np.float32)
    if has_feat.any():
        preds[has_feat.values] = _avg_xgb_fold_predictions(
            df_join.loc[has_feat, feature_cols + []], feature_cols
        )

    # Build final submission
    out_df = pd.DataFrame({"id": sub_idx["id"], "predict_return": preds})
    missing = int((~has_feat).sum())
    if missing:
        logger.warning("Filled %d missing predictions with 0", missing)

    out_path = Path(args.out)
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote submission to %s (rows=%d)", out_path, len(out_df))


if __name__ == "__main__":
    cli()
