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
    # If the provided path is an explicit file, honor it
    if p.is_file():
        return ("file", p)
    # Prefer reading from parts if both exist to avoid partial single-file issues
    parts_dir = p / "full_parts"
    if parts_dir.exists():
        return ("parts", parts_dir)
    cand = p / "full_features.parquet"
    if cand.exists():
        return ("file", cand)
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
    return cs_cols if len(cs_cols) >= 20 else cols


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


def _load_xgb_boosters() -> list[tuple[xgb.Booster, int]]:
    models_dir = Path("artifacts") / "phase7" / "models"
    meta_path = models_dir / "xgb_meta.json"
    feat_path = models_dir / "feature_cols.json"
    if not meta_path.exists() or not feat_path.exists():
        raise FileNotFoundError(
            "Missing saved fold models or feature_cols.json. Re-run `make train_xgb` first."
        )
    meta = json.loads(meta_path.read_text())
    boosters: list[tuple[xgb.Booster, int]] = []
    for fold_name, info in meta.items():
        model_path = models_dir / f"xgb_{fold_name}.json"
        if not model_path.exists():
            continue
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        best_it = int(info.get("best_iteration", 0))
        boosters.append((booster, best_it))
    if not boosters:
        raise FileNotFoundError("No fold boosters found matching meta entries")
    return boosters


def _predict_avg_boosters(
    booster_list: list[tuple[xgb.Booster, int]], X: pd.DataFrame
) -> np.ndarray:
    dtest = xgb.DMatrix(X)
    psum = np.zeros(len(X), dtype=np.float32)
    for booster, best_it in booster_list:
        if best_it > 0:
            p = booster.predict(dtest, iteration_range=(0, best_it + 1))
        else:
            p = booster.predict(dtest)
        psum += p.astype(np.float32)
    return psum / len(booster_list)


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Generate submission CSV by averaging CV fold models (batched)"
    )
    parser.add_argument("--config", type=str, default="config/run.yaml")
    parser.add_argument("--data", type=str, default="artifacts/phase5")
    parser.add_argument("--submission-id", type=str, default="avenir-hku-web/submission_id.csv")
    parser.add_argument("--out", type=str, default="submission_team.csv")
    parser.add_argument("--batch-rows", type=int, default=750000)
    args = parser.parse_args()

    # Resolve features and schema
    kind, src = _resolve_features_path(args.data)
    all_cols = _schema_columns(kind, src)
    include_symbol = "symbol" in all_cols

    # Prefer saved feature columns; then restrict to *_cs if available
    models_dir = Path("artifacts") / "phase7" / "models"
    feat_path = models_dir / "feature_cols.json"
    if feat_path.exists():
        feature_cols = json.loads(feat_path.read_text())
    else:
        feature_cols = _infer_feature_cols(all_cols, target_col="fwd_24h_return")
    logger.info("Using %d features (from saved cols: %s)", len(feature_cols), feat_path.exists())

    # Load features
    df_all = _load_df(kind, src, feature_cols, include_symbol)
    logger.info("Loaded features frame: rows=%d, cols=%d", len(df_all), df_all.shape[1])
    feature_cols = [
        c for c in feature_cols if c in df_all.columns and pd.api.types.is_numeric_dtype(df_all[c])
    ]

    # Prepare submission ids
    sub_path = Path(args.submission_id)
    ids_df = _load_submission_ids(sub_path)
    sub_idx = _build_submission_frame(ids_df)
    logger.info("Submission id frame: rows=%d", len(sub_idx))

    # Optionally restrict features to datetimes present in submission to reduce join size
    need_dt = sub_idx["datetime"].unique()
    df_all = df_all[df_all["datetime"].isin(need_dt)]
    logger.info("Filtered features to submission datetimes: rows=%d", len(df_all))

    # Align symbol dtype to categories for faster join
    if include_symbol:
        cats = pd.Index(df_all["symbol"].unique())
        df_all["symbol"] = pd.Categorical(df_all["symbol"], categories=cats)
        sub_idx["symbol"] = pd.Categorical(sub_idx["symbol"], categories=cats)

    # Merge features for those ids
    key_cols = ["datetime", "symbol"] if include_symbol else ["datetime"]
    df_join = sub_idx.merge(
        df_all[key_cols + feature_cols + ["fwd_24h_return"]], on=key_cols, how="left"
    )
    logger.info(
        "Post-merge frame: rows=%d; missing_any=%.2f%%",
        len(df_join),
        100.0 * float(df_join[feature_cols].isna().any(axis=1).mean()),
    )

    # Load boosters once
    boosters = _load_xgb_boosters()

    # Predict in batches
    n = len(df_join)
    preds = np.zeros(n, dtype=np.float32)
    batch = max(1, int(args.batch_rows))
    total_batches = (n + batch - 1) // batch
    logger.info("Predicting %d rows in %d batches of %d", n, total_batches, batch)
    for bi, start in enumerate(range(0, n, batch), 1):
        end = min(n, start + batch)
        chunk = df_join.iloc[start:end]
        # Predict if any feature is present; impute remaining NaNs with 0 (neutral for cs features)
        row_has_any = chunk[feature_cols].notna().any(axis=1)
        if row_has_any.any():
            X = chunk.loc[row_has_any, feature_cols].fillna(0.0)
            preds_chunk = _predict_avg_boosters(boosters, X)
            preds[start:end][row_has_any.values] = preds_chunk
        # progress log
        pct = 100.0 * end / max(1, n)
        logger.info("Batch %d/%d (%.2f%%) rows %d..%d", bi, total_batches, pct, start, end)

    # Build final submission
    out_df = pd.DataFrame({"id": sub_idx["id"], "predict_return": preds})
    missing_rows = int(df_join[feature_cols].isna().all(axis=1).sum())
    if missing_rows:
        logger.warning("Left %d rows at 0 due to entirely missing features", missing_rows)

    out_path = Path(args.out)
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote submission to %s (rows=%d)", out_path, len(out_df))


if __name__ == "__main__":
    cli()
