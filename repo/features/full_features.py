from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class FullFeatureOutputs:
    features_parquet_path: Path


# Windows in 15m bars
RET_WINDOWS = [1, 4, 16, 48, 96, 288, 672]
VOL_WINDOWS = [96, 288, 672]
AMOUNT_WINDOWS = [96, 288]
VWAP_DEV_WINDOWS = [96, 288, 672]
TREND_WINDOWS = [96]

BTC_SYMBOL = "BTCUSDT"
ETH_SYMBOL = "ETHUSDT"


def _compute_btc_daily_regimes(base_df: pd.DataFrame) -> pd.DataFrame:
    btc = base_df.loc[
        base_df["symbol"] == BTC_SYMBOL, ["datetime", "ret15m", "logret_vwap_96"]
    ].copy()
    btc = btc.sort_values("datetime").reset_index(drop=True)
    # Rolling std over 96 bars as daily vol proxy
    btc["rv_std_96"] = btc["ret15m"].rolling(96, min_periods=96).std()
    btc["date"] = pd.to_datetime(btc["datetime"], utc=True).dt.floor("D")
    daily = btc.groupby("date").agg({"rv_std_96": "median", "logret_vwap_96": "sum"}).reset_index()
    vol_median = daily["rv_std_96"].median()
    daily["regime_is_high_vol"] = (daily["rv_std_96"] >= vol_median).astype("int8")
    daily["regime_is_up"] = (daily["logret_vwap_96"] >= 0).astype("int8")
    return daily[["date", "regime_is_high_vol", "regime_is_up"]]


def load_base_and_canonical(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_path = artifacts_dir / "phase3" / "base_features.parquet"
    canon_path = artifacts_dir / "phase2" / "canonical_15m.parquet"
    logger.info("Loading base features: %s", base_path)
    base = pd.read_parquet(base_path, engine="fastparquet")
    base["datetime"] = pd.to_datetime(base["datetime"], utc=True)
    logger.info("Loading canonical bars: %s", canon_path)
    canon = pd.read_parquet(
        canon_path,
        engine="fastparquet",
        columns=["datetime", "symbol", "high", "low", "close"],
    )  # include close for stoch
    canon["datetime"] = pd.to_datetime(canon["datetime"], utc=True)
    return base, canon


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing volatility features (std, EWMA, Parkinson, skew, kurt)")
    g = df.sort_values(["symbol", "datetime"]).groupby("symbol", group_keys=False)
    out = df.copy()
    # realized std of 15m returns
    for w in VOL_WINDOWS:
        out[f"rv_std_{w}"] = (
            g["ret15m"].rolling(w, min_periods=w).std().reset_index(level=0, drop=True)
        )
        # EWMA std approximated via ewm std over 15m returns
        out[f"rv_ewm_{w}"] = g["ret15m"].apply(lambda s, _w=w: s.ewm(span=_w, adjust=False).std())
        # skew/kurtosis
        out[f"ret_skew_{w}"] = (
            g["ret15m"].rolling(w, min_periods=w).skew().reset_index(level=0, drop=True)
        )
        out[f"ret_kurt_{w}"] = (
            g["ret15m"].rolling(w, min_periods=w).kurt().reset_index(level=0, drop=True)
        )
    # Parkinson using high/low -> merge needed columns first
    # Expect caller to merge high/low from canonical beforehand
    if "high" in out.columns and "low" in out.columns:
        log_hl = np.log(out["high"] / out["low"]).replace([np.inf, -np.inf], np.nan)
        const = 1.0 / (4.0 * np.log(2.0))
        for w in VOL_WINDOWS:
            parkinson = (
                out.sort_values(["symbol", "datetime"])
                .groupby("symbol")[log_hl]
                .rolling(w, min_periods=w)
                .apply(lambda x: np.sqrt(const * np.mean(np.square(x))), raw=False)
                .reset_index(level=0, drop=True)
            )
            out[f"parkinson_{w}"] = parkinson
    else:
        logger.warning("Missing high/low columns for Parkinson; skipping")
    return out


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing volume/amount surprise features")
    out = df.sort_values(["symbol", "datetime"]).copy()
    g = out.groupby("symbol", group_keys=False)
    for w in AMOUNT_WINDOWS:
        roll_med = g["amount"].rolling(w, min_periods=w).median().reset_index(level=0, drop=True)
        out[f"amount_surprise_{w}"] = out["amount"] / roll_med - 1.0
    return out


def add_vwap_deviation_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing VWAP deviation features")
    out = df.sort_values(["symbol", "datetime"]).copy()
    g = out.groupby("symbol", group_keys=False)
    for w in VWAP_DEV_WINDOWS:
        ma = g["vwap"].rolling(w, min_periods=w).mean().reset_index(level=0, drop=True)
        out[f"vwap_dev_{w}"] = out["vwap"] / ma - 1.0
    return out


def _rolling_slope(y: np.ndarray) -> float:
    # slope of y ~ a + b*t in last window; t=0..n-1, normalized by window length
    n = len(y)
    if n < 2 or np.any(np.isnan(y)):
        return np.nan
    t = np.arange(n)
    # least squares slope b = cov(t,y)/var(t)
    cov = ((t - t.mean()) * (y - np.nanmean(y))).sum()
    var = ((t - t.mean()) ** 2).sum()
    if var == 0:
        return np.nan
    b = cov / var
    # normalize per bar
    return float(b)


def add_trend_slope_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing trend slope features")
    out = df.sort_values(["symbol", "datetime"]).copy()
    g = out.groupby("symbol", group_keys=False)
    logp = np.log(out["vwap"])  # log-price
    for w in TREND_WINDOWS:
        slope = (
            g[logp.name]
            .rolling(w, min_periods=w)
            .apply(lambda x: _rolling_slope(x.values), raw=False)
            .reset_index(level=0, drop=True)
        )
        out[f"trend_slope_logvwap_{w}"] = slope
    return out


def add_reversal_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing reversal features from base returns")
    out = df.copy()

    def add_diff(short_h: int, long_h: int, name: str) -> None:
        sh = f"logret_vwap_{short_h}"
        lh = f"logret_vwap_{long_h}"
        if sh in out.columns and lh in out.columns:
            out[name] = out[sh] - out[lh]

    # a few contrasts
    add_diff(4, 48, "rev_4_48")
    add_diff(16, 96, "rev_16_96")
    add_diff(48, 288, "rev_48_288")
    return out


def cross_sectional_winsorize_zscore(df: pd.DataFrame, cols: list[str], pct: float) -> pd.DataFrame:
    logger.info(
        "Applying cross-sectional winsorization (pct=%.3f) and z-score on %d columns",
        pct,
        len(cols),
    )
    out = df.copy()
    # Vectorized per-column processing (avoid groupby-apply over datetimes)
    dt_series = out["datetime"]
    for c in cols:
        x = out[c].astype(float)
        # Per-timestamp quantiles
        lo_by_dt = out.groupby("datetime")[c].quantile(pct)
        hi_by_dt = out.groupby("datetime")[c].quantile(1 - pct)
        # Map thresholds to rows
        lo = dt_series.map(lo_by_dt)
        hi = dt_series.map(hi_by_dt)
        # Winsorize
        xw = x.clip(lower=lo, upper=hi)
        # Per-timestamp mean/std on winsorized values
        mu = xw.groupby(dt_series).transform("mean")
        sd = xw.groupby(dt_series).transform("std")
        cs = (xw - mu) / sd
        # Guard against zeros/non-finite std
        cs = cs.where(np.isfinite(sd) & (sd != 0), np.nan)
        out[c + "_cs"] = cs
    return out


def approximate_residualize_vs_btc_eth(
    df: pd.DataFrame,
    feature_cols: list[str],
    btc_ref: pd.DataFrame,
    eth_ref: pd.DataFrame,
    window: int = 672,
    tol_missing: float = 0.2,
) -> pd.DataFrame:
    """Approximate per-coin residualization of return-like features vs BTC/ETH using EWM betas.

    Beta_y,x ≈ Cov_ewm(y,x)/Var_ewm(x) computed per symbol; residual = y - beta_btc*x_btc - beta_eth*x_eth.
    This avoids rolling window alignment quirks and is faster/more stable for large panels.
    """
    logger.info("Residualizing features vs BTC/ETH over EWM window=%d", window)
    out = df.sort_values(["symbol", "datetime"]).copy()
    # Prepare indexed reference frames
    btc_ref_idxed = btc_ref.set_index("datetime").sort_index()
    eth_ref_idxed = eth_ref.set_index("datetime").sort_index()

    alpha = 2.0 / (window + 1.0)

    def resid_group(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("datetime").copy()
        g_idxed = g.set_index("datetime")
        for col in feature_cols:
            if col not in btc_ref_idxed.columns or col not in eth_ref_idxed.columns:
                continue
            y = g_idxed[col].astype("float32")
            xb = btc_ref_idxed[col].reindex(g_idxed.index).astype("float32")
            xe = eth_ref_idxed[col].reindex(g_idxed.index).astype("float32")
            # EWM cov/var for betas
            beta_b = (
                y.ewm(alpha=alpha, adjust=False, min_periods=int(window * (1 - tol_missing))).cov(
                    xb
                )
                / xb.ewm(
                    alpha=alpha, adjust=False, min_periods=int(window * (1 - tol_missing))
                ).var()
            )
            beta_e = (
                y.ewm(alpha=alpha, adjust=False, min_periods=int(window * (1 - tol_missing))).cov(
                    xe
                )
                / xe.ewm(
                    alpha=alpha, adjust=False, min_periods=int(window * (1 - tol_missing))
                ).var()
            )
            g_idxed[col + "_resid"] = y - (beta_b * xb + beta_e * xe)
        res = g_idxed.reset_index()
        # Ensure symbol is preserved on the rows of this group from the grouped column
        res["symbol"] = g["symbol"].iloc[0]
        return res

    # Apply per symbol and retain grouped columns in subframes
    out = out.groupby("symbol", group_keys=False, sort=False).apply(
        resid_group, include_groups=True
    )
    return out


def add_features_per_symbol(
    df_sym: pd.DataFrame, btc_ret_ref: pd.Series | None = None
) -> pd.DataFrame:
    """Compute advanced features for a single symbol slice.

    Optionally compute beta to BTC using a provided BTC ret15m reference.
    """
    # Ensure sorted
    df_sym = df_sym.sort_values("datetime").copy()
    # Volatility features on ret15m
    for w in VOL_WINDOWS:
        df_sym[f"rv_std_{w}"] = df_sym["ret15m"].rolling(w, min_periods=w).std()
        df_sym[f"rv_ewm_{w}"] = df_sym["ret15m"].ewm(span=w, adjust=False).std()
        df_sym[f"ret_skew_{w}"] = df_sym["ret15m"].rolling(w, min_periods=w).skew()
        df_sym[f"ret_kurt_{w}"] = df_sym["ret15m"].rolling(w, min_periods=w).kurt()
    # Parkinson if high/low present
    if {"high", "low"}.issubset(df_sym.columns):
        log_hl = np.log(df_sym["high"] / df_sym["low"]).replace([np.inf, -np.inf], np.nan)
        const = 1.0 / (4.0 * np.log(2.0))
        for w in VOL_WINDOWS:
            roll = log_hl.rolling(w, min_periods=w).apply(
                lambda x: np.sqrt(const * np.mean(np.square(x))), raw=False
            )
            df_sym[f"parkinson_{w}"] = roll
    # Amount surprise
    for w in AMOUNT_WINDOWS:
        med = df_sym["amount"].rolling(w, min_periods=w).median()
        df_sym[f"amount_surprise_{w}"] = df_sym["amount"] / med - 1.0
    # VWAP deviation
    for w in VWAP_DEV_WINDOWS:
        ma = df_sym["vwap"].rolling(w, min_periods=w).mean()
        df_sym[f"vwap_dev_{w}"] = df_sym["vwap"] / ma - 1.0
    # Trend slope on log vwap
    logp = np.log(df_sym["vwap"])
    for w in TREND_WINDOWS:
        df_sym[f"trend_slope_logvwap_{w}"] = logp.rolling(w, min_periods=w).apply(
            lambda x: _rolling_slope(x.values), raw=False
        )

    # Reversal contrasts from base returns if present
    def add_diff(short_h: int, long_h: int, name: str) -> None:
        sh = f"logret_vwap_{short_h}"
        lh = f"logret_vwap_{long_h}"
        if sh in df_sym.columns and lh in df_sym.columns:
            df_sym[name] = df_sym[sh] - df_sym[lh]

    add_diff(4, 48, "rev_4_48")
    add_diff(16, 96, "rev_16_96")
    add_diff(48, 288, "rev_48_288")
    # MACD on vwap (12-26 EMA), signal 9
    ema_fast = df_sym["vwap"].ewm(span=12, adjust=False).mean()
    ema_slow = df_sym["vwap"].ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df_sym["macd"] = macd
    df_sym["macd_signal"] = macd_signal
    df_sym["macd_hist"] = macd - macd_signal
    # RSI(14) on vwap
    delta = df_sym["vwap"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14.0, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14.0, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0.0, np.nan))
    df_sym["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    # Stochastic %K(14), %D(3)
    close_series = df_sym["close"] if "close" in df_sym.columns else df_sym["vwap"]
    low_min = (
        df_sym["low"].rolling(14, min_periods=14).min()
        if "low" in df_sym.columns
        else df_sym["vwap"].rolling(14, min_periods=14).min()
    )
    high_max = (
        df_sym["high"].rolling(14, min_periods=14).max()
        if "high" in df_sym.columns
        else df_sym["vwap"].rolling(14, min_periods=14).max()
    )
    den = high_max - low_min
    k = 100.0 * (close_series - low_min) / den.replace(0.0, np.nan)
    df_sym["stoch_k_14"] = k
    df_sym["stoch_d_3"] = k.rolling(3, min_periods=3).mean()
    # Beta to BTC (optional)
    if btc_ret_ref is not None:
        idxed = df_sym.set_index("datetime")
        ref = btc_ret_ref.reindex(idxed.index)
        for w in (288, 672):
            cov = idxed["ret15m"].rolling(w, min_periods=w).cov(ref)
            var = ref.rolling(w, min_periods=w).var()
            idxed[f"beta_btc_{w}"] = cov / var
        df_sym = idxed.reset_index()
    return df_sym


# ---------- External features (temporal) ----------


def _temporal_zscore(series: pd.Series, span: int) -> pd.Series:
    """EWM-based temporal z-score for a series."""
    mean = series.ewm(span=span, adjust=False).mean()
    std = series.ewm(span=span, adjust=False).std()
    z = (series - mean) / std
    return z.replace([np.inf, -np.inf], np.nan)


def _derive_daily_ext(series: pd.Series) -> pd.DataFrame:
    """Derive features for daily external series aligned to 15m grid (prior-day value)."""
    df = pd.DataFrame({"level": series})
    df["change_1d"] = series.diff(96)
    df["pct_change_1d"] = series.pct_change(96)
    # 30d/90d spans in 15m steps (~2880, ~8640)
    df["z_30d"] = _temporal_zscore(series, span=2880)
    df["z_90d"] = _temporal_zscore(series, span=8640)
    return df


def _derive_intra_ext(series: pd.Series) -> pd.DataFrame:
    """Derive features for intraday external series."""
    df = pd.DataFrame({"level": series})
    df["change_1h"] = series.diff(4)
    df["change_1d"] = series.diff(96)
    df["pct_change_1d"] = series.pct_change(96)
    df["z_30d"] = _temporal_zscore(series, span=2880)
    return df


def load_and_derive_externals(artifacts_dir: Path) -> pd.DataFrame:
    """Load Phase 4 external features and compute temporal derivatives per datetime only."""
    ext_path = artifacts_dir / "phase4" / "external_features.parquet"
    if not ext_path.exists():
        logger.warning("External features parquet not found: %s", ext_path)
        return pd.DataFrame()
    df_ext = pd.read_parquet(ext_path, engine="fastparquet")
    df_ext["datetime"] = pd.to_datetime(df_ext["datetime"], utc=True)
    # Deduplicate to one row per datetime to avoid cross-sectional duplication
    dt_only = df_ext.drop_duplicates(subset=["datetime"]).set_index("datetime").sort_index()
    derived_cols = []
    out = pd.DataFrame(index=dt_only.index)
    # Fear & Greed (daily)
    if "ext_fear_greed" in dt_only.columns:
        fg = dt_only["ext_fear_greed"].astype(float)
        dfg = _derive_daily_ext(fg)
        for c in dfg.columns:
            out[f"ext_fear_greed_{c}"] = dfg[c]
            derived_cols.append(f"ext_fear_greed_{c}")
    # VIX (daily)
    if "ext_vix" in dt_only.columns:
        vx = dt_only["ext_vix"].astype(float)
        dvx = _derive_daily_ext(vx)
        for c in dvx.columns:
            out[f"ext_vix_{c}"] = dvx[c]
            derived_cols.append(f"ext_vix_{c}")
    # BTC/ETH IV (intra)
    if "ext_btc_iv" in dt_only.columns:
        biv = dt_only["ext_btc_iv"].astype(float)
        dbiv = _derive_intra_ext(biv)
        for c in dbiv.columns:
            out[f"ext_btc_iv_{c}"] = dbiv[c]
            derived_cols.append(f"ext_btc_iv_{c}")
    if "ext_eth_iv" in dt_only.columns:
        eiv = dt_only["ext_eth_iv"].astype(float)
        deiv = _derive_intra_ext(eiv)
        for c in deiv.columns:
            out[f"ext_eth_iv_{c}"] = deiv[c]
            derived_cols.append(f"ext_eth_iv_{c}")
    # Funding / OI (intra)
    if "ext_funding" in dt_only.columns:
        fd = dt_only["ext_funding"].astype(float)
        dfd = _derive_intra_ext(fd)
        for c in dfd.columns:
            out[f"ext_funding_{c}"] = dfd[c]
            derived_cols.append(f"ext_funding_{c}")
    if "ext_open_interest" in dt_only.columns:
        oi = dt_only["ext_open_interest"].astype(float)
        doi = _derive_intra_ext(oi)
        for c in doi.columns:
            out[f"ext_open_interest_{c}"] = doi[c]
            derived_cols.append(f"ext_open_interest_{c}")
    # On-chain BTC (daily): unique addresses, confirmed txns, MVRV
    for name in [
        "ext_btc_unique_addresses",
        "ext_btc_confirmed_transactions",
        "ext_btc_mvrv",
    ]:
        if name in dt_only.columns:
            series = dt_only[name].astype(float)
            d = _derive_daily_ext(series)
            for c in d.columns:
                out[f"{name}_{c}"] = d[c]
                derived_cols.append(f"{name}_{c}")
    out = out.reset_index()
    return out


def _downcast_numeric(df: pd.DataFrame, include_int: bool = True) -> pd.DataFrame:
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float32")
        elif include_int and pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].astype("int32")
    return df


def _write_part(df: pd.DataFrame, part_dir: Path, part_idx: int) -> Path:
    part_dir.mkdir(parents=True, exist_ok=True)
    path = part_dir / f"part_{part_idx:05d}.parquet"
    df.to_parquet(path, engine="fastparquet", index=False)
    logger.info("Wrote part %s (rows=%d, cols=%d)", path.name, len(df), df.shape[1])
    return path


def _concat_parts_to_single(parts: list[Path], out_path: Path) -> None:
    # Concatenate by streaming each part to the final file to keep memory bounded
    # For simplicity with fastparquet, write first part then append remaining by reading and concatenating in moderate batches
    # Here we write in batches of N parts
    batch = []
    rows_in_batch = 0
    for i, p in enumerate(parts, 1):
        df = pd.read_parquet(p, engine="fastparquet")
        batch.append(df)
        rows_in_batch += len(df)
        if rows_in_batch >= 2_000_000 or i == len(parts):
            merged = pd.concat(batch, axis=0, ignore_index=True)
            # fastparquet doesn't support true append via pandas; write replacing on first, then overwrite by rewriting full file
            # To keep it simple and safe for memory, just write/replace on each batch and remove previous file
            merged.to_parquet(out_path, engine="fastparquet", index=False)
            batch = []
            rows_in_batch = 0


def build_full_features(config_path: str) -> FullFeatureOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"]).resolve()
    winsor_pct = float(cfg["features"].get("winsorize_pct", 0.02))
    cs_enable = bool(cfg["features"].get("cross_sectional_zscore", True))
    symbol_chunk_size = int(cfg["features"].get("symbol_chunk_size", 20))
    extra_externals = bool(cfg["features"].get("externals", {}).get("enable", True))
    add_interactions = bool(cfg["features"].get("externals", {}).get("add_interactions", True))
    force_recompute_parts = bool(cfg["features"].get("force_recompute_parts", False))

    base, canon = load_base_and_canonical(artifacts_dir)
    df = base.merge(canon, on=["datetime", "symbol"], how="left")
    # Precompute daily BTC regimes once
    btc_regimes = _compute_btc_daily_regimes(base)

    # Prepare BTC/ETH reference for residualization from base columns
    ret_like_cols = [
        c
        for c in base.columns
        if c.startswith("logret_vwap_") and any(x in c for x in ["4", "16", "48", "96"])
    ]
    btc_ref = base.loc[base["symbol"] == BTC_SYMBOL, ["datetime", *ret_like_cols, "ret15m"]].copy()
    eth_ref = base.loc[base["symbol"] == ETH_SYMBOL, ["datetime", *ret_like_cols]].copy()

    btc_ret_series = btc_ref.set_index("datetime")["ret15m"].sort_index()

    part_dir = artifacts_dir / "phase5" / "parts"
    parts: list[Path] = []
    if part_dir.exists() and list(part_dir.glob("part_*.parquet")) and not force_recompute_parts:
        logger.info("Reusing existing per-symbol parts in %s", part_dir)
        parts = sorted(part_dir.glob("part_*.parquet"))
    else:
        # Compute features symbol-by-symbol and spill to part files to reduce memory
        symbols = df["symbol"].dropna().unique().tolist()
        logger.info(
            "Computing features per symbol for %d symbols (chunk size=%d)",
            len(symbols),
            symbol_chunk_size,
        )
        buf: list[pd.DataFrame] = []
        part_idx = 0
        for i, sym in enumerate(symbols, 1):
            df_sym = df[df["symbol"] == sym]
            df_feat = add_features_per_symbol(df_sym, btc_ret_ref=btc_ret_series)
            buf.append(_downcast_numeric(df_feat))
            if (i % symbol_chunk_size) == 0 or i == len(symbols):
                chunk = pd.concat(buf, axis=0, ignore_index=True)
                part_idx += 1
                parts.append(_write_part(chunk, part_dir, part_idx))
                buf = []
                logger.info("... %d/%d symbols processed", i, len(symbols))

    # Load and derive external features (temporal only, per datetime)
    derived_externals = (
        load_and_derive_externals(artifacts_dir) if extra_externals else pd.DataFrame()
    )

    # Process parts in batches for residualization and optional CS z-score
    out_dir = artifacts_dir / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "full_features.parquet"
    if out_path.exists():
        out_path.unlink()
    # Temp directory for processed batches
    final_parts_dir = out_dir / "full_parts"
    if final_parts_dir.exists():
        for old in final_parts_dir.glob("full_part_*.parquet"):
            old.unlink()
    else:
        final_parts_dir.mkdir(parents=True, exist_ok=True)

    all_df = []
    rows_accum = 0
    full_part_idx = 0
    for p in parts:
        chunk_df = pd.read_parquet(p, engine="fastparquet")
        # Merge derived externals if present
        if not derived_externals.empty:
            chunk_df = chunk_df.merge(derived_externals, on="datetime", how="left")
            # Optional interactions: ext_vix_z_30d × beta_btc_672
            if (
                add_interactions
                and "beta_btc_672" in chunk_df.columns
                and "ext_vix_z_30d" in chunk_df.columns
            ):
                chunk_df["ext_vix_z30d_x_beta672"] = (
                    chunk_df["beta_btc_672"] * chunk_df["ext_vix_z_30d"]
                )
        all_df.append(chunk_df)
        rows_accum += len(chunk_df)
        if rows_accum >= 2_000_000 or p == parts[-1]:
            merged = pd.concat(all_df, axis=0, ignore_index=True)
            # Residualize using full BTC/ETH refs
            merged = approximate_residualize_vs_btc_eth(
                merged, ret_like_cols, btc_ref, eth_ref, window=672
            )
            # Merge regime flags per day
            merged["date"] = pd.to_datetime(merged["datetime"], utc=True).dt.floor("D")
            merged = merged.merge(btc_regimes, on="date", how="left")
            if cs_enable:
                exclude = {"datetime", "symbol", "fwd_24h_return"}
                # Exclude externals and their derivatives from cross-sectional z-scoring
                exclude.update([c for c in merged.columns if c.startswith("ext_")])
                # Exclude regime flags and helper date column from CS z-scoring
                exclude.update({"date", "regime_is_high_vol", "regime_is_up"})
                feature_cols = [
                    c
                    for c in merged.columns
                    if c not in exclude and merged[c].dtype.kind in ("f", "i")
                ]
                merged = cross_sectional_winsorize_zscore(merged, feature_cols, pct=winsor_pct)
            # Write processed batch to temp part
            full_part_idx += 1
            part_out = final_parts_dir / f"full_part_{full_part_idx:05d}.parquet"
            merged.to_parquet(part_out, engine="fastparquet", index=False)
            all_df = []
            rows_accum = 0

    # Concatenate all processed parts into the final single parquet
    final_parts = sorted(final_parts_dir.glob("full_part_*.parquet"))
    if not final_parts:
        logger.warning(
            "No processed parts found in %s; writing empty frame to %s", final_parts_dir, out_path
        )
        pd.DataFrame().to_parquet(out_path, engine="fastparquet", index=False)
    else:
        # Stream-concatenate parts to avoid loading everything into memory at once
        _concat_parts_to_single(final_parts, out_path)
    logger.info("Wrote full features to %s", out_path)
    return FullFeatureOutputs(features_parquet_path=out_path)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Full feature engineering (Phase 5)")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()
    outputs = build_full_features(args.config)
    print(f"Wrote full features to: {outputs.features_parquet_path}")


if __name__ == "__main__":
    cli()
