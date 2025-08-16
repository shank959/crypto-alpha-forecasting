from __future__ import annotations

import argparse
import gc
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
    try:
        base = pd.read_parquet(base_path, engine="pyarrow")
    except Exception:
        base = pd.read_parquet(base_path)
    base["datetime"] = pd.to_datetime(base["datetime"], utc=True)
    logger.info("Loading canonical bars: %s", canon_path)
    try:
        canon = pd.read_parquet(
            canon_path,
            engine="pyarrow",
            columns=["datetime", "symbol", "high", "low", "close"],
        )  # include close for stoch
    except Exception:
        canon = pd.read_parquet(
            canon_path,
            columns=["datetime", "symbol", "high", "low", "close"],
        )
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
        # Guard against zeros/non-finite std: default to 0 (neutral) for cs features
        cs = cs.where(np.isfinite(sd) & (sd != 0), 0.0)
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
        return res

    # Apply per symbol without relying on deprecated include_groups behavior
    # Process in smaller chunks to reduce memory usage
    pieces: list[pd.DataFrame] = []
    chunk_size = 20  # Process 20 symbols at a time
    symbols = sorted(list(out["symbol"].unique()))

    for i in range(0, len(symbols), chunk_size):
        chunk_symbols = symbols[i : i + chunk_size]
        chunk_data = out[out["symbol"].isin(chunk_symbols)]

        for sym, g in chunk_data.groupby("symbol", sort=False):
            res = resid_group(g)
            res["symbol"] = sym
            pieces.append(res)

        # Free chunk data immediately
        del chunk_data

        # Periodically free memory by concatenating and clearing pieces
        if len(pieces) >= chunk_size or i + chunk_size >= len(symbols):
            if i + chunk_size >= len(symbols):
                # Final concat
                return pd.concat(pieces, axis=0, ignore_index=True)
            else:
                # Intermediate concat to reduce memory pressure
                temp_concat = pd.concat(pieces, axis=0, ignore_index=True)
                pieces = [temp_concat]

    # Fallback (should not reach here normally)
    return pd.concat(pieces, axis=0, ignore_index=True) if pieces else out.copy()


def add_volume_momentum_features(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Add volume-based momentum indicators: OBV, PVT, volume ROC."""
    df_sym = df_sym.copy()

    # On-Balance Volume
    ret_sign = np.where(df_sym["ret15m"] > 0, 1, np.where(df_sym["ret15m"] < 0, -1, 0))
    obv_changes = ret_sign * df_sym["amount"]
    df_sym["obv"] = obv_changes.cumsum()

    # Price-Volume Trend (more sensitive than OBV)
    pvt_changes = df_sym["ret15m"] * df_sym["amount"]
    df_sym["pvt"] = pvt_changes.cumsum()

    # Volume Rate of Change
    for w in [24, 96, 288]:  # 6h, 24h, 72h
        df_sym[f"volume_roc_{w}"] = df_sym["amount"].pct_change(w)

    return df_sym


def add_volume_acceleration_features(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Add volume acceleration features - highly predictive in crypto."""
    df_sym = df_sym.copy()

    # First derivative of volume (velocity)
    volume_velocity = df_sym["amount"].diff()
    # Second derivative (acceleration)
    df_sym["volume_acceleration"] = volume_velocity.diff()

    # Smoothed versions to reduce noise
    for w in [24, 96]:
        df_sym[f"volume_accel_sma_{w}"] = (
            df_sym["volume_acceleration"].rolling(w, min_periods=w // 2).mean()
        )

    return df_sym


def add_cci_features(df_sym: pd.DataFrame, multiple_timeframes: bool = True) -> pd.DataFrame:
    """Add Commodity Channel Index - excellent for crypto cycles."""
    df_sym = df_sym.copy()

    # Use only CCI-20 if not multiple timeframes (research-backed optimization)
    periods = [20, 50, 100] if multiple_timeframes else [20]

    for w in periods:  # 5h, 12.5h, 25h periods
        if all(col in df_sym.columns for col in ["high", "low", "close"]):
            typical_price = (df_sym["high"] + df_sym["low"] + df_sym["close"]) / 3
        else:
            # Fallback to VWAP if OHLC not available
            typical_price = df_sym["vwap"]

        sma = typical_price.rolling(w, min_periods=w // 2).mean()
        mean_dev = (typical_price - sma).abs().rolling(w, min_periods=w // 2).mean()

        # Avoid division by zero
        safe_mean_dev = mean_dev.replace(0, np.nan)
        df_sym[f"cci_{w}"] = (typical_price - sma) / (0.015 * safe_mean_dev)

        # Clip extreme values
        df_sym[f"cci_{w}"] = df_sym[f"cci_{w}"].clip(-500, 500)

    return df_sym


def add_price_acceleration_features(
    df_sym: pd.DataFrame, include_jerk: bool = True
) -> pd.DataFrame:
    """Add higher-order price momentum features."""
    df_sym = df_sym.copy()

    log_price = np.log(df_sym["vwap"])

    # First derivative (velocity/momentum) - already have ret15m
    price_velocity = log_price.diff()
    # Second derivative (acceleration) - useful for trend changes
    df_sym["price_acceleration"] = price_velocity.diff()

    # Third derivative (jerk) - optional, often too noisy for 15min crypto
    if include_jerk:
        df_sym["price_jerk"] = df_sym["price_acceleration"].diff()

    # Smoothed versions for noise reduction
    for w in [12, 48, 96]:
        df_sym[f"price_accel_sma_{w}"] = (
            df_sym["price_acceleration"].rolling(w, min_periods=w // 2).mean()
        )
        if include_jerk:
            df_sym[f"price_jerk_sma_{w}"] = (
                df_sym["price_jerk"].rolling(w, min_periods=w // 2).mean()
            )

    return df_sym


def add_relative_volume_features(
    df_sym: pd.DataFrame, include_percentiles: bool = True
) -> pd.DataFrame:
    """Add relative volume and optionally volume percentile features."""
    df_sym = df_sym.copy()

    # Relative volume vs recent periods (always include - core feature)
    for w in [96, 288, 672]:  # 1d, 3d, 7d
        avg_volume = df_sym["amount"].rolling(w, min_periods=w // 2).mean()
        # Avoid division by zero
        safe_avg_volume = avg_volume.replace(0, np.nan)
        df_sym[f"relative_volume_{w}"] = df_sym["amount"] / safe_avg_volume

        # Volume percentile rank (optional - often redundant)
        if include_percentiles:
            df_sym[f"volume_percentile_{w}"] = (
                df_sym["amount"].rolling(w, min_periods=w // 2).rank(pct=True)
            )

    return df_sym


def add_liquidity_features(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Add liquidity and market impact proxy features."""
    df_sym = df_sym.copy()

    # Amihud illiquidity measure (crypto adapted)
    daily_return = df_sym["ret15m"].abs()
    dollar_volume = df_sym["amount"] * df_sym["vwap"]
    # Add small constant to avoid division by zero
    df_sym["amihud_illiquidity"] = daily_return / (dollar_volume + 1e-8)

    # High-Low spread as liquidity proxy
    if all(col in df_sym.columns for col in ["high", "low"]):
        hl_spread = (df_sym["high"] - df_sym["low"]) / df_sym["vwap"]
        df_sym["hl_liquidity"] = hl_spread

        # Volume-weighted high-low spread
        df_sym["vw_hl_spread"] = hl_spread * df_sym["amount"]

    return df_sym


def add_volatility_momentum_features(
    df_sym: pd.DataFrame, long_windows: bool = True
) -> pd.DataFrame:
    """Add volatility momentum features - proven effective in crypto."""
    df_sym = df_sym.copy()

    # Focus on shorter windows for crypto momentum decay
    windows = [96, 288, 672] if long_windows else [96, 288]

    # Realized volatility and its momentum (avoid overlap with existing rv_std features)
    for w in windows:
        # Use existing rv_std if available, otherwise compute
        if f"rv_std_{w}" in df_sym.columns:
            rv = df_sym[f"rv_std_{w}"]
        else:
            rv = df_sym["ret15m"].rolling(w, min_periods=w // 2).std()
            df_sym[f"rv_alt_{w}"] = rv

        # Volatility momentum (change in volatility)
        df_sym[f"vol_momentum_{w}"] = rv.pct_change(24)  # 6h change

        # Volatility of volatility (skip longest window if not long_windows)
        if w != 672 or long_windows:
            df_sym[f"vol_of_vol_{w}"] = rv.rolling(96, min_periods=48).std()

    return df_sym


def add_crypto_leadership_features(
    df_sym: pd.DataFrame,
    btc_ret: pd.Series | None = None,
    eth_ret: pd.Series | None = None,
    include_eth: bool = True,
) -> pd.DataFrame:
    """Add BTC/ETH leadership indicators."""
    df_sym = df_sym.copy()

    # Skip if this is BTC or ETH itself to avoid self-correlation
    symbol_name = df_sym["symbol"].iloc[0] if len(df_sym) > 0 else ""

    # BTC leadership features (always include - BTC dominance)
    if btc_ret is not None and symbol_name != BTC_SYMBOL:
        try:
            # Align BTC returns to symbol timestamps
            symbol_indexed = df_sym.set_index("datetime")
            btc_aligned = btc_ret.reindex(symbol_indexed.index)
            symbol_ret = symbol_indexed["ret15m"]

            # Lead-lag relationships with BTC
            for lag in [1, 4, 12]:  # 15min, 1h, 3h lags
                # BTC leads (past BTC return predicts current symbol return)
                btc_lead = btc_aligned.shift(lag)  # Past BTC returns (lag periods ago)
                df_sym[f"btc_lead_{lag}"] = btc_lead.values

                # Cross-correlation at lag (interaction term)
                df_sym[f"btc_cross_corr_{lag}"] = (symbol_ret * btc_lead).values
        except Exception:
            # If alignment fails, skip BTC features for this symbol
            pass

    # ETH leadership features (optional - research shows lower predictive power)
    if include_eth and eth_ret is not None and symbol_name != ETH_SYMBOL:
        try:
            # Align ETH returns to symbol timestamps
            symbol_indexed = df_sym.set_index("datetime")
            eth_aligned = eth_ret.reindex(symbol_indexed.index)
            symbol_ret = symbol_indexed["ret15m"]

            # Lead-lag relationships with ETH
            for lag in [1, 4, 12]:  # 15min, 1h, 3h lags
                # ETH leads
                eth_lead = eth_aligned.shift(lag)
                df_sym[f"eth_lead_{lag}"] = eth_lead.values

                # Cross-correlation at lag
                df_sym[f"eth_cross_corr_{lag}"] = (symbol_ret * eth_lead).values
        except Exception:
            # If alignment fails, skip ETH features for this symbol
            pass

    return df_sym


def add_momentum_quality_features(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Add momentum quality and consistency indicators."""
    df_sym = df_sym.copy()

    # Momentum consistency (what % of sub-periods are positive)
    for w in [96, 288]:
        sub_window = max(w // 4, 4)  # Ensure minimum sub-window size
        rolling_rets = df_sym["ret15m"].rolling(sub_window, min_periods=sub_window // 2).sum()
        num_sub_periods = max(w // sub_window, 1)
        momentum_consistency = (rolling_rets > 0).rolling(num_sub_periods, min_periods=1).mean()
        df_sym[f"momentum_consistency_{w}"] = momentum_consistency

    # Risk-adjusted momentum (Sharpe-like)
    for w in [96, 288, 672]:
        cum_ret = df_sym["ret15m"].rolling(w, min_periods=w // 2).sum()
        vol = df_sym["ret15m"].rolling(w, min_periods=w // 2).std()
        # Avoid division by zero
        safe_vol = vol.replace(0, np.nan)
        df_sym[f"risk_adj_momentum_{w}"] = cum_ret / safe_vol

        # Clip extreme values
        df_sym[f"risk_adj_momentum_{w}"] = df_sym[f"risk_adj_momentum_{w}"].clip(-10, 10)

    return df_sym


def add_features_per_symbol(
    df_sym: pd.DataFrame,
    btc_ret_ref: pd.Series | None = None,
    eth_ret_ref: pd.Series | None = None,
    *,
    enable_indicators: bool = True,
    enable_macd_hist: bool = True,
    enable_advanced_features: bool = True,
    advanced_config: dict | None = None,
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
    if enable_macd_hist:
        df_sym["macd_hist"] = macd - macd_signal
    # Optional RSI/Stochastic indicators
    if enable_indicators:
        delta = df_sym["vwap"].diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1 / 14.0, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14.0, adjust=False).mean()
        rs = avg_gain / (avg_loss.replace(0.0, np.nan))
        df_sym["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        # Stochastic oscillator (optional - often redundant with RSI)
        if advanced_config and advanced_config.get("stochastic", True):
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

    # Add all the new advanced features if enabled
    if enable_advanced_features:
        # Ensure advanced_config is not None
        if advanced_config is None:
            advanced_config = {}

        # Volume-based momentum features
        if advanced_config.get("volume_momentum", True):
            df_sym = add_volume_momentum_features(df_sym)
        if advanced_config.get("volume_acceleration", True):
            df_sym = add_volume_acceleration_features(df_sym)
        if advanced_config.get("volume_percentiles", True):
            df_sym = add_relative_volume_features(df_sym, include_percentiles=True)
        else:
            df_sym = add_relative_volume_features(df_sym, include_percentiles=False)

        # Advanced momentum indicators
        df_sym = add_cci_features(
            df_sym, multiple_timeframes=advanced_config.get("cci_multiple", True)
        )
        if advanced_config.get("price_acceleration", True):
            df_sym = add_price_acceleration_features(
                df_sym, include_jerk=advanced_config.get("price_jerk", True)
            )
        df_sym = add_momentum_quality_features(df_sym)

        # Volatility momentum
        if advanced_config.get("volatility_momentum", True):
            df_sym = add_volatility_momentum_features(
                df_sym, long_windows=advanced_config.get("long_volatility_windows", True)
            )

        # Liquidity features
        if advanced_config.get("liquidity_features", True):
            df_sym = add_liquidity_features(df_sym)

        # Cross-asset leadership features (BTC/ETH)
        if btc_ret_ref is not None or eth_ret_ref is not None:
            if advanced_config.get("crypto_leadership", True):
                df_sym = add_crypto_leadership_features(
                    df_sym,
                    btc_ret_ref,
                    eth_ret_ref,
                    include_eth=advanced_config.get("eth_leadership", True),
                )

        # Market regime detection features
        if advanced_config and advanced_config.get("regime_detection", True):
            df_sym = add_regime_detection_features(df_sym, btc_ret_ref)

    return df_sym


# ---------- Market Regime Detection Features ----------


def add_regime_detection_features(
    df_sym: pd.DataFrame, btc_ret_ref: pd.Series | None = None
) -> pd.DataFrame:
    """
    Add market regime detection features based on academic research.

    Research-backed regime indicators:
    1. Volatility clustering (GARCH effects) - High/Low vol regimes
    2. Momentum regimes - Bull/Bear/Sideways market states
    3. Fear/stress indicators - VIX-like behavior
    4. Market microstructure - Volume and liquidity regime shifts
    5. Cross-asset correlation - Flight-to-safety vs risk-on regimes

    References:
    - "Volatility clustering and ARCH effects in cryptocurrency returns"
    - "Market regime identification in cryptocurrency markets"
    - "Dynamic correlation and volatility spillovers in crypto markets"
    """
    logger.debug("Adding regime detection features for symbol")

    # Ensure we have the required base data
    if len(df_sym) < 96:  # Need at least 1 day of data
        logger.warning("Insufficient data for regime detection features")
        return df_sym

    # 1. VOLATILITY REGIME DETECTION
    # Based on realized volatility and volatility-of-volatility

    # Short, medium, long-term volatility measures (15min, hourly, daily)
    vol_windows = [96, 288, 672]  # 1 day, 3 days, 7 days

    for window in vol_windows:
        # Realized volatility
        rv = df_sym["ret15m"].rolling(window, min_periods=max(1, window // 2)).std()
        df_sym[f"regime_vol_{window}"] = rv

        # Volatility of volatility (VoV) - regime change indicator
        vov = rv.rolling(window // 2, min_periods=max(1, window // 4)).std()
        df_sym[f"regime_vov_{window}"] = vov

        # Volatility regime state (0=low, 1=high)
        vol_threshold = rv.rolling(window * 2, min_periods=window).quantile(0.75)
        df_sym[f"regime_vol_state_{window}"] = (rv > vol_threshold).astype(int)

    # 2. MOMENTUM REGIME DETECTION
    # Based on trend strength and momentum persistence

    # Price momentum over multiple timeframes
    momentum_windows = [96, 288, 672]  # 1 day, 3 days, 7 days

    for window in momentum_windows:
        # Cumulative return momentum
        cum_ret = df_sym["ret15m"].rolling(window, min_periods=max(1, window // 2)).sum()
        df_sym[f"regime_momentum_{window}"] = cum_ret

        # Momentum direction strength (% of positive periods)
        pos_momentum = (
            (df_sym["ret15m"] > 0).rolling(window, min_periods=max(1, window // 2)).mean()
        )
        df_sym[f"regime_momentum_strength_{window}"] = pos_momentum

        # Trend consistency (reduced variance of returns around trend)
        trend_consistency = 1.0 / (1.0 + df_sym[f"regime_vol_{window}"].rolling(window // 2).mean())
        df_sym[f"regime_trend_consistency_{window}"] = trend_consistency

    # 3. MARKET STRESS INDICATORS
    # Based on extreme return behavior and market microstructure breakdown

    # Tail risk indicators
    ret_96h = df_sym["ret15m"].rolling(96, min_periods=48)
    df_sym["regime_skewness_1d"] = ret_96h.skew()
    df_sym["regime_kurtosis_1d"] = ret_96h.kurt()

    # Extreme return frequency (regime stress indicator)
    ret_abs = df_sym["ret15m"].abs()
    stress_threshold = ret_abs.rolling(288, min_periods=144).quantile(0.95)
    df_sym["regime_stress_freq"] = (ret_abs > stress_threshold).rolling(96, min_periods=48).mean()

    # 4. VOLUME REGIME DETECTION
    # Based on volume-price relationship breakdown

    if "amount" in df_sym.columns:
        # Volume-volatility regime
        vol_vol_corr = (
            df_sym["ret15m"]
            .abs()
            .rolling(96, min_periods=48)
            .corr(df_sym["amount"].rolling(4).mean())  # Smooth volume slightly
        )
        df_sym["regime_vol_volume_corr"] = vol_vol_corr

        # Volume surge indicator (liquidity crisis detection)
        volume_ma = df_sym["amount"].rolling(288, min_periods=144).mean()
        volume_surge = df_sym["amount"] / volume_ma
        df_sym["regime_volume_surge"] = volume_surge

        # Volume regime state (0=normal, 1=surge)
        volume_threshold = volume_surge.rolling(672, min_periods=336).quantile(0.85)
        df_sym["regime_volume_state"] = (volume_surge > volume_threshold).astype(int)

    # 5. CROSS-ASSET REGIME INDICATORS (if BTC data available)
    # Based on correlation breakdown and flight-to-safety patterns

    if btc_ret_ref is not None:
        try:
            # Align symbol data with BTC returns
            symbol_indexed = df_sym.set_index("datetime")["ret15m"]
            btc_aligned = btc_ret_ref.reindex(symbol_indexed.index)

            # Rolling correlation with BTC (regime indicator)
            correlation_windows = [96, 288, 672]
            for window in correlation_windows:
                btc_corr = symbol_indexed.rolling(window, min_periods=max(1, window // 2)).corr(
                    btc_aligned
                )
                df_sym[f"regime_btc_corr_{window}"] = btc_corr.values

                # Correlation regime state (0=decoupled, 1=coupled)
                corr_threshold = 0.3  # Research-based threshold for crypto correlation
                df_sym[f"regime_btc_corr_state_{window}"] = (
                    (btc_corr.abs() > corr_threshold).astype(int).values
                )

            # Beta instability (regime change indicator)
            btc_var = btc_aligned.rolling(288, min_periods=144).var()
            cov = symbol_indexed.rolling(288, min_periods=144).cov(btc_aligned)
            beta = cov / btc_var
            beta_instability = beta.rolling(96, min_periods=48).std()
            df_sym["regime_beta_instability"] = beta_instability.values

        except Exception as e:
            logger.warning(f"Failed to compute BTC regime features: {e}")

    # 6. REGIME TRANSITION INDICATORS
    # Detect when markets are transitioning between regimes

    # Volatility regime transitions
    vol_state_96 = df_sym.get("regime_vol_state_96", pd.Series(0, index=df_sym.index))
    df_sym["regime_vol_transition"] = vol_state_96.diff().abs()

    # Momentum regime transitions
    momentum_96 = df_sym.get("regime_momentum_96", pd.Series(0, index=df_sym.index))
    momentum_direction = (momentum_96 > 0).astype(int)
    df_sym["regime_momentum_transition"] = momentum_direction.diff().abs()

    # Composite regime score (weighted combination)
    # Higher score = more stressed/unstable regime
    regime_components = []

    if "regime_vol_state_96" in df_sym.columns:
        regime_components.append(0.3 * df_sym["regime_vol_state_96"])
    if "regime_stress_freq" in df_sym.columns:
        regime_components.append(0.3 * df_sym["regime_stress_freq"].fillna(0))
    if "regime_volume_state" in df_sym.columns:
        regime_components.append(0.2 * df_sym["regime_volume_state"])
    if "regime_vol_transition" in df_sym.columns:
        regime_components.append(0.2 * df_sym["regime_vol_transition"].fillna(0))

    if regime_components:
        df_sym["regime_composite_score"] = sum(regime_components)

        # Regime classification based on composite score
        score = df_sym["regime_composite_score"]
        conditions = [
            score <= 0.2,  # Low stress
            (score > 0.2) & (score <= 0.5),  # Medium stress
            score > 0.5,  # High stress
        ]
        regime_labels = [0, 1, 2]  # 0=stable, 1=transitional, 2=stressed
        df_sym["regime_classification"] = np.select(conditions, regime_labels, default=1)

    logger.debug(
        f"Added {sum(1 for col in df_sym.columns if col.startswith('regime_'))} regime detection features"
    )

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
    try:
        df.to_parquet(path, engine="pyarrow", index=False, compression="zstd")
    except Exception:
        df.to_parquet(path, index=False)
    logger.info("Wrote part %s (rows=%d, cols=%d)", path.name, len(df), df.shape[1])
    return path


def _concat_parts_to_single(parts: list[Path], out_path: Path) -> None:
    """Concatenate many part files into a single parquet reliably.

    Prefer pyarrow writer with append where available; otherwise, skip writing
    the single file and rely on reading from full_parts during inference.
    """
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        # Remove existing file to avoid schema conflicts
        if out_path.exists():
            out_path.unlink()
        writer: pq.ParquetWriter | None = None
        try:
            for i, p in enumerate(parts, 1):
                df = pd.read_parquet(p, engine="fastparquet")
                table = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema)
                writer.write_table(table)
                logger.info("Appended part %s (%d/%d)", p.name, i, len(parts))
        finally:
            if writer is not None:
                writer.close()
        return
    except Exception:
        logger.warning(
            "pyarrow append not available; skipping single-file write. Inference will read from full_parts/."
        )
        return


def build_full_features(config_path: str) -> FullFeatureOutputs:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"]).resolve()
    winsor_pct = float(cfg["features"].get("winsorize_pct", 0.02))
    cs_enable = bool(cfg["features"].get("cross_sectional_zscore", True))
    symbol_chunk_size = int(cfg["features"].get("symbol_chunk_size", 20))
    max_rows_per_chunk = int(cfg["features"].get("max_rows_per_chunk", 100000))
    extra_externals = bool(cfg["features"].get("externals", {}).get("enable", True))
    add_interactions = bool(cfg["features"].get("externals", {}).get("add_interactions", True))
    force_recompute_parts = bool(cfg["features"].get("force_recompute_parts", False))
    # New toggles to disable low-importance feature families without breaking defaults
    disable_indicators = bool(cfg["features"].get("disable_indicators", False))
    disable_macd_hist = bool(cfg["features"].get("disable_macd_hist", False))
    exclude_resid_h4 = bool(cfg["features"].get("exclude_residual_h4", False))

    # Advanced features configuration
    advanced_config = cfg["features"].get("advanced_features", {})
    enable_advanced = bool(advanced_config.get("enable", True))

    # Cross-sectional strategy configuration
    cs_strategy = cfg["features"].get("cross_sectional_strategy", {})
    cs_mode = cs_strategy.get("mode", "both")  # "cs_only", "base_only", "both"

    base, canon = load_base_and_canonical(artifacts_dir)
    df = base.merge(canon, on=["datetime", "symbol"], how="left")
    # Precompute daily BTC regimes once
    btc_regimes = _compute_btc_daily_regimes(base)

    # Prepare BTC/ETH reference for residualization from base columns
    ret_like_cols = [
        c
        for c in base.columns
        if c.startswith("logret_vwap_")
        and any(
            x in c for x in (["16", "48", "96"] if exclude_resid_h4 else ["4", "16", "48", "96"])
        )
    ]
    btc_ref = base.loc[base["symbol"] == BTC_SYMBOL, ["datetime", *ret_like_cols, "ret15m"]].copy()
    eth_ref = base.loc[base["symbol"] == ETH_SYMBOL, ["datetime", *ret_like_cols, "ret15m"]].copy()

    btc_ret_series = btc_ref.set_index("datetime")["ret15m"].sort_index()
    eth_ret_series = (
        eth_ref.set_index("datetime")["ret15m"].sort_index() if not eth_ref.empty else None
    )

    part_dir = artifacts_dir / "phase5" / "parts"
    parts: list[Path] = []
    if part_dir.exists() and list(part_dir.glob("part_*.parquet")) and not force_recompute_parts:
        logger.info("Reusing existing per-symbol parts in %s", part_dir)
        parts = sorted(part_dir.glob("part_*.parquet"))
    else:
        # Compute features symbol-by-symbol and spill to part files to reduce memory
        symbols = sorted(df["symbol"].dropna().unique().tolist())
        logger.info(
            "Computing features per symbol for %d symbols (chunk size=%d)",
            len(symbols),
            symbol_chunk_size,
        )
        buf: list[pd.DataFrame] = []
        part_idx = 0
        current_rows = 0
        for i, sym in enumerate(symbols, 1):
            df_sym = df[df["symbol"] == sym]
            df_feat = add_features_per_symbol(
                df_sym,
                btc_ret_ref=btc_ret_series,
                eth_ret_ref=eth_ret_series,
                enable_indicators=not disable_indicators,
                enable_macd_hist=not disable_macd_hist,
                enable_advanced_features=enable_advanced,
                advanced_config=advanced_config,
            )
            df_feat = _downcast_numeric(df_feat)
            buf.append(df_feat)
            current_rows += len(df_feat)

            # Write chunk when hitting symbol limit, row limit, or at end
            if (
                (i % symbol_chunk_size) == 0
                or current_rows >= max_rows_per_chunk
                or i == len(symbols)
            ):
                chunk = pd.concat(buf, axis=0, ignore_index=True)
                part_idx += 1
                parts.append(_write_part(chunk, part_dir, part_idx))
                # Free memory immediately
                del chunk
                buf = []
                current_rows = 0
                logger.info("... %d/%d symbols processed", i, len(symbols))

    # Load and derive external features (temporal only, per datetime)
    derived_externals = (
        load_and_derive_externals(artifacts_dir) if extra_externals else pd.DataFrame()
    )

    # Log expected feature counts for verification
    base_original_features = (
        len(VOL_WINDOWS) * 4  # rv_std, rv_ewm, ret_skew, ret_kurt per window
        + len(VOL_WINDOWS)  # parkinson per window
        + len(AMOUNT_WINDOWS)  # amount_surprise per window
        + len(VWAP_DEV_WINDOWS)  # vwap_dev per window
        + len(TREND_WINDOWS)  # trend_slope per window
        + 3  # reversal features (rev_4_48, rev_16_96, rev_48_288)
        + 3  # MACD features (macd, macd_signal, macd_hist)
        + 2  # RSI only (rsi_14, stochastic cut: -2)
        + 2  # BTC beta features (beta_btc_288, beta_btc_672)
    )

    # New advanced features count (after Phase 1 cuts)
    new_advanced_features = (
        5  # Volume momentum: obv, pvt, volume_roc_24/96/288
        + 0  # Volume acceleration: REMOVED (3 features cut)
        + 3  # Relative volume: relative_volume_96/288/672 (percentiles cut: -3)
        + 1  # CCI: cci_20 only (cci_50/100 cut: -2)
        + 5  # Price acceleration: price_acceleration, price_accel_sma_12/48/96 (jerk cut: -4)
        + 6  # Volatility momentum: shorter windows only (vol_of_vol_672 cut: -3)
        + 2  # Momentum quality: momentum_consistency_96/288, risk_adj_momentum_96/288/672 (3)
        + 3  # Risk adjusted momentum (correcting count)
        + 3  # Liquidity: amihud_illiquidity, hl_liquidity, vw_hl_spread
        + 6  # BTC leadership only: btc_lead_1/4/12, btc_cross_corr_1/4/12 (ETH cut: -6)
    )

    expected_base_features = base_original_features + new_advanced_features
    expected_external_features = (
        len(derived_externals.columns) - 1 if not derived_externals.empty else 0
    )  # minus datetime
    logger.info(
        "Expected features - Base: %d, External: %d",
        expected_base_features,
        expected_external_features,
    )
    if not derived_externals.empty:
        logger.info(
            "External feature columns: %s", list(derived_externals.columns[1:11])
        )  # Show first 10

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

    full_part_idx = 0
    models_dir = Path("artifacts") / "phase7" / "models"
    feat_file = models_dir / "feature_cols.json"
    trained_feature_cols: list[str] | None = None
    if feat_file.exists():
        try:
            import json as _json

            trained_feature_cols = _json.loads(feat_file.read_text())
            logger.info(
                "Pruning to trained feature set (n=%d) to reduce output size",
                len(trained_feature_cols),
            )
        except Exception:
            trained_feature_cols = None

    # Process each part individually to minimize memory usage
    for i, p in enumerate(parts, 1):
        try:
            chunk_df = pd.read_parquet(p, engine="pyarrow")
        except Exception:
            chunk_df = pd.read_parquet(p)

        logger.info(
            "Processing part %d/%d: %s (rows=%d, cols=%d)",
            i,
            len(parts),
            p.name,
            len(chunk_df),
            chunk_df.shape[1],
        )

        # Merge derived externals if present (memory efficient)
        if not derived_externals.empty:
            # Only merge columns we don't already have to avoid duplication
            external_cols = [
                c for c in derived_externals.columns if c not in chunk_df.columns or c == "datetime"
            ]
            if len(external_cols) > 1:  # More than just datetime
                before_cols = chunk_df.shape[1]
                chunk_df = chunk_df.merge(
                    derived_externals[external_cols], on="datetime", how="left"
                )
                logger.info(
                    "Added %d external features: %s",
                    chunk_df.shape[1] - before_cols,
                    external_cols[1:6],
                )  # Show first 5

            # Optional interactions: ext_vix_z_30d × beta_btc_672
            if (
                add_interactions
                and "beta_btc_672" in chunk_df.columns
                and "ext_vix_z_30d" in chunk_df.columns
            ):
                chunk_df["ext_vix_z30d_x_beta672"] = (
                    chunk_df["beta_btc_672"] * chunk_df["ext_vix_z_30d"]
                )
                logger.info("Added interaction feature: ext_vix_z30d_x_beta672")

        # Residualize using full BTC/ETH refs
        chunk_df = approximate_residualize_vs_btc_eth(
            chunk_df, ret_like_cols, btc_ref, eth_ref, window=672
        )

        # Merge regime flags per day
        chunk_df["date"] = pd.to_datetime(chunk_df["datetime"], utc=True).dt.floor("D")
        chunk_df = chunk_df.merge(btc_regimes, on="date", how="left")

        if cs_enable and cs_mode != "base_only":
            exclude = {"datetime", "symbol", "fwd_24h_return"}
            # Exclude externals and their derivatives from cross-sectional z-scoring
            exclude.update([c for c in chunk_df.columns if c.startswith("ext_")])
            # Exclude regime flags and helper date column from CS z-scoring
            exclude.update({"date", "regime_is_high_vol", "regime_is_up"})
            # If we know the trained features, only CS-score columns whose *_cs are used
            if trained_feature_cols is not None:
                cs_needed = {c for c in trained_feature_cols if c.endswith("_cs")}
                base_needed = {c[:-3] for c in cs_needed}
                # Include residualized bases if their cs form is needed
                base_needed.update(
                    {
                        c.replace("_resid_cs", "_resid")[:-3]
                        for c in cs_needed
                        if c.endswith("_resid_cs")
                    }
                )
                feature_cols = [
                    c
                    for c in chunk_df.columns
                    if c in base_needed and chunk_df[c].dtype.kind in ("f", "i")
                ]
            else:
                feature_cols = [
                    c
                    for c in chunk_df.columns
                    if c not in exclude and chunk_df[c].dtype.kind in ("f", "i")
                ]
            before_cs = chunk_df.shape[1]
            chunk_df = cross_sectional_winsorize_zscore(chunk_df, feature_cols, pct=winsor_pct)
            cs_features_added = chunk_df.shape[1] - before_cs
            logger.info("Added %d cross-sectional z-scored features (*_cs)", cs_features_added)

            # Apply cross-sectional strategy
            if cs_mode == "cs_only":
                # Keep only CS versions, drop base versions (except externals and keys)
                base_feature_cols = [c for c in feature_cols if c + "_cs" in chunk_df.columns]
                cols_to_drop = [c for c in base_feature_cols if c not in exclude]
                if cols_to_drop:
                    chunk_df = chunk_df.drop(columns=cols_to_drop)
                    logger.info(
                        "CS-only mode: dropped %d base features, kept %d CS features",
                        len(cols_to_drop),
                        cs_features_added,
                    )

        # Optional pruning: keep only keys, target, and trained feature columns if available
        if trained_feature_cols is not None:
            keep = {"datetime", "symbol", "fwd_24h_return"}
            keep.update([c for c in trained_feature_cols if c in chunk_df.columns])
            chunk_df = chunk_df[[c for c in chunk_df.columns if c in keep]]

        # Write processed batch to temp part (compressed)
        full_part_idx += 1
        part_out = final_parts_dir / f"full_part_{full_part_idx:05d}.parquet"

        # Log final feature summary
        feature_cols_final = [
            c for c in chunk_df.columns if c not in {"datetime", "symbol", "fwd_24h_return", "date"}
        ]
        external_features = [c for c in feature_cols_final if c.startswith("ext_")]
        cs_features = [c for c in feature_cols_final if c.endswith("_cs")]
        base_features = [
            c for c in feature_cols_final if not c.startswith("ext_") and not c.endswith("_cs")
        ]

        logger.info(
            "Final feature summary - Base: %d, External: %d, Cross-sectional: %d, Total: %d",
            len(base_features),
            len(external_features),
            len(cs_features),
            len(feature_cols_final),
        )

        try:
            chunk_df.to_parquet(part_out, engine="pyarrow", index=False, compression="zstd")
        except Exception:
            chunk_df.to_parquet(part_out, index=False)

        # Immediately free memory
        del chunk_df
        gc.collect()  # Force garbage collection

        # Free disk: delete consumed per-symbol part
        try:
            p.unlink()
        except Exception:
            pass

    # Concatenate all processed parts into the final single parquet
    final_parts = sorted(final_parts_dir.glob("full_part_*.parquet"))
    if not final_parts:
        logger.warning(
            "No processed parts found in %s; skipping single-file write", final_parts_dir
        )
        # Write an empty file placeholder for compatibility
        pd.DataFrame().to_parquet(out_path, engine="fastparquet", index=False)
    else:
        # Verify symbol coverage before concatenating
        logger.info("Verifying symbol coverage across %d parts", len(final_parts))
        all_symbols_in_parts = set()
        total_rows = 0
        for part in final_parts:
            try:
                part_df = pd.read_parquet(part, engine="pyarrow", columns=["symbol"])
            except Exception:
                part_df = pd.read_parquet(part, columns=["symbol"])
            part_symbols = set(part_df["symbol"].unique())
            all_symbols_in_parts.update(part_symbols)
            total_rows += len(part_df)
            logger.info("Part %s: %d symbols, %d rows", part.name, len(part_symbols), len(part_df))

        original_symbols = set(df["symbol"].dropna().unique())
        if len(all_symbols_in_parts) != len(original_symbols):
            logger.warning(
                "Symbol count mismatch! Original: %d, In parts: %d",
                len(original_symbols),
                len(all_symbols_in_parts),
            )
            missing_symbols = original_symbols - all_symbols_in_parts
            extra_symbols = all_symbols_in_parts - original_symbols
            if missing_symbols:
                logger.warning("Missing symbols: %s", sorted(list(missing_symbols))[:10])
            if extra_symbols:
                logger.warning("Extra symbols: %s", sorted(list(extra_symbols))[:10])
        else:
            logger.info(
                "✓ Symbol coverage verified: %d symbols, %d total rows",
                len(all_symbols_in_parts),
                total_rows,
            )

        # Stream-concatenate parts to avoid loading everything into memory at once
        _concat_parts_to_single(final_parts, out_path)
    # Cleanup: remove initial per-symbol parts to free disk
    try:
        parts_dir = artifacts_dir / "phase5" / "parts"
        if parts_dir.exists():
            for fp in list(parts_dir.glob("part_*.parquet")):
                try:
                    fp.unlink()
                except Exception:
                    pass
            try:
                parts_dir.rmdir()
            except Exception:
                pass
            logger.info("Deleted initial per-symbol parts to free disk: %s", parts_dir)
    except Exception:
        pass
    logger.info(
        "Wrote full features to %s (or using full_parts/ if single-file write was skipped)",
        out_path,
    )
    return FullFeatureOutputs(features_parquet_path=out_path)


def cli() -> None:
    parser = argparse.ArgumentParser(description="Full feature engineering (Phase 5)")
    parser.add_argument("--config", type=str, default="config/run.yaml")
    args = parser.parse_args()
    outputs = build_full_features(args.config)
    print(f"Wrote full features to: {outputs.features_parquet_path}")


if __name__ == "__main__":
    cli()
