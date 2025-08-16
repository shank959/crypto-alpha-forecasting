#!/usr/bin/env python3
"""
Quick fix to append competition-compliant fwd_24h_return to existing full_features.parquet
Uses SIMPLE RETURNS to match competition format: (vwap[t+96] / vwap[t]) - 1
"""

from pathlib import Path

import pandas as pd
import yaml

# Constants - competition uses 96 periods (24h * 4 intervals of 15min)
FWD_HORIZON_STEPS = 96


def compute_competition_forward_return(
    df: pd.DataFrame, steps_ahead: int = FWD_HORIZON_STEPS
) -> pd.Series:
    """
    Compute forward return using COMPETITION METHOD: (vwap[t+steps]/vwap[t]) - 1
    This matches the competition's simple percentage return format.
    """
    print(f"Computing COMPETITION-FORMAT forward return with horizon={steps_ahead} steps")
    future_vwap = df.groupby("symbol")["vwap"].shift(-steps_ahead)

    # COMPETITION METHOD: Simple percentage return (NOT log return)
    fwd_return = (future_vwap / df["vwap"]) - 1

    return fwd_return


def append_competition_target_to_full_features(config_path: str = "config/run.yaml"):
    """Append competition-compliant fwd_24h_return to existing full_features.parquet"""

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"])

    # Paths
    full_features_path = artifacts_dir / "phase5" / "full_features.parquet"
    canonical_path = artifacts_dir / "phase2" / "canonical_15m.parquet"

    print("📊 Loading existing full_features.parquet...")
    full_df = pd.read_parquet(full_features_path)
    print(f"   Shape: {full_df.shape}")
    print(f"   Columns: {len(full_df.columns)}")

    # Check if fwd_24h_return already exists (might be wrong format)
    if "fwd_24h_return" in full_df.columns:
        print("⚠️  fwd_24h_return already exists - will replace with competition format")
        full_df = full_df.drop(columns=["fwd_24h_return"])

    print("📊 Loading canonical_15m.parquet...")
    canonical_df = pd.read_parquet(canonical_path)
    canonical_df["datetime"] = pd.to_datetime(canonical_df["datetime"], utc=True)
    print(f"   Shape: {canonical_df.shape}")

    print("🧮 Computing COMPETITION-FORMAT fwd_24h_return...")
    print("   Using formula: (vwap[t+96] / vwap[t]) - 1")
    canonical_df["fwd_24h_return"] = compute_competition_forward_return(
        canonical_df, steps_ahead=FWD_HORIZON_STEPS
    )

    # Keep only what we need for merge
    target_df = canonical_df[["datetime", "symbol", "fwd_24h_return"]].copy()

    print("🔗 Merging target with full_features...")
    # Ensure datetime alignment
    full_df["datetime"] = pd.to_datetime(full_df["datetime"], utc=True)

    # Merge on datetime + symbol
    merged_df = full_df.merge(target_df, on=["datetime", "symbol"], how="left")

    print("✅ Merge complete:")
    print(f"   Original shape: {full_df.shape}")
    print(f"   Merged shape: {merged_df.shape}")
    print(f"   Target NaN count: {merged_df['fwd_24h_return'].isna().sum()}")
    print(f"   Target coverage: {(~merged_df['fwd_24h_return'].isna()).mean():.2%}")

    # Validate target range (should be reasonable for crypto returns)
    valid_targets = merged_df["fwd_24h_return"].dropna()
    if len(valid_targets) > 0:
        print("📈 Target statistics:")
        print(f"   Min: {valid_targets.min():.4f} ({valid_targets.min()*100:.2f}%)")
        print(f"   Max: {valid_targets.max():.4f} ({valid_targets.max()*100:.2f}%)")
        print(f"   Mean: {valid_targets.mean():.4f} ({valid_targets.mean()*100:.2f}%)")
        print(f"   Std: {valid_targets.std():.4f} ({valid_targets.std()*100:.2f}%)")

    # Backup original file
    backup_path = artifacts_dir / "phase5" / "full_features_backup.parquet"
    print(f"💾 Creating backup at {backup_path}")
    full_df.to_parquet(backup_path, engine="pyarrow", index=False, compression="zstd")

    # Save updated file
    print("💾 Saving updated full_features.parquet with COMPETITION-FORMAT target...")
    merged_df.to_parquet(full_features_path, engine="pyarrow", index=False, compression="zstd")

    print("🎉 Success! Competition-format fwd_24h_return appended to full_features.parquet")
    print(f"   Final columns: {len(merged_df.columns)}")
    print(f"   Target column: {'fwd_24h_return' in merged_df.columns}")
    print("   📝 Target format: Simple percentage return (compatible with competition)")


if __name__ == "__main__":
    append_competition_target_to_full_features()
