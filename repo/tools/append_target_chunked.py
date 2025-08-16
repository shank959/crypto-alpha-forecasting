#!/usr/bin/env python3
"""
Memory-efficient fix to append competition-format fwd_24h_return to full_features.parquet
Processes in chunks to avoid memory issues.
"""

import gc
from pathlib import Path

import pandas as pd
import yaml

# Constants
FWD_HORIZON_STEPS = 96


def compute_competition_forward_return(
    df: pd.DataFrame, steps_ahead: int = FWD_HORIZON_STEPS
) -> pd.Series:
    """Compute forward return using COMPETITION METHOD: (vwap[t+steps]/vwap[t]) - 1"""
    print(f"Computing COMPETITION-FORMAT forward return with horizon={steps_ahead} steps")
    future_vwap = df.groupby("symbol")["vwap"].shift(-steps_ahead)
    fwd_return = (future_vwap / df["vwap"]) - 1
    return fwd_return


def append_target_chunked(config_path: str = "config/run.yaml"):
    """Memory-efficient target addition using chunked processing"""

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    artifacts_dir = Path(cfg["output"]["artifacts_dir"])

    # Paths
    full_features_path = artifacts_dir / "phase5" / "full_features.parquet"
    canonical_path = artifacts_dir / "phase2" / "canonical_15m.parquet"
    temp_output_path = artifacts_dir / "phase5" / "full_features_with_target.parquet"

    print("📊 Loading canonical_15m.parquet for target computation...")
    canonical_df = pd.read_parquet(canonical_path)
    canonical_df["datetime"] = pd.to_datetime(canonical_df["datetime"], utc=True)
    print(f"   Shape: {canonical_df.shape}")

    print("🧮 Computing COMPETITION-FORMAT fwd_24h_return...")
    canonical_df["fwd_24h_return"] = compute_competition_forward_return(
        canonical_df, steps_ahead=FWD_HORIZON_STEPS
    )

    # Keep only what we need for merge
    target_df = canonical_df[["datetime", "symbol", "fwd_24h_return"]].copy()
    del canonical_df
    gc.collect()

    print("📊 Processing full_features in chunks...")

    # Read full_features in chunks and merge target
    chunk_size = 1_000_000  # 1M rows per chunk
    chunks_written = 0

    try:
        # Read parquet in chunks using pyarrow
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(full_features_path)
        total_rows = parquet_file.metadata.num_rows

        print(f"   Total rows: {total_rows:,}")
        print(f"   Processing in chunks of {chunk_size:,} rows")

        # Initialize parquet writer
        writer = None
        schema = None

        for i, batch in enumerate(parquet_file.iter_batches(batch_size=chunk_size)):
            chunk_df = batch.to_pandas()
            print(f"   Chunk {i+1}: {len(chunk_df):,} rows")

            # Ensure datetime alignment
            chunk_df["datetime"] = pd.to_datetime(chunk_df["datetime"], utc=True)

            # Merge with target
            merged_chunk = chunk_df.merge(target_df, on=["datetime", "symbol"], how="left")

            print(
                f"     After merge: {len(merged_chunk):,} rows, {len(merged_chunk.columns)} columns"
            )
            print(f"     Target coverage: {(~merged_chunk['fwd_24h_return'].isna()).mean():.2%}")

            # Convert back to pyarrow table
            table = pyarrow.Table.from_pandas(merged_chunk)

            # Initialize writer with first chunk's schema
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(temp_output_path, schema, compression="zstd")

            # Write chunk
            writer.write_table(table)
            chunks_written += 1

            # Clean up
            del chunk_df, merged_chunk, table
            gc.collect()

        # Close writer
        if writer:
            writer.close()

        print(f"✅ Successfully processed {chunks_written} chunks")

        # Verify the output
        print("🔍 Verifying output...")
        final_df = pd.read_parquet(temp_output_path)
        print(f"   Final shape: {final_df.shape}")
        print(f"   Has fwd_24h_return: {'fwd_24h_return' in final_df.columns}")

        if "fwd_24h_return" in final_df.columns:
            target_stats = final_df["fwd_24h_return"].dropna()
            print(
                f"   Target stats: min={target_stats.min():.4f}, max={target_stats.max():.4f}, mean={target_stats.mean():.4f}"
            )
            print(f"   Target NaN count: {final_df['fwd_24h_return'].isna().sum()}")

        # Replace original file
        backup_path = artifacts_dir / "phase5" / "full_features_backup_chunked.parquet"
        print(f"💾 Creating backup at {backup_path}")
        full_features_path.rename(backup_path)

        print(f"💾 Moving new file to {full_features_path}")
        temp_output_path.rename(full_features_path)

        print("🎉 Success! Competition-format fwd_24h_return added to full_features.parquet")

    except Exception as e:
        print(f"❌ Error: {e}")
        # Clean up temp file if it exists
        if temp_output_path.exists():
            temp_output_path.unlink()
        raise


if __name__ == "__main__":
    # Import pyarrow here to check if available
    try:
        import pyarrow
    except ImportError:
        print("❌ PyArrow not available. Please install: pip install pyarrow")
        exit(1)

    append_target_chunked()
