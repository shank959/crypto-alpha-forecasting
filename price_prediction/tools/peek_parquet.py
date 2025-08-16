from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quickly preview a Parquet file")
    parser.add_argument("--path", required=True, help="Path to .parquet file")
    parser.add_argument("--limit", type=int, default=20, help="Number of rows to display")
    parser.add_argument(
        "--columns",
        nargs="*",
        help="Optional list of columns to display (space-separated)",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Optional pandas query string to filter rows before display (e.g., symbol == 'BTCUSDT')",
    )
    parser.add_argument(
        "--mode",
        choices=["rows", "row", "stats"],
        default="rows",
        help="Display mode: rows = table, row = first row transposed, stats = non-null summary",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        help="Widen display to show many columns without wrapping",
    )
    parser.add_argument(
        "--drop-allna",
        action="store_true",
        help="Drop columns that are all NaN within the preview slice",
    )
    return parser.parse_args()


def safe_to_datetime(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column in df.columns and not pd.api.types.is_datetime64_any_dtype(df[column]):
        try:
            df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")
        except Exception:
            pass
    return df


def apply_display_options(wide: bool) -> None:
    if wide:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 2000)
        pd.set_option("display.max_colwidth", 200)
    else:
        # Reasonable defaults
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_colwidth", 80)


def main() -> int:
    args = parse_args()
    apply_display_options(args.wide)

    path = Path(args.path)
    if not path.exists():
        print(f"Parquet file not found: {path}")
        return 1

    df = pd.read_parquet(path, engine="fastparquet")
    # Best-effort parse of common time column
    df = safe_to_datetime(df, "datetime")

    print(f"File: {path}")
    print(f"Rows: {len(df):,}  Cols: {df.shape[1]}")
    print("\nSchema:")
    print(df.dtypes.to_string())

    if "datetime" in df.columns:
        min_dt = pd.to_datetime(df["datetime"]).min()
        max_dt = pd.to_datetime(df["datetime"]).max()
        print(f"\nTime range: {min_dt} → {max_dt}")

    if "symbol" in df.columns:
        n_symbols = df["symbol"].nunique(dropna=True)
        top_symbols = df["symbol"].value_counts().head(10).index.tolist() if n_symbols > 0 else []
        print(f"Symbols: {n_symbols}  Top: {top_symbols}")

    preview: pd.DataFrame = df
    if args.query:
        try:
            preview = df.query(args.query)
            print(f"\nApplied query: {args.query} → {len(preview):,} rows")
        except Exception as e:
            print(f"\nQuery error: {e}. Showing unfiltered preview.")
            preview = df

    # Column filtering
    cols: list[str] | None = args.columns if args.columns else None
    if cols:
        missing = [c for c in cols if c not in preview.columns]
        if missing:
            print(f"\nWarning: missing columns: {missing}")
            cols = [c for c in cols if c in preview.columns]
    slice_df = preview if not cols else preview[cols]

    # Drop columns that are all NaN in the preview slice
    if args.drop_allna:
        non_allna_cols = [
            c for c in slice_df.columns if not slice_df[c].head(args.limit).isna().all()
        ]
        if len(non_allna_cols) != len(slice_df.columns):
            dropped = [c for c in slice_df.columns if c not in non_allna_cols]
            print(f"\nDropped all-NaN columns in preview: {len(dropped)}")
        slice_df = slice_df[non_allna_cols]

    if args.mode == "stats":
        head_df = slice_df.head(args.limit)
        nn = head_df.notna().sum()
        nn_pct = (nn / len(head_df) * 100.0).round(2)
        stats = pd.DataFrame({"non_null": nn, "non_null_pct": nn_pct, "dtype": head_df.dtypes})
        print("\nColumn non-null stats (within preview):")
        print(stats.sort_values(["non_null", "non_null_pct"], ascending=False).to_string())
        return 0

    if args.mode == "row":
        if len(slice_df) == 0:
            print("\nNo rows to display")
            return 0
        row = slice_df.iloc[0]
        row_df = row.to_frame(name="value")
        print("\nFirst row (transposed):")
        print(row_df.to_string())
        return 0

    # Default: rows mode
    print("\nSample:")
    print(slice_df.head(args.limit).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
