from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    import fastparquet as fp
except Exception:  # pragma: no cover
    fp = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a Parquet file to CSV (chunked by row groups)"
    )
    parser.add_argument("--input", required=True, help="Path to input .parquet file")
    parser.add_argument(
        "--output",
        help="Path to output .csv (or .csv.gz if --compression gzip). Defaults to input with .csv next to it.",
    )
    parser.add_argument("--columns", nargs="*", help="Optional list of columns to include")
    parser.add_argument(
        "--query", type=str, help="Optional pandas query string to filter rows per chunk"
    )
    parser.add_argument(
        "--compression",
        choices=["none", "gzip"],
        default="none",
        help="CSV compression",
    )
    parser.add_argument(
        "--float-format", type=str, default=None, help="Float format for CSV (e.g., '%.6f')"
    )
    parser.add_argument("--date-format", type=str, default=None, help="Datetime format for CSV")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on total rows written (for sampling/testing)",
    )
    return parser.parse_args()


def resolve_output_path(input_path: Path, output_arg: str | None, compression: str) -> Path:
    if output_arg:
        out = Path(output_arg)
    else:
        out = input_path.with_suffix(".csv")
    if compression == "gzip" and not str(out).endswith(".gz"):
        out = out.with_suffix(out.suffix + ".gz")
    return out


def write_csv_chunk(
    df: pd.DataFrame,
    out_path: Path,
    header: bool,
    compression: str,
    float_format: str | None,
    date_format: str | None,
) -> None:
    comp = "gzip" if compression == "gzip" else None
    df.to_csv(
        out_path,
        mode="w" if header else "a",
        header=header,
        index=False,
        compression=comp,
        float_format=float_format,
        date_format=date_format,
    )


def main() -> int:
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}")
        return 1
    if fp is None:
        print("fastparquet is required for chunked conversion. Please install it in the venv.")
        return 1

    out_path = resolve_output_path(in_path, args.output, args.compression)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pf = fp.ParquetFile(str(in_path))

    # Prefer iter_row_groups if present; otherwise read as a single frame
    iter_rg = getattr(pf, "iter_row_groups", None)
    if callable(iter_rg):
        row_groups = getattr(pf, "row_groups", None)
        n_rg = len(row_groups) if row_groups is not None else None
        print("Converting Parquet → CSV")
        print(f"Input:  {in_path}")
        print(f"Output: {out_path}")
        print(f"Row groups: {n_rg if n_rg is not None else 'unknown'}")
        total_written = 0
        header = True
        for rg_idx, df in enumerate(iter_rg(columns=args.columns), start=1):
            if "datetime" in df.columns and not pd.api.types.is_datetime64_any_dtype(
                df["datetime"]
            ):
                try:
                    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
                except Exception:
                    pass
            if args.query:
                try:
                    df = df.query(args.query)
                except Exception as e:
                    print(f"Warning: query failed on row group {rg_idx}: {e}")
            if args.max_rows is not None:
                remaining = args.max_rows - total_written
                if remaining <= 0:
                    break
                if len(df) > remaining:
                    df = df.iloc[:remaining]
            if len(df) == 0:
                continue
            write_csv_chunk(
                df,
                out_path,
                header=header,
                compression=args.compression,
                float_format=args.float_format,
                date_format=args.date_format,
            )
            total_written += len(df)
            header = False
            print(
                f"Wrote {len(df):,} rows from row group {rg_idx}{'' if n_rg is None else f'/{n_rg}'} (total {total_written:,})"
            )
            if args.max_rows is not None and total_written >= args.max_rows:
                break
        print(f"Done. Total rows written: {total_written:,}")
        return 0

    # Fallback: single read
    print("Converting Parquet → CSV (single-chunk fallback)")
    df = pf.to_pandas(columns=args.columns)
    if "datetime" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
        try:
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        except Exception:
            pass
    if args.query:
        try:
            df = df.query(args.query)
        except Exception as e:
            print(f"Warning: query failed: {e}")
    if args.max_rows is not None and len(df) > args.max_rows:
        df = df.iloc[: args.max_rows]
    write_csv_chunk(
        df,
        out_path,
        header=True,
        compression=args.compression,
        float_format=args.float_format,
        date_format=args.date_format,
    )
    print(f"Done. Total rows written: {len(df):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
