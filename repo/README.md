# Avenir Crypto Challenge – Research Repo

This repository contains a reproducible environment and scaffold for the 24h cross-sectional return modeling project.

## Quickstart

1. Create and activate a virtual environment and install pinned deps:

```bash
make install
```

2. Verify linters/formatters run cleanly:

```bash
make lint
```

3. Apply formatting and hooks as needed:

```bash
make format && make precommit
```

## Data path & parquet

- The config points `data.raw_path` to `avenir-hku-web/kline_data/` on this machine. Adjust in `config/run.yaml` if needed.
- On Python 3.13/macOS, parquet IO uses `fastparquet` (installed). If you prefer `pyarrow`, install a compatible wheel and set `engine="pyarrow"` where applicable.

## Notes on reproducibility

- Exact weight reproducibility is not enforced. The project is designed to be trainable locally by judges and produce predictions per the competition rules without deterministic seeding.

## Importing competition helpers

- The competition provides a top-level `utils.py` in the workspace root. Code under `repo/` uses `repo/common/path_bootstrap.py` to add the project root to `sys.path`, so you can do:

```python
import utils  # this resolves to the competition-provided utils.py at the workspace root
```

## Layout

- `config/run.yaml`: central configuration skeleton
- `features/`, `metrics/`, `cv/`, `models/`, `training/`, `inference/`, `external_data/`: module stubs
- `repo/common/path_bootstrap.py`: ensures root-level `utils.py` is importable from within `repo/`
- `reports/`: outputs and dashboards (ignored by linters)

## Tooling

- Black, isort, Ruff (configured in `pyproject.toml`)
- Pre-commit hooks (`.pre-commit-config.yaml`)

The `requirements.txt` is pinned to ensure a consistent environment; use `make freeze` to capture a full lock snapshot for exact replication.

## Progress log

- Phase 2 – Data ingestion & alignment

  - Command: `make phase2`
  - Output:
    - `artifacts/phase2/canonical_15m.parquet` – long table with `datetime` (UTC), `symbol`, `open/high/low/close`, `vwap`, `amount`, `ret15m`.
      - Aligned to canonical 15m grid, NAs dropped, last 96 bars per symbol removed (right-edge truncation).
    - `artifacts/phase2/coverage_report.csv` – per-symbol counts and date coverage.

- Phase 3 – Target & base features (end-at-t)

  - Command: `make features`
  - Output:
    - `artifacts/phase3/base_features.parquet`
      - Columns: `datetime`, `symbol`, `vwap`, `amount`, `ret15m`, `fwd_24h_return`, and base log returns like `logret_vwap_1, 4, 16, 48, 96, 288, 672`.
      - Leakage guard: all feature windows end at t; explicit validation; NAs dropped for label/features.

- Phase 4 – External data pipeline & caching
  - Command: `make externals`
  - Inputs: place cached parquet files under `external_data/` (optional; missing files are skipped):
    - Daily: `fear_greed.parquet` with columns `[date or datetime, fg_index]`, `vix.parquet` with `[date or datetime, vix]`.
    - Intraday: `btc_iv.parquet` (`[datetime, iv]`), `eth_iv.parquet` (`[datetime, iv]`), `funding.parquet` (`[datetime, funding]`), `open_interest.parquet` (`[datetime, open_interest]`).
  - Output:
    - `artifacts/phase4/external_features.parquet` – external features aligned to ≤ t and broadcast per timestamp to all symbols.
    - `artifacts/phase4/manifest.json` – file paths included, with notes on alignment rules.
