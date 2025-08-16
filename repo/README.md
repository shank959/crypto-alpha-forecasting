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

## Parquet preview options (no extension required)

- **Built-in CLI (recommended)**

  - Quick schema/row/time-range preview of any `.parquet`:

    ```bash
    make peek FILE=artifacts/phase2/canonical_15m.parquet LIMIT=20
    make peek FILE=artifacts/phase3/base_features.parquet LIMIT=30
    make peek FILE=artifacts/phase4/external_features.parquet LIMIT=50
    ```

  - Filtering and column selection:

    ```bash
    .venv/bin/python tools/peek_parquet.py --path artifacts/phase3/base_features.parquet \
      --query "symbol == 'BTCUSDT'" --columns datetime symbol vwap fwd_24h_return --limit 15
    ```

- **Python one-liners**

```bash
.venv/bin/python -c "import pandas as pd; df=pd.read_parquet('artifacts/phase3/base_features.parquet', engine='fastparquet'); print(df.head(10).to_string(index=False))"
```

- **DuckDB (optional install)**

```bash
.venv/bin/python -c "import duckdb; print(duckdb.query(\"select * from 'artifacts/phase3/base_features.parquet' limit 5\").to_df())"
```

If you want this, install `duckdb` into the venv.

- Notes
  - No Cursor extension is required. The CLI works from terminal and integrates with our venv.
  - The preview utility tries to parse `datetime` to UTC for range reporting and prints top symbols when present.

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

### Phase 1 – Repo bootstrap & env (Infra)

- Created repo scaffold under `repo/` with the target directory layout from the roadmap.
- Added pinned `requirements.txt` compatible with macOS + Python 3.13 (wheel-only where possible).
- Added `pyproject.toml` with Black/Isort/Ruff config; pre-commit hooks (`.pre-commit-config.yaml`).
- Added `Makefile` with common commands.
- CLI entrypoint `run.py` to load config and verify environment.
- Decision: removed deterministic seed helper per request (non-essential for judges to train and predict).
- Logging: introduced `common/logging_utils.py` to standardize logs; set via `LOG_LEVEL` env var.

Commands

- `make install` (venv + deps + hooks)
- `make run` (sanity check)

### Phase 2 – Data ingestion & alignment (Data)

- Implemented `features/dataset_builder.py` to:
  - Load per-symbol 15m OHLCV(+amount) from parquet using the provided `utils.get_all_symbol_kline`.
  - Enforce UTC; align to a canonical 15m index across the configured date range.
  - No forward fill; drop rows with NA; assert per-symbol monotonic timestamps.
  - Right-edge truncation: drop last 96 bars per symbol to protect label horizon later.
  - Produce coverage report per symbol (rows, first/last timestamps, NA totals).
  - Structured logging throughout.
- Configured path resolution to support both `kline_data/` and `kline_data/train_data/` layouts.

Outputs

- `artifacts/phase2/canonical_15m.parquet`
- `artifacts/phase2/coverage_report.csv`

Commands

- `make phase2`

### Phase 3 – Target & base features (FE)

- Implemented `features/feature_engineering.py` to:
  - Compute `fwd_24h_return = log(vwap[t+96]/vwap[t])` (assumes Phase 2 right-edge truncation).
  - Compute base log returns at multiple horizons using windows that end at t only: `logret_vwap_{1,4,16,48,96,288,672}`.
  - Validate no lookahead (first h rows per symbol are NaN; recompute checks; strict equality within tolerance).
  - Drop rows with NA in any required label/features.
  - Structured logging for visibility.

Outputs

- `artifacts/phase3/base_features.parquet` with columns:
  - `datetime`, `symbol`, `vwap`, `amount`, `ret15m`, `fwd_24h_return`, `logret_vwap_*`.

Commands

- `make features`

### Phase 4 – External data pipeline & caching (Data)

- Implemented `external_data/pipeline.py` to merge cached externals and align to ≤ t:
  - Daily series (prior-day value for all bars of day): Fear & Greed, VIX.
  - Intraday series (last-known ≤ t): BTC/ETH implied vol, funding, open interest.
  - Broadcast aligned external features to the per-timestamp cross-section (all symbols at that bar).
  - Wrote a manifest of files used.
- Implemented `external_data/fetch.py` to fetch:
  - Fear & Greed (Alternative.me API) → `external_data/fear_greed.parquet`.
  - VIX: we accepted your CSV and converted to parquet: `external_data/vix.parquet` (schema `[date, vix]`).
- Structured logging for fetching and alignment.

Inputs expected (place under `external_data/`)

- Daily
  - `fear_greed.parquet`: `[date or datetime, fg_index]` (0–100). Auto-fetch supported.
  - `vix.parquet`: `[date or datetime, vix]`.
- Intraday (hourly preferred; any higher frequency is okay)
  - `btc_iv.parquet`: `[datetime, iv]` (annualized).
  - `eth_iv.parquet`: `[datetime, iv]`.
  - `funding.parquet`: `[datetime, funding]`.
  - `open_interest.parquet`: `[datetime, open_interest]`.

Outputs

- `artifacts/phase4/external_features.parquet` (merged externals at timestamp granularity, per symbol)
- `artifacts/phase4/manifest.json` (data sources used)

Commands

- `python -m external_data.fetch --config config/run.yaml` (fetch daily externals)
- `make externals` (align and merge externals)

### Infra & housekeeping

- `.gitignore` ignores large data/externals: `avenir-hku-web/kline_data/train_data/*.parquet`, `external_data/*.parquet`, `artifacts/`, etc.
  - If parquet files were already tracked, run: `git rm -r --cached avenir-hku-web/kline_data/train_data` then commit.
- Neutral naming: removed “phaseX” from function/class names for clean APIs.
- PEP 8 compliance across new code; automated lint/format with Ruff/Black/Isort.

## Single-file submission consolidation plan (for later)

- Constraint: final submission must be a single `.py` file plus the offline dataset bundle.
- Approach (when ready):
  - Create `submit_single.py` at the repo root. Copy or inline public functions from modules: `features/*`, `cv/*`, `metrics/*`, `models/*`, `training/*`, `inference/*`, `external_data/*`.
  - Flatten imports to standard library and third-party deps only; remove intra-package imports.
  - Inline small helpers from `common/` (e.g., logging and path bootstrap) directly into `submit_single.py`.
  - Add a thin CLI (`Train`/`Run`) that reads `config/run.yaml`-like options from constants or embedded YAML string.
  - Replace file path constants with relative paths and ensure reading/writing happens under `./`.
  - Ensure any external data used is bundled in `external_data/` with a manifest; code should not hit the network.
  - Validate by running end-to-end train/infer with the single file only.
- Recommended order of inlining (later):
  1. `common/logging_utils.py` and any path bootstrap.
  2. `features/dataset_builder.py` and `features/feature_engineering.py` (and `features/full_features.py` when ready).
  3. `metrics/*` and `cv/*` utilities.
  4. `models/*` estimators and training loops.
  5. `inference/*` and submission builder.
  6. `external_data/*` readers (avoid live fetch; use cached parquet only).
- Testing before packaging:
  - Unit checks for no-leakage windows, purge/embargo, and daily weighted Spearman on toy data.
  - A dry run where only `submit_single.py` and the dataset folder exist reproducing metrics and a submission file.

## How to continue from here

- Rebuild everything (optional)

  - `make phase2` → ingestion/alignment
  - `make features` → target + base features
  - `make externals` → merge externals

- Provide remaining externals (optional to boost features)

  - Drop parquet files into `external_data/` per schemas above.
  - Re-run `make externals`.

- Next phases (per roadmap)
  - Phase 5: full feature engineering (momentum/reversal/volatility/volume/trend; winsorize 1–2%, cross-sectional z-score, residualize vs BTC/ETH or PCs).
  - Phase 6: CV splitter (purge 24h + embargo 24–48h) and metrics (daily Spearman & weighted Spearman; decile hit rate).
  - Phase 7–9: baselines (Ridge, XGB with rank-tail weights), ranker (LGBM LambdaRank), ensembling (per-timestamp percentiles).

## Logging

- Set `LOG_LEVEL=INFO` (default) or `DEBUG` when running make targets to see detailed progress in stdout.

## External datasets and alignment (Phase 4)

- Inputs (BTC-only on-chain, daily):
  - `external_data/external_datasets/btc_unique_addresses.parquet` (col: `ext_btc_unique_addresses`)
  - `external_data/external_datasets/btc_confirmed_transactions.parquet` (col: `ext_btc_confirmed_transactions`)
  - `external_data/external_datasets/btc_mvrv.parquet` (col: `ext_btc_mvrv`)
- Inputs (market/micro if available):
  - Fear & Greed: `external_data/external_datasets/fear_greed.parquet` (col: `fg_index`)
  - VIX: `external_data/external_datasets/vix.parquet` (col: `vix`)
  - Funding: `external_data/external_datasets/funding.parquet` (col: `funding`)
  - Open Interest: `external_data/external_datasets/open_interest.parquet` (col: `open_interest`)
  - BTC/ETH IV (optional): `external_data/external_datasets/{btc_iv,eth_iv}.parquet` (col: `iv`)
- Behavior:
  - The externals pipeline prefers files under `external_data/external_datasets/`, falling back to `external_data/` if not found.
  - Daily series are aligned using the prior-day value for all 15m bars of the next day; intraday series use last-known ≤ t.
- Build:
  - `make externals` → writes `artifacts/phase4/external_features.parquet` and a `manifest.json`.

## Utilities (CLI)

- Parquet preview: `tools/peek_parquet.py`
  - Examples:
    - `make peek FILE=artifacts/phase5/full_features.parquet LIMIT=10`
    - `.venv/bin/python tools/peek_parquet.py --path artifacts/phase5/full_features.parquet --mode stats --wide --drop-allna`
- Parquet → CSV: `tools/parquet_to_csv.py`
  - Example (gzip, sample 10k):
    - `.venv/bin/python tools/parquet_to_csv.py --input artifacts/phase5/full_features.parquet --output artifacts/phase5/full_features_sample.csv.gz --compression gzip --max-rows 10000`
  - Make target: `make p2csv IN=... OUT=... COMP=gzip`
- On-chain JSON → Parquet: `external_data/convert_onchain_json.py`
  - Example:
    - `.venv/bin/python external_data/convert_onchain_json.py --config config/run.yaml --src_dir external_data/on-chain-metrics --dst_dir external_data/external_datasets`

## Phase 5 – Full features: performance, externals, reuse

- Memory/time controls (in `config/run.yaml` under `features`):
  - `symbol_chunk_size`: number of symbols per part file (default 20)
  - `force_recompute_parts`: false to reuse `artifacts/phase5/parts/*` (fast path)
  - `cross_sectional_zscore`: true to enable per-timestamp winsorize+z-score
  - `externals.enable`: true to merge externals
  - `externals.add_interactions`: false (simple example like `ext_vix_z30d_x_beta672` can be re-enabled)
- What Phase 5 computes/merges:
  - Per-symbol indicators: volatility (std/EWM/skew/kurt), Parkinson, amount surprises, VWAP deviations, trend slopes, reversals, MACD, RSI, Stochastic, BTC beta (288/672).
  - Residualized returns vs BTC/ETH (EWM betas).
  - Externals: derived temporal indicators are merged by `datetime` and excluded from cross-sectional z-scoring.
- Implementation notes (updated):
  - Final `full_features.parquet` is built by streaming concatenation of processed parts to avoid high memory usage.
  - Trainers read only the required columns (schema-driven), and enforce numeric-only features.
- Run (fast path):
  - `make full_features` (reuses parts; merges externals; residualizes; z-scores; writes `artifacts/phase5/full_features.parquet`).

### Phase 6 – CV splitter (purge+embargo) & metrics utils (Eval)

- TODO (implemented):
  - Time-based CV splitter with purge/embargo per config (`cv/time_split.py`).
  - Metrics: daily Spearman and daily weighted Spearman (`metrics/metrics.py`).
- Usage
  - Splitter quick check:
    - `.venv/bin/python -m cv.time_split --config config/run.yaml --data artifacts/phase5/full_features.parquet`
  - Metrics quick check (requires a prediction column):
    - `.venv/bin/python -m metrics.metrics --data artifacts/phase5/full_features.parquet --y_pred some_pred_col`
- Notes
  - The splitter reads `cv.folds` and `cv.purge_hours` / `cv.embargo_hours` from `config/run.yaml` and returns boolean masks per fold.
  - The weighted Spearman uses squared extreme-emphasis weights on true ranks and computes a Pearson correlation on weighted ranks.

### Phase 7 – Baselines (Modeling)

- Implemented:
  - Rank-tail weighted XGBoost regression (`models/xgb_reg.py`) with early stopping and per-fold OOF evaluation using daily weighted Spearman.
  - Data/utils: feature selection, dataset builder, CV masks, per-timestamp rank-tail sample weights (`models/data_utils.py`).
- Design notes
  - Sample weights per timestamp: `w = (2*((rank−1)/(n−1))−1)^2` on true labels (within-timestamp ranks).
  - Features: all numeric columns except `datetime`, `symbol`, and target are used (includes externals and CS-zscored features). Adjust in `select_feature_columns` if needed.
  - Memory: trainer loads only selected columns and supports reading from `artifacts/phase5/full_parts/`.
- Run
  - `.venv/bin/python -m models.xgb_reg --config config/run.yaml --data artifacts/phase5/full_features.parquet`
  - Outputs OOF per fold to `artifacts/phase7/oof_*.parquet` and logs fold and mean weighted Spearman.
- Hyperparameter tuning (new)
  - Randomized search: `make tune_xgb`
  - Artifacts:
    - Results CSV: `artifacts/phase7/xgb_tuning.csv`
    - Best params YAML: `artifacts/phase7/xgb_best_params.yaml`
  - Current best params are reflected in `config/run.yaml` under `model.xgb`.

### Phase 8 – Ranker (LightGBM LambdaRank)

- Implemented:
  - LightGBM ranker with LambdaRank objective and timestamp-based query groups (`models/lgbm_rank.py`).
  - Grouping: each 15m timestamp forms one query; all coins at that time are in the group.
  - Evaluation: per-fold daily weighted Spearman on validation predictions; OOF saved.
- Usage
  - Install/update deps if needed: `make install` (adds `lightgbm`).
  - Train:
    - `make train_lgbm_rank`
  - Outputs
    - OOF predictions: `artifacts/models/lgbm_rank_oof.parquet`
    - Feature importance (gain): `artifacts/models/lgbm_rank_importance.csv`
- Tuning (new)
  - Randomized search: `make tune_lgbm`
  - Artifacts:
    - Results CSV: `artifacts/models/lgbm_rank_tuning.csv`
    - Best params YAML: `artifacts/models/lgbm_rank_best_params.yaml`
  - Current best params are reflected in `config/run.yaml` under `model.lgbm_rank`.

## Config keys (quick reference)

```yaml
features:
  winsorize_pct: 0.02
  cross_sectional_zscore: true
  residualize_vs: ["BTC", "ETH"]
  windows_15m:
    returns: [1, 4, 16, 48, 96, 288, 672]
    vol: [96, 288, 672]
    volume: [96, 288, 672]
  symbol_chunk_size: 20
  force_recompute_parts: false
  externals:
    enable: true
    add_interactions: false
```

## Merging externals into features – when

- Externals are aligned in Phase 4 and merged into the master panel during Phase 5 before residualization/z-scoring. No separate step needed beyond running `make externals` then `make full_features`.

## Single-file submission consolidation (updates)

- Include these utilities/modules when fusing into `submit_single.py` later:
  - `external_data/pipeline.py` (with dataset preference logic) and any externals you bundle.
  - `external_data/convert_onchain_json.py` (optional pre-processing tool; not needed at runtime if Parquet is included).
  - `tools/peek_parquet.py`, `tools/parquet_to_csv.py` (optional; not needed for judge runtime).
  - Updated `features/full_features.py` with part reuse, externals merge, BTC beta, and residualization.
- Keep externals as Parquet assets within a known folder (`external_data/external_datasets/`) and reference them relatively in the single file.

### Phase 9 – Ensembling (Modeling)

- Implemented
  - Per-timestamp percentile blending of model predictions with optional weights, outputting an ensemble score (`models/ensemble.py`).
  - Evaluation of daily weighted Spearman for each base model and the ensemble; results saved to `artifacts/phase9/ensemble_report.txt`.
  - OOF merge of XGB (`artifacts/phase7/oof_*.parquet`) and LGBM (`artifacts/models/lgbm_rank_oof.parquet`) predictions.
- Design alignment
  - Blending is done in rank space (percentiles per timestamp) and averaged, matching the Roadmap’s Phase 9 specification to preserve ordering and stabilize across models.
  - Optional weights configurable in `config/run.yaml` under `ensemble.weights` (default equal weights), consistent with roadmap guidance.
- Run
  - `make ensemble`
  - Outputs:
    - `artifacts/phase9/ensemble_oof.parquet` with `pred_ens`.
    - `artifacts/phase9/ensemble_report.txt` with individual and ensemble daily weighted Spearman means.
- Notes
  - Metrics alignment: `daily_weighted_spearman` now matches `utils.weighted_spearmanr` (descending ranks, weighted Pearson on ranks), averaged by calendar day.
  - Expects prior phases to have produced OOFs for XGB and LGBM.
  - Add or adjust weights in `config/run.yaml`:

```yaml
ensemble:
  weights:
    xgb: 0.5
    lgbm: 0.5
```

### Phase 11 – Inference & submission builder (NEW)

- Goal
  - Produce a Kaggle-ready submission CSV with two columns: `id`, `predict_return`.
  - `id = f"{datetime}_{symbol}"` using UTC timestamps consistent with competition data.
  - For any missing features at a target `id`, fill prediction with `0.0`.
- Implementation
  - Script: `inference/predict.py`.
  - Reads feature schema to load only required numeric columns; supports `artifacts/phase5/full_features.parquet` or `artifacts/phase5/full_parts/`.
  - Trains a final XGBoost model (rank-tail sample weights) on all available training rows (dropna across selected features + target).
  - Joins features to `submission_id.csv`-like file (`--submission-id`); predicts where possible; fills others with `0.0`.
- Usage
  - Default (uses tuned XGB params mirrored in script):
    ```bash
    make submit
    ```
  - Custom paths:
    ```bash
    .venv/bin/python -m inference.predict \
      --config config/run.yaml \
      --data artifacts/phase5 \
      --submission-id avenir-hku-web/sample_submission.csv \
      --out submission_team.csv
    ```
- Output
  - `submission_team.csv` at repo root, UTF-8, two columns exactly: `id`, `predict_return`.

### Phase 12 – Offline evaluation (OOF & in-sample)

- Goal
  - Compute the competition’s weighted Spearman globally (no per-day averaging), mirroring the sample OLS script.
  - Provide scores for OOF predictions (XGB/LGBM/ensemble) and for full in-sample training on the entire window.
- Implementation
  - Script: `reports/offline_eval.py`
  - Inputs:
    - OOF: `artifacts/phase7/oof_*.parquet` and `artifacts/models/lgbm_rank_oof.parquet`
    - In-sample: `artifacts/phase5/full_features.parquet` (or `full_parts/`)
  - Outputs (default `artifacts/phase10/offline_eval/`):
    - `summary.txt` with global weighted Spearman per model and ensemble
    - OOF prediction frames (parquet) and in-sample prediction frame for inspection
- Usage
  ```bash
  make offline_eval
  ```

### Tests

- Unit tests (unittest):
  - `tests/test_weighted_spearman.py` checks perfect/reversed/ties and a tiny grouped example.
- Run tests:
  ```bash
  make tests
  ```

## Advanced Feature Engineering (NEW)

### Research-Based Crypto Features

The pipeline now includes 55+ advanced features specifically designed for cryptocurrency return forecasting:

#### **Volume-Based Momentum**
- **On-Balance Volume (OBV)**: Cumulative volume weighted by return direction
- **Price-Volume Trend (PVT)**: More sensitive volume-price relationship indicator
- **Volume Acceleration**: Second derivative of volume (highly predictive for crypto)
- **Relative Volume**: Volume percentiles and ratios vs historical periods
- **Volume Rate of Change**: 6h, 24h, 72h volume momentum

#### **Advanced Momentum Indicators**
- **Commodity Channel Index (CCI)**: Excellent for crypto cycles (20/50/100 periods)
- **Price Acceleration & Jerk**: Higher-order derivatives capturing momentum regime changes
- **Momentum Quality**: Consistency scores and risk-adjusted momentum measures

#### **Crypto-Specific Features**
- **BTC/ETH Leadership**: Lead-lag relationships and cross-correlations at 15min, 1h, 3h lags
- **Volatility Momentum**: Rate of change in realized volatility + volatility-of-volatility
- **Liquidity Proxies**: Amihud illiquidity, high-low spreads, market impact measures

#### **Configuration**
```yaml
advanced_features:
  enable: true                    # Master toggle for all new features
  volume_momentum: true           # Volume-based indicators
  price_acceleration: true        # Higher-order price derivatives
  volatility_momentum: true       # Volatility regime features
  crypto_leadership: true         # BTC/ETH leadership indicators
  liquidity_features: true        # Market microstructure proxies
```

### Memory & Performance Optimizations (FIXED)

#### **Alphabetical Bias Fix**
- **Issue**: Symbols processed in arbitrary pandas order, causing prediction bias toward certain symbols
- **Fix**: All symbols now processed in consistent alphabetical order
- **Result**: Predictions now generated for ALL symbols, not just those late in alphabet

#### **Memory Explosion Prevention**
- **Individual part processing**: No more memory accumulation in batches
- **Smart external merging**: Only merge new columns to avoid duplication
- **Immediate cleanup**: Explicit `del` and `gc.collect()` after each chunk
- **Configurable limits**: `max_rows_per_chunk` parameter (default: 100K)

#### **NaN Handling (VERIFIED)**
- **Cross-sectional z-scoring**: When std=0, outputs 0.0 instead of NaN
- **Result**: No training data lost to NaN dropping
- **Logic**: Zero std means all values identical → neutral z-score = 0

### Cross-Sectional Feature Strategy (NEW)

Control whether to keep base features, cross-sectional features, or both:

```yaml
cross_sectional_strategy:
  mode: "both"  # Options: "cs_only", "base_only", "both"
```

- **"both"**: Keep base + CS versions (~200 features, best performance)
- **"cs_only"**: Only CS versions (~100 features, faster training, good performance)
- **"base_only"**: Only base features (~100 features, no cross-sectional normalization)

### Enhanced Feature Importance Analysis (NEW)

Phase 10 now generates comprehensive feature analysis:

#### **Generated Reports**
- `feature_importance_summary.txt`: Categorized importance analysis with recommendations
- `feature_analysis_xgb.csv` / `feature_analysis_lgbm.csv`: Detailed breakdowns
- `importances_top50_xgb.csv` / `importances_top50_lgbm.csv`: Top features by importance

#### **Feature Categories Analyzed**
- Volume features (OBV, PVT, acceleration, relative volume)
- Volatility features (realized vol, vol momentum, Parkinson)
- Momentum features (returns, acceleration, jerk, quality)
- Technical indicators (MACD, RSI, Stochastic, CCI)
- Cross-sectional features (*_cs versions)
- External features (Fear & Greed, VIX, funding, etc.)
- BTC/ETH leadership features
- Liquidity features (Amihud, spreads)
- Basic price features (OHLCV)

#### **Automated Recommendations**
- Suggests "cs_only" mode if cross-sectional features dominate
- Identifies low-importance external features for potential removal
- Flags high feature concentration for feature selection consideration

### End-to-end run (Phases 2–9)

- Setup
  - Python 3.10+ recommended. Create venv and install:
    - `make install`
  - Place raw kline parquet data under the path configured in `config/run.yaml` at `data.raw_path`.
  - Ensure external datasets are present under `external_data/external_datasets/` if `features.externals.enable` is true.
- Single command (all steps)
  - `make run_all`
- Custom run (selected steps)
  - `./.venv/bin/python scripts/run_all.py --config config/run.yaml --phase2 --externals --full_features --train_xgb --train_lgbm_rank --ensemble`
- Outputs
  - Phase 5 full features: `artifacts/phase5/full_features.parquet` (or `full_parts/` directory)
  - XGB OOF: `artifacts/phase7/oof_*.parquet`
  - LGBM OOF: `artifacts/models/lgbm_rank_oof.parquet`
  - Ensemble OOF + report: `artifacts/phase9/`
  - Phase 10 reports (daily metrics, regimes, long-short, **feature analysis**): `artifacts/reports/`
- Data required
  - 15m OHLCV(+amount) per-symbol parquet files at `data.raw_path` (one file per symbol, name `<SYMBOL>.parquet`).
  - External data parquet(s) already cached offline under `external_data/external_datasets/` (Fear & Greed, VIX, funding, etc.), or disable externals in config.
- Repro tips
  - Adjust date ranges and folds in `config/run.yaml`.
  - Set `LOG_LEVEL=INFO` for verbose logs.
  - Use `cross_sectional_strategy.mode: "cs_only"` for faster training with minimal performance loss.
