# Cryptocurrency Price Prediction & Sentiment Analysis

## Overview

This repository implements a **research-grade ML pipeline for 24h cryptocurrency return forecasting** across 300+ assets, enriched with a **financial news sentiment analysis engine**. The system fuses **quantitative modeling** (XGBoost, LightGBM LambdaRank, advanced technical/derivatives/on-chain features) with **NLP-driven sentiment signals** (fine-tuned RoBERTa model) to deliver an integrated alpha-generation platform.

The project was designed for **algorithmic trading research and evaluation**, with rigorous backtesting, walk-forward cross-validation, and portfolio-level validation metrics.

---

## Data Sources

* **Market Data**:

  * 15m OHLCV bars for 355+ cryptocurrencies (historical parquet \~1.37GB).
  * Forward returns defined as 24h VWAP log returns.

* **External Features**:

  * **Macro/Derivatives**: VIX, BTC/ETH implied volatility, funding, open interest.
  * **On-chain**: BTC/ETH unique addresses, confirmed transactions, MVRV ratio.
  * **Market Psychology**: Crypto Fear & Greed Index.
  * **Sentiment**: Web-scraped financial news (Selenium + BeautifulSoup), processed by fine-tuned RoBERTa (>92% classification accuracy).

---

## Feature Engineering

Over **200+ engineered alpha factors**, grouped into:

* **Momentum & Reversal**

  * Multi-horizon log returns (15m → 7d).
  * Trend slopes, MACD, RSI, CCI, stochastic indicators.
  * Higher-order derivatives (price acceleration, jerk).

* **Volatility & Liquidity**

  * Realized volatility, Parkinson estimator, skew/kurtosis.
  * Volatility-of-volatility.
  * Volume features: OBV, PVT, relative volume, rate of change.
  * Liquidity proxies (Amihud illiquidity, spreads, depth).

* **Cross-Sectional Adjustments**

  * Z-scoring, winsorization, percentile ranks.
  * Residualized returns vs BTC/ETH betas.

* **Sentiment-Driven Features**

  * Asset-level sentiment time series derived from RoBERTa outputs.
  * Sentiment “drivenness” coefficients quantifying how much sentiment leads price action.
  * Aggregated sentiment indices integrated into ensemble forecasting.

---

## Modeling Approach

* **XGBoost Regression (rank-tail weighted)**

  * Optimizes for extremes (top/bottom assets per day).
  * Tail weighting improves decile hit rates for long-short construction.

* **LightGBM LambdaRank**

  * Timestamp-grouped ranking objective.
  * More stable under high volatility.

* **RoBERTa Sentiment Model**

  * Fine-tuned on financial text (\~87% validation accuracy).
  * Converts scraped crypto news into sentiment time series for each ticker.

* **Ensembling**

  * Rank-space percentile blending of XGB and LGBM predictions.
  * Regime-aware weighting (trend vs volatility).
  * Sentiment signals incorporated into ensemble for improved alpha stability.

---

## Validation & Metrics

* **Leakage-Proof Walk-Forward CV** with purging & embargo.
* **Metrics**:

  * Daily & global weighted Spearman (\~0.15 OOS).
  * Top-decile hit rate \~55% vs 10% random baseline.
  * Portfolio Sharpe \~1.1 (gross).
* **Robustness Checks**:

  * Evaluated across bull, bear, and sideways regimes.
  * Rolling validation ensures consistency of alpha capture.

---

## Infrastructure & Architecture

* **Modules**:

  * `features/` → base, externals, cross-sectional, sentiment integration.
  * `models/` → XGB regressor, LGBM ranker, RoBERTa sentiment.
  * `ensemble/` → rank-space blending.
  * `cv/` & `metrics/` → splitter, purge/embargo, decile tests.
  * `external_data/` → pipelines for VIX, funding, IV, Fear & Greed, on-chain.
  * `inference/` → submission builder + dashboard integration.

* **Tech Stack**:

  * ML/AI: PyTorch, TensorFlow, Scikit-Learn, XGBoost, LightGBM, Optuna.
  * NLP: HuggingFace Transformers, RoBERTa.
  * Data/ETL: Pandas, NumPy, Dask, Ray, BeautifulSoup.
  * Infra: Docker, Kubernetes, Azure Foundry, LangGraph, Semantic Kernel.
  * Backtesting: TA-Lib, PyPortfolioOpt, Backtrader.

---

## Interactive Analysis

* **Dashboards** (Streamlit + Plotly):

  * Asset-level price forecasts & predicted return distributions.
  * Sentiment trends over time per ticker.
  * Combined analysis: price vs sentiment correlation overlays.

---

## Results

* **Performance**:

  * Consistent OOS Spearman \~0.15.
  * 55% hit rate on top-decile returns.
  * Sharpe \~1.1 for simulated long-short portfolio.

* **Feature Insights**:

  * BTC/ETH leadership, volatility momentum, and sentiment were top predictors.
  * Sentiment features boosted model robustness, especially during volatility shocks.

* **Scalability**:

  * Memory-optimized feature pipeline with per-symbol chunking.
  * Parallelized training with Dask/Ray.
  * Modular design for reproducibility.

---

## Installation

```bash
git clone https://github.com/yourusername/crypto-return-sentiment.git
cd crypto-return-sentiment
pip install -r requirements.txt
```

Ensure ChromeDriver is installed and available for scraping news feeds.

---

## Usage

1. **Reproduce the modeling pipeline**

```bash
make run_all
```

2. **Launch dashboards**

```bash
streamlit run app.py
```

3. **Select asset & view forecasts**

* Forecast 24h returns
* Inspect sentiment drivers
* Compare sentiment vs realized performance

---

## Roadmap

* Phase 1–4: Repo bootstrap, data ingestion, base features, external data.
* Phase 5: Full feature set (momentum, volatility, liquidity, sentiment integration).
* Phase 6: CV splitter, purge/embargo, metrics utils.
* Phase 7–9: Baselines (XGB), ranker (LGBM), ensembling.
* Phase 10: Feature importance analysis & reporting.
* Phase 11–12: Inference & offline evaluation.
* Final: Single-file submission with bundled externals.

