# Coursework Two — Systematic Equity Strategy
**Team RUSSEL | UCL IFT Big Data in Quantitative Finance**

---

## Strategy Overview

A **3-factor long-only systematic equity strategy** combining Value, Quality, and Momentum signals, backtested over **40 quarterly periods (Dec 2015 – Dec 2025)** across a mixed US and European large-cap universe of up to 597 companies.

The portfolio ranks all eligible stocks by a composite factor score, selects the top 20% (Q1, ~119 stocks), weights them equally, and rebalances every quarter. Transaction costs of 0.4% round-trip are applied at every rebalance.

**Final results:**

| Metric | Value |
|---|---|
| Backtest period | Dec 2015 – Dec 2025 (40 quarters) |
| Q1 annualised net return | 14.71% p.a. |
| Q1 Sharpe ratio | 0.897 |
| Q1-Q5 spread | +3.89% p.a. |
| IC hit rate | 60% (24 of 40 quarters) |
| ICIR | 0.200 |

---

## How the Backtest Was Built — Progressive Extension

The pipeline was built in stages, each extending the backtest window further back in time. This is why different steps reference different date ranges:

```
Step 01–08   Dec 2022 – Dec 2025   (12 quarters, initial build)
     ↓
Step 07      Dec 2021 – Dec 2025   (+4 quarters, adds 2022 bear market)
     ↓
Step 09      WRDS data pull        (2015–2024 fundamentals for US + Europe)
     ↓
Step 10      Dec 2015 – Dec 2025   (+24 quarters, full 10-year backtest)
     ↓
Step 11      Final charts          (from the complete 40-quarter dataset)
```

The primary results throughout the report come from **Step 10 onwards** — the full 40-quarter dataset.

---

## Pipeline Reference

Run all scripts from `team_russell/coursework_one/` using Poetry:

```bash
cd team_russell/coursework_one
poetry run python ../coursework_two/scripts/<script_name>.py
```

### Step 01 — `step01_portfolio_returns.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

The entry point of the CW2 pipeline. Reads composite factor scores from the
PostgreSQL database (`systematic_equity.factor_values`) built in Coursework One,
assigns each stock to one of 5 quintiles by composite score, then computes the
equal-weighted gross and net return for each quintile over each quarterly holding
period.

- **Input:** PostgreSQL `factor_values` table, market prices via yfinance
- **Output:** `results/stock_returns.csv`, `results/quintile_returns.csv`

---

### Step 02 — `step02_ic_analysis.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

Computes the Information Coefficient (IC) — the Spearman rank correlation between
composite factor scores and realised next-quarter returns — for each period.
Also produces factor decomposition charts showing how each sub-factor (Value,
Quality) contributes individually to IC.

- **Input:** `results/stock_returns.csv`
- **Output:** `results/ic_analysis.csv`, `results/charts/03_ic_per_period.png`

---

### Step 03 — `step03_long_short.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

Evaluates a dollar-neutral long-short strategy: long Q1, short Q5. Applies
additional stock borrow cost of 0.5% per quarter on the short leg. This is a
robustness test — the long-short underperforms in the 2023–2025 bull market
because Q5 (low-quality momentum stocks) rises faster than Q1.

- **Input:** `results/stock_returns.csv`
- **Output:** `results/long_short_returns.csv`

---

### Step 04 — `step04_add_momentum.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

Adds Momentum as the third factor signal (12-1 month price return) and recomputes
the composite score using the final 3-factor weights: **Value 40% + Quality 40% +
Momentum 20%**. Also tests the 4-factor model (with Low Volatility at 35/35/15/15)
and saves the comparison. Low Volatility was subsequently excluded because it
depressed IC in growth market regimes.

- **Input:** PostgreSQL `factor_values` table, yfinance price history
- **Output:** `results/stock_returns.csv` (updated), `results/charts/06_model_comparison.png`

---

### Step 05 — `step05_turnover.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

Calculates quarterly portfolio turnover (fraction of Q1 stocks that change at each
rebalance) and sector concentration active weights (Q1 vs equal-weighted universe).
High turnover in Dec 2022 → Mar 2023 reflects the bear-to-bull regime transition.

- **Input:** `results/stock_returns.csv`
- **Output:** `results/turnover.csv`, `results/sector_weights.csv`

---

### Step 06 — `step06_buffer_zone.py`
**Window: Dec 2022 – Dec 2025 (12 quarters)**

Implements a buffer zone rule to reduce unnecessary turnover: stocks must score in
the top 15% to enter Q1, but only exit if they fall below the top 25%. This
reduced average quarterly turnover from 29.7% to 21.5% while improving net return
by +0.14 pp and Sharpe by +0.022 — confirming the original turnover was churn,
not alpha.

- **Input:** `results/stock_returns.csv`
- **Output:** `results/buffer_comparison.csv`, `results/charts/05_buffer_zone.png`

---

### Step 07 — `step07_extend_2022.py`
**Window: Dec 2021 – Dec 2025 (16 quarters) — first extension**

Extends the backtest back to December 2021, adding the four quarters of the 2022
bear market (Fed rate hike cycle, S&P 500 −18.1%). Because the CW1 pipeline had
limited fundamental data for Dec 2021 (279 stocks vs 590+ in later periods),
the 2022 quarterly dates carry forward Dec 2021 fundamentals and recompute
price-based factors fresh at each rebalance.

- **Input:** PostgreSQL `factor_values`, yfinance prices
- **Output:** `results/stock_returns_extended.csv`

---

### Step 08 — `step08_benchmark.py`
**Window: Dec 2021 – Dec 2025 (16 quarters)**

Downloads S&P 500 (SPY), MSCI World (URTH), and MSCI ACWI benchmark ETF prices
and computes holding-period returns for each benchmark over the same quarterly
periods as the Q1 portfolio. Produces the benchmark comparison chart.

- **Input:** `results/stock_returns_extended.csv`, yfinance (SPY, URTH, ACWI)
- **Output:** `results/benchmark_comparison.csv`, `results/charts/04_benchmark_comparison.png`

---

### Step 09 — `step09_wrds_pull.py`
**Coverage: 2015–2024 fundamentals (US + European)**

Pulls 10 years of fundamental data from WRDS/Compustat:
- **US stocks:** `comp.funda` (North America) — standard columns (ceq, epspx, ni, etc.)
- **European stocks:** `comp.g_funda` (Global) — different column names (epsexcon,
  ninc, opprft, cshoi) and filter `datafmt = 'HIST_STD'`

European companies have no ticker in Compustat Global, so they are matched by
country code (GBR, FRA, DEU, ESP, ITA, CHE, CAN, NLD) and normalised company
name (~91% match rate). Fiscal-year prices for European stocks are fetched via
yfinance since `prcc_f` does not exist in `comp.g_funda`.

Requires WRDS credentials in `~/.pgpass`. **This step takes 10–15 minutes.**

- **Input:** WRDS PostgreSQL connection, yfinance
- **Output:** Updated `systematic_equity.factor_values` table (2015–2024 rows)

---

### Step 10 — `step10_extend_2015.py`
**Window: Dec 2015 – Dec 2025 (40 quarters) — full 10-year backtest**

The core extension step. Uses the WRDS fundamental data loaded in Step 09 to:
1. Score all December year-end dates from 2015 to 2020
2. Construct quarterly intermediate dates (Mar/Jun/Sep) by carrying forward
   December fundamentals and recomputing price-based factors fresh
3. Compute holding-period returns for all 24 new quarterly periods (2016 Q1 → 2021 Q4)
4. Combine with the existing 16 periods from Steps 07–08 to produce the full
   40-quarter dataset

- **Input:** PostgreSQL `factor_values`, yfinance price history (2014–2025)
- **Output:** `results/stock_returns_10year.csv` (17,531 rows × 40 periods)

---

### Step 12 — `step12_factor_attribution.py`
**Window: Dec 2022 – Sep 2025 (12 quarters)**

Factor attribution analysis: compares portfolios built on each individual factor
signal against the combined composite, answering "does combining factors add value
beyond any single factor alone?" Momentum score is derived from the composite
formula and winsorised at ±3σ to handle normalisation artefacts.

- **Input:** `results/stock_returns_10year.csv`
- **Output:** `results/factor_attribution.csv`, `results/charts/07_factor_attribution_nav.png`, `results/charts/08_factor_attribution_bar.png`

---

### Step 11 — `step11_final_charts.py`
**Window: Dec 2015 – Dec 2025 (40 quarters)**

Regenerates the two primary presentation charts directly from the saved
`stock_returns_10year.csv`. Run this after Step 10 to refresh charts without
re-running the full pipeline (which takes ~2 hours).

The key bug fixed here: NAV must be computed by averaging stock returns *per period*
first, then compounding across periods — not by compounding individual stock returns
directly (which overflows).

- **Input:** `results/stock_returns_10year.csv`
- **Output:** `results/charts/01_10year_nav.png`, `results/charts/02_q1_vs_q5.png`

---

## API & Dashboard

From `team_russell/coursework_one/`:

```bash
# FastAPI — REST endpoints backed by DuckDB (http://localhost:8000/docs)
poetry run uvicorn api.main:app --app-dir ../coursework_two --reload --port 8000

# Streamlit dashboard (http://localhost:8501)
poetry run streamlit run ../coursework_two/dashboard/app.py
```

### API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check |
| `GET /api/performance/summary` | Top-level KPIs (Q1 return, Sharpe, spread) |
| `GET /api/performance/quintiles` | All 5 quintiles — return, vol, Sharpe, hit rate |
| `GET /api/performance/annual` | Q1 vs Q5 by calendar year (2016–2025) |
| `GET /api/ic/summary` | Mean IC, ICIR, hit rate (40 periods) |
| `GET /api/ic/series` | IC per quarter with significance flag |
| `GET /api/dates` | All 40 rebalance dates (most recent first) |
| `GET /api/stocks?date=&quintile=` | Stocks with factor scores at a given date |

### Dashboard Pages

| Page | Content |
|---|---|
| 🏠 Overview | KPI cards + interactive 10-year NAV chart with regime shading |
| 📈 Performance | Quintile table + annual Q1-Q5 spread bar chart + Sharpe chart |
| 🔬 IC Analysis | IC per quarter (40 periods), coloured by positive/negative |
| 🔍 Stock Browser | Filter by rebalance date and quintile, view factor scores |

---

## Output Structure

```
results/
  stock_returns.csv           — Stock-level returns, Dec 2022–Dec 2025 (12 qtrs)
  stock_returns_extended.csv  — Extended to Dec 2021 (16 qtrs, includes 2022 bear)
  stock_returns_10year.csv    — Full 10-year dataset (40 qtrs, primary dataset)
  quintile_returns.csv        — Quintile-aggregated returns (12 qtrs)
  ic_analysis.csv             — IC per period (12 qtrs, from step02)
  benchmark_comparison.csv    — Q1 vs SPY/URTH/ACWI (16 qtrs)
  turnover.csv                — Quarterly turnover per rebalance date
  buffer_comparison.csv       — Buffer zone vs original results
  charts/
    01_10year_nav.png         — PRIMARY: 10-year quintile NAV + Q1-Q5 spread bar
    02_q1_vs_q5.png           — Q1 vs Q5 with all quintiles, 40 quarters
    03_ic_per_period.png      — IC per quarter (factor directional accuracy)
    04_benchmark_comparison.png — Q1 vs S&P 500 / MSCI World / MSCI ACWI
    05_buffer_zone.png        — Buffer zone turnover reduction robustness test
    06_model_comparison.png   — 3-Factor vs 4-Factor model quintile comparison

api/
  main.py     — FastAPI application (8 endpoints)
  queries.py  — DuckDB analytical queries over result CSVs

dashboard/
  app.py      — Streamlit 4-page interactive dashboard

docs/
  CW2_Report_Draft.md         — Full investment strategy report

static/
  factor_values.csv           — Factor values export (3-factor model)
```

---

## Prerequisites

- PostgreSQL with `systematic_equity.factor_values` table (from CW1 pipeline)
- WRDS account with credentials in `~/.pgpass` (Step 09 only)
- Python 3.11 via Poetry — see `../coursework_one/pyproject.toml`
- Required packages: `duckdb`, `fastapi`, `uvicorn`, `streamlit`, `plotly`, `yfinance`
