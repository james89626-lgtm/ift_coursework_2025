# Coursework Two — Systematic Equity Strategy
**Team RUSSEL | UCL IFT Big Data in Quantitative Finance**

---

## Strategy Overview

A **3-factor long-only systematic equity strategy** combining Value, Quality, and Momentum signals, backtested over **40 quarterly periods (Dec 2015 – Dec 2025)** across a mixed US and European large-cap universe of up to 597 companies.

The portfolio ranks all eligible stocks by a composite factor score, selects the top 20% (Q1, ~119 stocks), weights them equally, and rebalances every quarter. Transaction costs of 0.4% round-trip are applied at every rebalance.

**Factor weights:** Value 40% + Quality 40% + Momentum 20%

**Final results:**

| Metric | Value |
|---|---|
| Backtest period | Dec 2015 – Dec 2025 (40 quarters) |
| Q1 annualised net return | 12.97% p.a. |
| Q1 annualised volatility | 16.27% |
| Q1 Sharpe ratio | 0.797 |
| Q1-Q5 spread | +3.26% p.a. |
| IC hit rate | 57.5% (23 of 40 quarters) |
| ICIR | 0.161 |
| Buffer-zone Sharpe (robustness) | 0.911 |
| Alpha vs EW universe | +1.87% p.a. |

---

## How to Run

All commands run from `team_russell/coursework_one/`:

```bash
cd team_russell/coursework_one

# Run full pipeline
poetry run python ../coursework_two/main.py

# Run a single step
poetry run python ../coursework_two/scripts/step06_ic_analysis.py
```

---

## Pipeline

### Phase 1 — Data Build

| Step | Script | What it does | Output |
|---|---|---|---|
| 01 | `step01_portfolio_returns.py` | Initial 12-quarter returns from PostgreSQL + yfinance | `stock_returns.csv` |
| 02 | `step02_add_momentum.py` | Add Momentum as 3rd factor; save model comparison chart | `stock_returns.csv` (updated), `06_model_comparison.png` |
| 03 | `step03_extend_2022.py` | Extend to Dec 2021, adds 2022 bear market (16 quarters) | `stock_returns_extended.csv` |
| 04 | `step04_wrds_pull.py` _(skip — needs WRDS credentials)_ | Pull annual fundamentals from WRDS/Compustat (`comp.funda`). Writes to Dec 31 dates only — scores carry forward to Q1/Q2/Q3 in step05. | PostgreSQL `factor_values` (Dec 31 dates) |
| 05 | `step05_extend_2015.py` | Extend to Dec 2015 — full 40-quarter dataset | `stock_returns_10year.csv` |

### Phase 2 — Analysis _(all read from `stock_returns_10year.csv`)_

| Step | Script | What it does | Output |
|---|---|---|---|
| 06 | `step06_ic_analysis.py` | Spearman IC per quarter + performance summary table | `ic_analysis.csv`, `03_ic_per_period.png` |
| 07 | `step07_turnover.py` | Q1 turnover and sector active weights | `turnover.csv`, `sector_weights.csv` |
| 08 | `step08_buffer_zone.py` | Buffer zone robustness test (15% entry / 25% exit) | `buffer_comparison.csv`, `05_buffer_zone.png` |
| 09 | `step09_benchmark.py` | Compare Q1 vs SPY / MSCI World / MSCI ACWI | `benchmark_comparison.csv`, `04_benchmark_comparison.png` |
| 10 | `step10_final_charts.py` | Regenerate primary NAV charts | `01_10year_nav.png`, `02_q1_vs_q5.png` |
| 11 | `step11_factor_attribution.py` | Value vs Quality vs Momentum vs Composite | `factor_attribution.csv`, `07/08_factor_attribution*.png` |
| 12 | `step12_long_short.py` _(optional)_ | Long Q1 / Short Q5 robustness test | `long_short_returns.csv` |

---

## API & Dashboard

From `team_russell/coursework_one/`:

```bash
# FastAPI — http://localhost:8000/docs
poetry run uvicorn api.main:app --app-dir ../coursework_two --reload --port 8000

# Streamlit dashboard — http://localhost:8501
poetry run streamlit run ../coursework_two/dashboard/app.py
```

### API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check |
| `GET /api/performance/summary` | Top-level KPIs (Q1 return, Sharpe, spread) |
| `GET /api/performance/quintiles` | All 5 quintiles — return, vol, Sharpe, hit rate |
| `GET /api/performance/annual` | Q1 vs Q5 by calendar year (2016–2025) |
| `GET /api/ic/summary` | Mean IC, ICIR, hit rate |
| `GET /api/ic/series` | IC per quarter with significance flag |
| `GET /api/dates` | All 40 rebalance dates (most recent first) |
| `GET /api/stocks?date=&quintile=` | Stocks with factor scores at a given date |

### Dashboard Pages

| Page | Content |
|---|---|
| Overview | KPI cards + interactive 10-year NAV chart |
| Performance | Quintile table + annual Q1-Q5 spread + Sharpe chart |
| IC Analysis | IC per quarter (40 periods), coloured by positive/negative |
| Stock Browser | Filter by rebalance date and quintile, view factor scores |

---

## Output Structure

```
results/
  stock_returns_10year.csv      — PRIMARY: full 40-quarter dataset (step05)
  ic_analysis.csv               — IC per period (step06)
  turnover.csv                  — Q1 turnover per quarter (step07)
  sector_weights.csv            — Sector active weights (step07)
  buffer_comparison.csv         — Buffer zone vs original (step08)
  benchmark_comparison.csv      — Q1 vs SPY/URTH/ACWI (step09)
  factor_attribution.csv        — Single-factor vs composite (step11)
  charts/
    01_10year_nav.png           — PRIMARY: 10-year quintile NAV
    02_q1_vs_q5.png             — Q1 vs Q5 comparison, 40 quarters
    03_ic_per_period.png        — IC per quarter, 40 periods
    04_benchmark_comparison.png — Q1 vs S&P 500 / MSCI World / MSCI ACWI
    05_buffer_zone.png          — Buffer zone robustness test
    06_model_comparison.png     — 3-Factor vs 4-Factor model
    07_factor_attribution_nav.png — Single-factor vs composite NAV
    08_factor_attribution_bar.png — Per-quarter factor attribution

api/
  main.py     — FastAPI application (8 endpoints)
  queries.py  — DuckDB queries over result CSVs

dashboard/
  app.py      — Streamlit 4-page interactive dashboard

docs/
  CW2_Report_Draft.md         — Full investment strategy report
```

---

## Prerequisites

- PostgreSQL with `systematic_equity.factor_values` table (from CW1 pipeline)
- WRDS account with credentials in `~/.pgpass` (Step 04 only)
- Python 3.11 via Poetry — see `../coursework_one/pyproject.toml`
- Required packages: `duckdb`, `fastapi`, `uvicorn`, `streamlit`, `plotly`, `yfinance`
