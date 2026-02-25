# Team Russell - Coursework One

## Overview

This project implements a **Value + Quality composite factor data pipeline** for the UCL IFT Big Data in Quantitative Finance coursework.

The pipeline ingests market and financial data for the 678-company investable universe, computes composite factor scores combining a **Value signal** (P/B, P/E, EV/EBITDA) and a **Quality signal** (ROE), and stores them for use in Coursework Two portfolio construction.

**Composite Score = 0.75 × Value Score + 0.25 × Quality Score**

## Architecture

```
PostgreSQL (systematic_equity.company_static — 678-company investable universe)
        │
        ▼
[Pipeline A] ◄── Yahoo Finance  (daily prices, 5 years)
             ◄── Yahoo Finance  (annual financials: BS + IS, up to 4 years)
             ◄── Alpha Vantage  (alternative financial source, optional)
        │
        ├──────────────────────────────► MinIO (csreport bucket)
        │                                russell/prices/
        │                                russell/balance_sheet/
        │                                russell/income_statement/
        │                                (raw JSON audit trail)
        ▼
   Kafka Topics
   russell.raw_prices
   russell.raw_financials
        │
        ▼
[Pipeline B] ──► MongoDB        (raw_prices, raw_balance_sheet,
        │                        raw_income_statement collections)
        │
        └──────► PostgreSQL     (systematic_equity.price_history)
                                (systematic_equity.financials)
                                        │
                                        ▼
                               [Pipeline C]
                                        │
                                        └──► PostgreSQL
                                             systematic_equity.factor_values
                                             (P/B, P/E, EV/EBITDA, ROE,
                                              value_score, quality_score,
                                              composite_score, run_id)
                                             per company per year
```

## Factor Methodology

### Investment Universe
- 678 companies from the coursework dataset
- Static universe — no dynamic re-selection
- Eligibility filter: companies with at least 4 years of annual financial data

### Data Inputs

| Data | Source | Frequency |
|---|---|---|
| Closing price, shares outstanding | Yahoo Finance | Daily |
| Total assets, total liabilities | Yahoo Finance | Annual |
| Net income, EBITDA, revenue | Yahoo Finance | Annual |
| Total debt, cash & equivalents | Yahoo Finance | Annual |

### Derived Variables

| Variable | Formula |
|---|---|
| Market Cap | Price × Shares Outstanding |
| Book Value | Total Assets − Total Liabilities |
| Enterprise Value | Market Cap + Total Debt − Cash |
| ROE | Net Income / Book Value |

### Value Component (weight: 75%)

| Ratio | Formula | Eligibility |
|---|---|---|
| P/B | Market Cap / Book Value | Book Value > 0 |
| P/E | Market Cap / Net Income | Net Income > 0 |
| EV/EBITDA | EV / EBITDA | EBITDA > 0 |

Lower ratios → higher percentile scores.
**Value Score** = mean of available value percentile scores.

### Quality Component (weight: 25%)

| Metric | Formula | Eligibility |
|---|---|---|
| ROE | Net Income / Book Value | Book Value > 0 |

Higher ROE → higher percentile score.
**Quality Score** = Percentile_ROE.

### Percentile Transformation

```
Percentile = 1 − (Rank − 1) / (N − 1)
```

Where N = number of eligible firms for that metric at each rebalance date.

### Rebalancing

- Frequency: **yearly**
- Rebalance date: **last trading day of each calendar year**
- Financial data lagged 3 months to prevent look-ahead bias (US SEC allows up to 90 days for 10-K filing)

## Prerequisites

- Docker + Docker Compose
- Python 3.10+
- Alpha Vantage API key (free tier — optional, Yahoo Finance used by default)

## Setup

### 1. Start infrastructure

```bash
# From repo root — starts PostgreSQL, MongoDB, MinIO
docker compose up --build postgres_db postgres_seed mongo_db miniocw minio_client_cw pgadmin

# Start Kafka (Team Russell overlay)
docker compose -f docker-compose.yml -f team_russell/coursework_one/docker-compose.kafka.yml up --build zookeeper_russell kafka_russell
```

### 2. Create Russell tables in PostgreSQL

```bash
psql -h localhost -p 5439 -U postgres -d fift -f team_russell/coursework_one/static/create_russell_tables.sql
```

Or via PgAdmin at http://localhost:5051 (admin@admin.com / root).

### 3. Install Python dependencies

```bash
pip install psycopg2-binary sqlalchemy "pymongo>=4.6" yfinance requests "confluent-kafka>=2.4" minio pyyaml "pydantic>=2.0" "pandas>=2.2" "numpy>=2.0" click
pip install pytest pytest-cov flake8 black isort bandit
```

> Dependencies are also declared in `pyproject.toml`. If using Poetry: `cd team_russell/coursework_one && poetry install`

### 4. Configure API keys

Copy `a_pipeline/config/conf.example.yaml` to `a_pipeline/config/conf.yaml` and fill in your Alpha Vantage key (only needed if using `--financial-source alphavantage`).

## Running the Pipelines

All commands are run from `team_russell/coursework_one/`.

### Pipeline A — Ingest data

```bash
# Fetch everything (prices + financials) for all 678 companies
python a_pipeline/main.py --mode all --lookback-years 5

# Prices only
python a_pipeline/main.py --mode prices

# Financials only (Yahoo Finance, default)
python a_pipeline/main.py --mode financials

# Financials only (Alpha Vantage — 25 req/day limit, takes weeks for full universe)
python a_pipeline/main.py --mode financials --financial-source alphavantage
```

### Pipeline B — Process and store (run alongside Pipeline A)

```bash
python b_pipeline/main.py
```

### Pipeline C — Compute composite factor (run yearly)

```bash
# Compute for a specific year-end date
python c_pipeline/main.py --run-date 2024-12-31

# Compute all four historical years
python c_pipeline/main.py --run-date 2021-12-31
python c_pipeline/main.py --run-date 2022-12-31
python c_pipeline/main.py --run-date 2023-12-31
python c_pipeline/main.py --run-date 2024-12-31
```

## Testing

Run tests per pipeline (each pipeline has its own module namespace):

```bash
cd a_pipeline && python -m pytest test/ -v   # 6 tests
cd b_pipeline && python -m pytest test/ -v   # 11 tests
cd c_pipeline && python -m pytest test/ -v   # 18 tests
```

Total: **35 tests, 0 failures**.

## Output Schema

`systematic_equity.factor_values`:

| Column | Description |
|---|---|
| symbol | Company ticker |
| period_date | Year-end rebalance date |
| run_id | Pipeline run identifier (timestamp) |
| market_cap | Price × Shares Outstanding |
| book_value | Total Assets − Total Liabilities |
| enterprise_value | Market Cap + Total Debt − Cash |
| pb | Price-to-Book ratio |
| pe | Price-to-Earnings ratio |
| ev_ebitda | EV/EBITDA ratio |
| roe | Return on Equity |
| percentile_pb | Cross-sectional percentile of P/B |
| percentile_pe | Cross-sectional percentile of P/E |
| percentile_ev_ebitda | Cross-sectional percentile of EV/EBITDA |
| percentile_roe | Cross-sectional percentile of ROE |
| value_score | Mean of value percentiles (0–1) |
| quality_score | Percentile of ROE (0–1) |
| composite_score | 0.75 × value_score + 0.25 × quality_score |

## Results

| Year | Companies | Composite Scores |
|---|---|---|
| 2021 | 101 | 0 |
| 2022 | 583 | 423 |
| 2023 | 596 | 594 |
| 2024 | 596 | 596 |
| 2025 | 596 | 593 |

## Infrastructure Ports

| Service     | External Port | Credentials                  |
|-------------|---------------|------------------------------|
| PostgreSQL  | 5439          | postgres / postgres          |
| MongoDB     | 27019         | none                         |
| MinIO API   | 9000          | ift_bigdata / minio_password |
| MinIO UI    | 9001          | ift_bigdata / minio_password |
| PgAdmin     | 5051          | admin@admin.com / root       |
| Kafka       | 9092          | none                         |
| Kafka UI    | 8080          | none                         |
