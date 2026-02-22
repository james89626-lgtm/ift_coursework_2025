-- Team Russell: Additional tables for value + quality factor pipeline
-- Run against fift database after the lecturer's create_tables.sql

-- Daily price history and shares outstanding
CREATE TABLE IF NOT EXISTS systematic_equity.price_history (
    symbol          CHAR(12) NOT NULL REFERENCES systematic_equity.company_static(symbol),
    price_date      DATE NOT NULL,
    closing_price   NUMERIC(18,4),
    shares_outstanding BIGINT,
    PRIMARY KEY (symbol, price_date)
);

-- Annual financial statement data (raw inputs for factor computation)
CREATE TABLE IF NOT EXISTS systematic_equity.financials (
    symbol                  CHAR(12) NOT NULL REFERENCES systematic_equity.company_static(symbol),
    period_date             DATE NOT NULL,
    total_assets            NUMERIC(20,2),
    total_liabilities       NUMERIC(20,2),
    net_income_ttm          NUMERIC(20,2),
    ebitda_ttm              NUMERIC(20,2),
    total_debt              NUMERIC(20,2),
    cash_and_equivalents    NUMERIC(20,2),
    book_value              NUMERIC(20,2),
    revenue                 NUMERIC(20,2),
    PRIMARY KEY (symbol, period_date)
);

-- Composite value + quality factor scores (yearly rebalance)
CREATE TABLE IF NOT EXISTS systematic_equity.factor_values (
    symbol              CHAR(12) NOT NULL REFERENCES systematic_equity.company_static(symbol),
    period_date         DATE NOT NULL,
    run_id              TEXT,
    market_cap          NUMERIC(20,2),
    book_value          NUMERIC(20,2),
    enterprise_value    NUMERIC(20,2),
    pb                  NUMERIC(12,6),
    pe                  NUMERIC(12,6),
    ev_ebitda           NUMERIC(12,6),
    roe                 NUMERIC(12,6),
    percentile_pb       NUMERIC(6,4),
    percentile_pe       NUMERIC(6,4),
    percentile_ev_ebitda NUMERIC(6,4),
    percentile_roe      NUMERIC(6,4),
    value_score         NUMERIC(6,4),
    quality_score       NUMERIC(6,4),
    composite_score     NUMERIC(6,4),
    PRIMARY KEY (symbol, period_date)
);

-- Migration: add new columns if the tables already exist
ALTER TABLE systematic_equity.financials
    ADD COLUMN IF NOT EXISTS revenue NUMERIC(20,2);

ALTER TABLE systematic_equity.factor_values
    ADD COLUMN IF NOT EXISTS run_id TEXT,
    ADD COLUMN IF NOT EXISTS roe NUMERIC(12,6),
    ADD COLUMN IF NOT EXISTS percentile_roe NUMERIC(6,4),
    ADD COLUMN IF NOT EXISTS quality_score NUMERIC(6,4),
    ADD COLUMN IF NOT EXISTS composite_score NUMERIC(6,4);
