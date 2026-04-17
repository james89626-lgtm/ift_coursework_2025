"""Step 5 — Compute quarterly portfolio returns per quintile.

For each consecutive pair of rebalance dates:
  1. Load quintile assignments at the START date from factor_values.
  2. Download daily prices for all symbols covering start → end window.
  3. Compute raw holding-period return = (P_end - P_start) / P_start.
  4. Apply transaction cost: 0.2% one-way (0.4% round trip per rebalance).
  5. Compute equal-weighted quintile returns and universe benchmark return.
  6. Compute excess return = quintile return − benchmark return.

Outputs (saved to results/):
  stock_returns.csv     — one row per (symbol, period), with return, quintile, etc.
  quintile_returns.csv  — aggregated equal-weighted returns per quintile per period
  summary_stats.csv     — Q1-Q5 spread, hit rate, annualised metrics per quintile

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step5_portfolio_returns.py
"""

import math
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres",
          password="postgres", database="fift")

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Transaction cost: 0.2% one-way → 0.4% round trip
# Applied as: net_return = gross_return - TRANSACTION_COST_RT
TRANSACTION_COST_OW = 0.002   # one-way
TRANSACTION_COST_RT = 0.004   # round trip (buy + sell)

BATCH_SIZE = 50
BATCH_SLEEP = 2

# 12 complete quarterly holding periods
PERIODS = [
    ("2022-12-31", "2023-03-31"),
    ("2023-03-31", "2023-06-30"),
    ("2023-06-30", "2023-09-30"),
    ("2023-09-30", "2023-12-31"),
    ("2023-12-31", "2024-03-31"),
    ("2024-03-31", "2024-06-30"),
    ("2024-06-30", "2024-09-30"),
    ("2024-09-30", "2024-12-31"),
    ("2024-12-31", "2025-03-31"),
    ("2025-03-31", "2025-06-30"),
    ("2025-06-30", "2025-09-30"),
    ("2025-09-30", "2025-12-31"),
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def _engine():
    url = (f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
           f"@{PG['host']}:{PG['port']}/{PG['database']}")
    return create_engine(url)


def fetch_prices_batch(symbols: list, start: str, end: str) -> dict:
    """Returns {symbol: pd.Series of daily close prices}."""
    result = {}
    try:
        raw = yf.download(
            symbols, start=start, end=end,
            auto_adjust=True, progress=False, threads=True,
        )
        if raw.empty:
            return result
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        if not isinstance(raw.columns, pd.MultiIndex):
            close.columns = symbols
        for sym in symbols:
            s = close[sym.strip()].dropna() if sym.strip() in close.columns else pd.Series()
            if len(s) >= 2:
                result[sym.strip()] = s
    except Exception as e:
        print(f"    Warning: batch failed — {e}")
    return result


def price_on_or_before(series: pd.Series, target: str) -> float | None:
    target_dt = pd.Timestamp(target)
    before = series[series.index <= target_dt]
    return float(before.iloc[-1]) if not before.empty else None


def price_on_or_after(series: pd.Series, target: str) -> float | None:
    target_dt = pd.Timestamp(target)
    after = series[series.index >= target_dt]
    return float(after.iloc[0]) if not after.empty else None


# ── Main processing ───────────────────────────────────────────────────────────
def process_period(engine, start_date: str, end_date: str) -> pd.DataFrame:
    print(f"\n  {start_date} → {end_date}")

    # Load quintile assignments at start date
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol,
                   quintile,
                   composite_score,
                   value_score,
                   quality_score,
                   low_vol_score
            FROM systematic_equity.factor_values
            WHERE period_date = :d
              AND quintile IS NOT NULL
        """), conn, params={"d": start_date})

    if df.empty:
        print(f"    No data — skipping.")
        return pd.DataFrame()

    print(f"    {len(df)} stocks across 5 quintiles")

    # Download prices covering both start and end dates (with buffer)
    start_dt = date.fromisoformat(start_date)
    end_dt   = date.fromisoformat(end_date)
    fetch_start = (start_dt - timedelta(days=5)).isoformat()
    fetch_end   = (end_dt   + timedelta(days=5)).isoformat()

    symbols = df["symbol"].tolist()
    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i: i + BATCH_SIZE]
        bp = fetch_prices_batch(batch, fetch_start, fetch_end)
        all_prices.update(bp)
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    print(f"    Prices retrieved: {len(all_prices)}/{len(symbols)}")

    # Compute holding-period returns
    rows = []
    for _, row in df.iterrows():
        sym    = row["symbol"]
        series = all_prices.get(sym)
        if series is None:
            continue

        p_start = price_on_or_before(series, start_date)
        p_end   = price_on_or_after(series, end_date)

        if p_start is None or p_end is None or p_start <= 0:
            continue

        # GBX → GBP for London stocks (consistent with factor model)
        if sym.endswith(".L"):
            p_start /= 100.0
            p_end   /= 100.0

        gross_return = (p_end - p_start) / p_start
        net_return   = gross_return - TRANSACTION_COST_RT

        rows.append({
            "start_date":    start_date,
            "end_date":      end_date,
            "symbol":        sym,
            "quintile":      int(row["quintile"]),
            "composite_score": row["composite_score"],
            "value_score":   row["value_score"],
            "quality_score": row["quality_score"],
            "low_vol_score": row["low_vol_score"],
            "p_start":       p_start,
            "p_end":         p_end,
            "gross_return":  gross_return,
            "net_return":    net_return,
        })

    period_df = pd.DataFrame(rows)
    if period_df.empty:
        return period_df

    # Benchmark = equal-weighted universe return
    benchmark_gross = period_df["gross_return"].mean()
    benchmark_net   = period_df["net_return"].mean()
    period_df["excess_return_gross"] = period_df["gross_return"] - benchmark_gross
    period_df["excess_return_net"]   = period_df["net_return"]   - benchmark_net

    n_with_returns = len(period_df)
    n_missing = len(df) - n_with_returns
    if n_missing:
        print(f"    Missing returns: {n_missing} stocks (delisted/no data)")

    return period_df


def build_quintile_summary(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate equal-weighted returns per quintile per period."""
    rows = []
    for (start, end), grp in stock_df.groupby(["start_date", "end_date"]):
        benchmark_gross = grp["gross_return"].mean()
        benchmark_net   = grp["net_return"].mean()
        for q in range(1, 6):
            q_stocks = grp[grp["quintile"] == q]
            if q_stocks.empty:
                continue
            gross = q_stocks["gross_return"].mean()
            net   = q_stocks["net_return"].mean()
            rows.append({
                "start_date":        start,
                "end_date":          end,
                "quintile":          q,
                "n_stocks":          len(q_stocks),
                "gross_return":      gross,
                "net_return":        net,
                "benchmark_gross":   benchmark_gross,
                "benchmark_net":     benchmark_net,
                "excess_gross":      gross - benchmark_gross,
                "excess_net":        net   - benchmark_net,
            })
    return pd.DataFrame(rows)


def build_summary_stats(quintile_df: pd.DataFrame) -> pd.DataFrame:
    """Per-quintile summary across all periods."""
    rows = []
    periods_per_year = 4  # quarterly

    for q in range(1, 6):
        q_df = quintile_df[quintile_df["quintile"] == q].copy()
        if q_df.empty:
            continue

        n = len(q_df)
        avg_gross   = q_df["gross_return"].mean()
        avg_net     = q_df["net_return"].mean()
        avg_excess  = q_df["excess_net"].mean()
        std_net     = q_df["net_return"].std(ddof=1)
        hit_rate    = (q_df["excess_net"] > 0).mean()

        # Annualise: compound quarterly → annual
        ann_gross = (1 + avg_gross) ** periods_per_year - 1
        ann_net   = (1 + avg_net)   ** periods_per_year - 1
        ann_vol   = std_net * np.sqrt(periods_per_year)
        sharpe    = (ann_net / ann_vol) if ann_vol > 0 else np.nan

        rows.append({
            "quintile":           q,
            "n_periods":          n,
            "avg_quarterly_gross": round(avg_gross * 100, 3),
            "avg_quarterly_net":   round(avg_net   * 100, 3),
            "avg_excess_net_pct":  round(avg_excess * 100, 3),
            "ann_gross_pct":       round(ann_gross  * 100, 2),
            "ann_net_pct":         round(ann_net    * 100, 2),
            "ann_vol_pct":         round(ann_vol    * 100, 2),
            "sharpe_ratio":        round(sharpe, 3) if not math.isnan(sharpe) else None,
            "hit_rate_pct":        round(hit_rate   * 100, 1),
        })

    df = pd.DataFrame(rows)

    # Add Q1-Q5 spread row
    if len(df) >= 2:
        q1 = df[df["quintile"] == 1].iloc[0]
        q5 = df[df["quintile"] == 5].iloc[0]
        spread = {
            "quintile":           "Q1-Q5 spread",
            "n_periods":          q1["n_periods"],
            "avg_quarterly_gross": round(q1["avg_quarterly_gross"] - q5["avg_quarterly_gross"], 3),
            "avg_quarterly_net":   round(q1["avg_quarterly_net"]   - q5["avg_quarterly_net"],   3),
            "avg_excess_net_pct":  round(q1["avg_excess_net_pct"]  - q5["avg_excess_net_pct"],  3),
            "ann_gross_pct":       round(q1["ann_gross_pct"] - q5["ann_gross_pct"], 2),
            "ann_net_pct":         round(q1["ann_net_pct"]   - q5["ann_net_pct"],   2),
            "ann_vol_pct":         None,
            "sharpe_ratio":        None,
            "hit_rate_pct":        None,
        }
        df = pd.concat([df, pd.DataFrame([spread])], ignore_index=True)

    return df


def main():
    engine = _engine()

    all_stock_rows = []
    print("Computing portfolio returns for 12 quarterly periods...")

    for start_date, end_date in PERIODS:
        period_df = process_period(engine, start_date, end_date)
        if not period_df.empty:
            all_stock_rows.append(period_df)

    if not all_stock_rows:
        print("No data computed — exiting.")
        return

    # Combine all periods
    stock_df    = pd.concat(all_stock_rows, ignore_index=True)
    quintile_df = build_quintile_summary(stock_df)
    summary_df  = build_summary_stats(quintile_df)

    # Save outputs
    stock_path    = RESULTS_DIR / "stock_returns.csv"
    quintile_path = RESULTS_DIR / "quintile_returns.csv"
    summary_path  = RESULTS_DIR / "summary_stats.csv"

    stock_df.to_csv(stock_path, index=False)
    quintile_df.to_csv(quintile_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved:")
    print(f"  {stock_path}    ({len(stock_df)} rows)")
    print(f"  {quintile_path} ({len(quintile_df)} rows)")
    print(f"  {summary_path}  ({len(summary_df)} rows)")

    # Print quick summary
    print("\n" + "="*65)
    print("QUINTILE PERFORMANCE SUMMARY (net of 0.4% transaction cost)")
    print("="*65)
    print(summary_df.to_string(index=False))

    # Q1 vs Q5 spread per period
    print("\nQ1 vs Q5 quarterly net return per period:")
    print(f"{'Period':<25} {'Q1':>8} {'Q5':>8} {'Spread':>8} {'Q1 wins':>8}")
    print("-"*55)
    for (s, e), grp in quintile_df.groupby(["start_date", "end_date"]):
        q1r = grp.loc[grp["quintile"]==1, "net_return"].values
        q5r = grp.loc[grp["quintile"]==5, "net_return"].values
        if len(q1r) and len(q5r):
            q1v, q5v = q1r[0], q5r[0]
            print(f"  {s} → {e}   {q1v*100:>6.2f}%  {q5v*100:>6.2f}%  "
                  f"{(q1v-q5v)*100:>6.2f}%  {'✓' if q1v > q5v else '✗':>6}")


if __name__ == "__main__":
    main()
