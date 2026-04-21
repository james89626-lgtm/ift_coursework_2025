"""Step 02 — Add Momentum as 3rd factor and recompute composite scores.

Momentum definition (standard academic 12-1 month):
  momentum = (P_{t-1m} / P_{t-12m}) - 1
  Skip the most recent month to avoid short-term reversal effect.
  e.g. for Dec 31, 2023 rebalance:
       numerator   = price at Nov 30, 2023
       denominator = price at Dec 31, 2022

  High momentum (stock went up over past year) → high score → desirable.

Final composite weights (3-factor model):
  40% Value + 40% Quality + 20% Momentum

Note: Low Volatility was tested as a 4th factor (35/35/15/15) but removed
after robustness testing showed it depressed IC in the 2023-2025 bull market.
The final model uses 3 factors only.

Process for each rebalance date:
  1. Download 14 months of daily prices (to cover 12m + 1m skip + buffer)
  2. Compute 12-1 month momentum for each symbol
  3. Apply sector-neutral 3-step z-scoring
  4. Recompute composite with 40/40/20 weights
  5. Update DB and save updated factor_values.csv

Outputs:
  static/factor_values_momentum.csv  — updated scores with momentum
  results/momentum_comparison.csv    — old model vs final model performance
  results/charts/12_final_cumulative.png
  results/charts/13_model_comparison.png

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step02_add_momentum.py
"""

import math
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import norm, spearmanr
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres",
          password="postgres", database="fift")

BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"
CHARTS  = BASE / "results" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
CSV_OUT = BASE / "static" / "factor_values_momentum.csv"

# All 13 rebalance dates
REBALANCE_DATES = [
    "2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30",
    "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30",
    "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30",
    "2025-12-31",
]

# Final 3-factor composite weights: Value + Quality + Momentum
# Low Volatility was tested but removed — it depressed IC in the 2023-2025 bull market.
W_VALUE    = 0.40
W_QUALITY  = 0.40
W_MOMENTUM = 0.20

BATCH_SIZE  = 50
BATCH_SLEEP = 2
MIN_DAYS    = 20
WINSOR_LO   = 0.05
WINSOR_HI   = 0.95
SMALL_SECTOR_MIN = 5

# ── DB helpers ────────────────────────────────────────────────────────────────
def _engine():
    url = (f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
           f"@{PG['host']}:{PG['port']}/{PG['database']}")
    return create_engine(url)

def _clean(val):
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val

# ── Scoring helpers ───────────────────────────────────────────────────────────
def _assign_groups(sectors):
    counts = sectors.value_counts()
    small  = counts[counts < SMALL_SECTOR_MIN].index
    groups = sectors.copy()
    groups[groups.isin(small)] = "__pooled__"
    return groups

def _winsorise(s):
    valid = s.dropna()
    if len(valid) < 2:
        return s
    lo, hi = valid.quantile([WINSOR_LO, WINSOR_HI])
    return s.clip(lower=lo, upper=hi)

def _to_zscore(s):
    valid_mask = s.notna()
    n = valid_mask.sum()
    if n < 2:
        return pd.Series(np.nan, index=s.index)
    result = pd.Series(np.nan, index=s.index, dtype=float)
    ranks  = s[valid_mask].rank(method="average")
    p = ranks / (n + 1)
    result[valid_mask] = p.apply(norm.ppf)
    return result

def sector_neutral_zscore(values, sectors):
    groups = _assign_groups(sectors)
    result = pd.Series(np.nan, index=values.index, dtype=float)
    for group, idx in groups.groupby(groups).groups.items():
        s = _winsorise(values.loc[idx].copy())
        result.loc[idx] = _to_zscore(s).values
    return result

# ── Price helpers ─────────────────────────────────────────────────────────────
def fetch_prices_batch(symbols, start, end):
    result = {}
    try:
        raw = yf.download(symbols, start=start, end=end,
                          auto_adjust=True, progress=False, threads=True)
        if raw.empty:
            return result
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        if not isinstance(raw.columns, pd.MultiIndex):
            close.columns = symbols
        for sym in symbols:
            sc = sym.strip()
            if sc in close.columns:
                s = close[sc].dropna()
                if len(s) >= MIN_DAYS:
                    result[sc] = s
    except Exception as e:
        print(f"    Warning: {e}")
    return result

def price_on_or_before(series, target):
    tgt = pd.Timestamp(target)
    before = series[series.index <= tgt]
    return float(before.iloc[-1]) if not before.empty else None

# ── Momentum computation ──────────────────────────────────────────────────────
def compute_momentum_for_date(engine, rebalance_date):
    """Fetch prices, compute 12-1 month momentum, update DB."""
    print(f"\n{'='*55}")
    print(f"  {rebalance_date}")
    print(f"{'='*55}")

    # Load symbols + sector for this date
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(fv.symbol) AS symbol, cs.gics_sector,
                   fv.value_score, fv.quality_score, fv.low_vol_score
            FROM systematic_equity.factor_values fv
            LEFT JOIN systematic_equity.company_static cs
                ON TRIM(fv.symbol) = TRIM(cs.symbol)
            WHERE fv.period_date = :d
              AND fv.composite_score IS NOT NULL
        """), conn, params={"d": rebalance_date})

    df["gics_sector"] = df["gics_sector"].fillna("Unknown")
    print(f"  {len(df)} companies loaded")

    # Date windows for 12-1 month momentum
    r_dt     = date.fromisoformat(rebalance_date)
    skip_dt  = r_dt - timedelta(days=30)    # skip 1 month (short-term reversal)
    start_dt = r_dt - timedelta(days=395)   # ~13 months back
    end_dt   = (r_dt + timedelta(days=5)).isoformat()

    symbols = df["symbol"].tolist()
    print(f"  Downloading prices {start_dt} → {skip_dt} ...")

    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i: i + BATCH_SIZE]
        bp    = fetch_prices_batch(batch, start_dt.isoformat(), end_dt)
        all_prices.update(bp)
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    print(f"  Prices retrieved: {len(all_prices)}/{len(symbols)}")

    # Compute momentum for each symbol
    mom_map = {}
    for sym in symbols:
        series = all_prices.get(sym)
        if series is None:
            mom_map[sym] = np.nan
            continue

        # GBX → GBP for London stocks
        px = series.copy()
        if sym.endswith(".L"):
            px = px / 100.0

        p_num = price_on_or_before(px, skip_dt.isoformat())   # ~1m ago
        p_den = price_on_or_before(px, start_dt.isoformat())  # ~12m ago

        if p_num is None or p_den is None or p_den <= 0:
            mom_map[sym] = np.nan
        else:
            mom_map[sym] = (p_num / p_den) - 1.0

    df["momentum"] = df["symbol"].map(mom_map)
    n_mom = df["momentum"].notna().sum()
    print(f"  Momentum computed: {n_mom}/{len(df)}")
    if n_mom > 0:
        print(f"  Momentum range: {df['momentum'].min():.2%} to {df['momentum'].max():.2%}, "
              f"mean: {df['momentum'].mean():.2%}")

    # Sector-neutral z-score for momentum
    df["z_momentum"]    = sector_neutral_zscore(df["momentum"], df["gics_sector"])
    df["momentum_score"] = _to_zscore(df["z_momentum"])

    # Recompute composite: 40% Value + 40% Quality + 20% Momentum (3-factor final model)
    mask_v = df["value_score"].notna()
    mask_q = df["quality_score"].notna()
    mask_m = df["momentum_score"].notna()

    v = df["value_score"].fillna(0.0)
    q = df["quality_score"].fillna(0.0)
    m = df["momentum_score"].fillna(0.0)

    num = (mask_v * W_VALUE * v + mask_q * W_QUALITY * q + mask_m * W_MOMENTUM * m)
    den = mask_v * W_VALUE + mask_q * W_QUALITY + mask_m * W_MOMENTUM

    composite_raw = pd.Series(
        np.where(den > 0, num / den, np.nan),
        index=df.index, dtype=float,
    )
    df["composite_score_3f"] = _to_zscore(composite_raw)

    # Percentile + quintile
    valid = df["composite_score_3f"].notna()
    n = valid.sum()
    pct = pd.Series(np.nan, index=df.index, dtype=float)
    if n > 0:
        ranks = df.loc[valid, "composite_score_3f"].rank(method="average")
        pct[valid] = ranks / n
    df["composite_percentile_3f"] = pct

    def _q(p):
        if pd.isna(p): return None
        if p >= 0.80: return 1
        if p >= 0.60: return 2
        if p >= 0.40: return 3
        if p >= 0.20: return 4
        return 5

    df["quintile_3f"] = df["composite_percentile_3f"].apply(_q)
    q_dist = df["quintile_3f"].value_counts().sort_index().to_dict()
    print(f"  3-factor quintiles: {q_dist}")

    # Update DB
    update_sql = text("""
        UPDATE systematic_equity.factor_values SET
            momentum             = :momentum,
            z_momentum           = :z_momentum,
            momentum_score       = :momentum_score,
            composite_score      = :composite_score,
            composite_percentile = :composite_percentile,
            quintile             = :quintile
        WHERE TRIM(symbol) = :symbol
          AND period_date  = :period_date
    """)

    records = [
        {
            "symbol":               row["symbol"],
            "period_date":          rebalance_date,
            "momentum":             _clean(row["momentum"]),
            "z_momentum":           _clean(row["z_momentum"]),
            "momentum_score":       _clean(row["momentum_score"]),
            "composite_score":      _clean(row["composite_score_3f"]),
            "composite_percentile": _clean(row["composite_percentile_3f"]),
            "quintile":             _clean(row["quintile_3f"]),
        }
        for row in df.to_dict("records")
    ]

    with engine.begin() as conn:
        conn.execute(update_sql, records)
    print(f"  DB updated: {len(records)} rows")

    return df


# ── Re-run backtest with final 3-factor quintiles ────────────────────────────
def compute_3factor_returns(engine):
    """Use existing stock_returns.csv but re-match to 3-factor quintiles."""
    stock_df = pd.read_csv(RESULTS / "stock_returns.csv")
    stock_df["start_date"] = pd.to_datetime(stock_df["start_date"])

    # Load updated quintiles from DB
    with engine.connect() as conn:
        q3_df = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol,
                   period_date,
                   quintile AS quintile_3f,
                   composite_score AS composite_3f
            FROM systematic_equity.factor_values
            WHERE period_date >= '2022-12-31'
              AND quintile IS NOT NULL
        """), conn)

    q3_df["period_date"] = pd.to_datetime(q3_df["period_date"])

    # Merge new quintiles into stock returns
    merged = stock_df.merge(
        q3_df,
        left_on=["start_date", "symbol"],
        right_on=["period_date", "symbol"],
        how="left"
    )

    # Build quintile returns per period
    rows = []
    for (s_date, e_date), grp in merged.groupby(["start_date", "end_date"]):
        bm_gross = grp["gross_return"].mean()
        bm_net   = grp["net_return"].mean()
        for q in range(1, 6):
            q_stocks = grp[grp["quintile_3f"] == q]
            if q_stocks.empty:
                continue
            gross = q_stocks["gross_return"].mean()
            net   = q_stocks["net_return"].mean()
            rows.append({
                "start_date":      s_date,
                "end_date":        e_date,
                "quintile":        q,
                "n_stocks":        len(q_stocks),
                "gross_return":    gross,
                "net_return":      net,
                "benchmark_gross": bm_gross,
                "benchmark_net":   bm_net,
                "excess_net":      net - bm_net,
            })

    return pd.DataFrame(rows)


# ── Charts ────────────────────────────────────────────────────────────────────
def chart_4factor_cumulative(q4_quintile_df):
    sns.set_theme(style="whitegrid", font_scale=1.05)
    COLORS = {1:"#2166ac", 2:"#74add1", 3:"#fee090", 4:"#f46d43", 5:"#d73027"}

    fig, ax = plt.subplots(figsize=(11, 5))
    for q in range(1, 6):
        qd = q4_quintile_df[q4_quintile_df["quintile"] == q].sort_values("start_date")
        nav = np.insert((1 + qd["net_return"]).cumprod().values, 0, 1.0)
        dates = [qd["start_date"].iloc[0]] + list(qd["end_date"])
        ax.plot(dates, nav * 100, label=f"Q{q}", color=COLORS[q], linewidth=2)

    bm = q4_quintile_df.groupby("start_date")["benchmark_net"].first().sort_index()
    bm_nav = np.insert((1 + bm).cumprod().values, 0, 1.0)
    bm_dates = [bm.index[0]] + list(q4_quintile_df.groupby("start_date")["end_date"].first().sort_index())
    ax.plot(bm_dates, bm_nav * 100, label="Benchmark", color="black",
            linewidth=1.5, linestyle="--")

    ax.set_title("3-Factor Model: Cumulative NAV by Quintile (base=100)\n"
                 "40% Value + 40% Quality + 20% Momentum",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "12_final_cumulative.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


def chart_3vs4_comparison(q3_df, q4_df):
    """Side-by-side Q1 and Q5 for 3-factor vs 4-factor."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, q, title in [(axes[0], 1, "Q1 (Best)"), (axes[1], 5, "Q5 (Worst)")]:
        q3 = q3_df[q3_df["quintile"] == q].sort_values("start_date")
        q4 = q4_df[q4_df["quintile"] == q].sort_values("start_date")

        nav3 = np.insert((1 + q3["net_return"]).cumprod().values, 0, 1.0)
        nav4 = np.insert((1 + q4["net_return"]).cumprod().values, 0, 1.0)

        dates3 = [q3["start_date"].iloc[0]] + list(q3["end_date"])
        dates4 = [q4["start_date"].iloc[0]] + list(q4["end_date"])

        ax.plot(dates3, nav3 * 100, label="Old model: V+Q+LowVol (40/40/20)",
                color="#d73027", linewidth=2, linestyle="--")
        ax.plot(dates4, nav4 * 100, label="Final model: V+Q+Momentum (40/40/20)",
                color="#2166ac", linewidth=2)
        ax.set_title(f"{title} Portfolio NAV", fontsize=11, fontweight="bold")
        ax.set_ylabel("NAV (base 100)")
        ax.legend(fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))

    fig.suptitle("Old Model (Value+Quality+LowVol) vs Final Model (Value+Quality+Momentum)\n"
                 "Q1 and Q5 Portfolio Performance Comparison",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = CHARTS / "13_3vs4_factor_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


def print_comparison(q3_df, q4_df):
    """Print 3-factor vs 4-factor summary side by side."""

    def summarise(df, label):
        rows = []
        for q in range(1, 6):
            qd = df[df["quintile"] == q]
            avg_net = qd["net_return"].mean()
            std_net = qd["net_return"].std(ddof=1)
            ann     = (1 + avg_net)**4 - 1
            ann_vol = std_net * np.sqrt(4)
            sharpe  = ann / ann_vol if ann_vol > 0 else np.nan
            rows.append({"quintile": q, "ann_net": ann*100,
                         "sharpe": sharpe, "label": label})
        return pd.DataFrame(rows)

    s3 = summarise(q3_df, "3-Factor")
    s4 = summarise(q4_df, "4-Factor")

    print("\n" + "="*70)
    print("OLD MODEL (V+Q+LowVol) vs FINAL MODEL (V+Q+Momentum) COMPARISON")
    print("="*70)
    print(f"\n{'Quintile':<10} {'3F Ann.Ret':>12} {'3F Sharpe':>10} {'4F Ann.Ret':>12} {'4F Sharpe':>10} {'Change':>8}")
    print("-"*65)
    for q in range(1, 6):
        r3 = s3[s3["quintile"]==q].iloc[0]
        r4 = s4[s4["quintile"]==q].iloc[0]
        change = r4["ann_net"] - r3["ann_net"]
        arrow  = "▲" if change > 0 else "▼"
        print(f"  Q{q}       {r3['ann_net']:>10.2f}%  {r3['sharpe']:>10.3f}  "
              f"{r4['ann_net']:>10.2f}%  {r4['sharpe']:>10.3f}  "
              f"{arrow}{abs(change):>5.2f}%")

    # Q1-Q5 spread
    q1_3 = s3[s3["quintile"]==1].iloc[0]["ann_net"]
    q5_3 = s3[s3["quintile"]==5].iloc[0]["ann_net"]
    q1_4 = s4[s4["quintile"]==1].iloc[0]["ann_net"]
    q5_4 = s4[s4["quintile"]==5].iloc[0]["ann_net"]
    print(f"\n  Q1-Q5 spread:")
    print(f"    3-Factor: {q1_3-q5_3:+.2f}%")
    print(f"    4-Factor: {q1_4-q5_4:+.2f}%")

    # IC comparison
    stock_df = pd.read_csv(RESULTS / "stock_returns.csv")
    stock_df["start_date"] = pd.to_datetime(stock_df["start_date"])

    with _engine().connect() as conn:
        q4_scores = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol, period_date,
                   composite_score AS composite_4f
            FROM systematic_equity.factor_values
            WHERE period_date >= '2022-12-31'
        """), conn)
    q4_scores["period_date"] = pd.to_datetime(q4_scores["period_date"])

    merged = stock_df.merge(q4_scores, left_on=["start_date","symbol"],
                            right_on=["period_date","symbol"], how="left")

    ic3_list, ic4_list = [], []
    for s_date, grp in merged.groupby("start_date"):
        g3 = grp.dropna(subset=["composite_score","net_return"])
        g4 = grp.dropna(subset=["composite_4f","net_return"])
        if len(g3) >= 10:
            ic3_list.append(spearmanr(g3["composite_score"], g3["net_return"])[0])
        if len(g4) >= 10:
            ic4_list.append(spearmanr(g4["composite_4f"], g4["net_return"])[0])

    mean3 = np.mean(ic3_list)
    mean4 = np.mean(ic4_list)
    icir3 = mean3 / np.std(ic3_list, ddof=1) if len(ic3_list) > 1 else np.nan
    icir4 = mean4 / np.std(ic4_list, ddof=1) if len(ic4_list) > 1 else np.nan

    print(f"\n  IC Analysis:")
    print(f"    3-Factor: Mean IC={mean3*100:.2f}%  ICIR={icir3:.3f}  "
          f"Hit Rate={(np.array(ic3_list)>0).mean()*100:.1f}%")
    print(f"    4-Factor: Mean IC={mean4*100:.2f}%  ICIR={icir4:.3f}  "
          f"Hit Rate={(np.array(ic4_list)>0).mean()*100:.1f}%")

    # Save comparison CSV
    comp = []
    for q in range(1, 6):
        r3 = s3[s3["quintile"]==q].iloc[0]
        r4 = s4[s4["quintile"]==q].iloc[0]
        comp.append({"quintile": q,
                     "ann_net_3factor": round(r3["ann_net"],2),
                     "sharpe_3factor":  round(r3["sharpe"],3),
                     "ann_net_final": round(r4["ann_net"],2),
                     "sharpe_final":  round(r4["sharpe"],3),
                     "improvement":     round(r4["ann_net"]-r3["ann_net"],2)})
    pd.DataFrame(comp).to_csv(RESULTS / "momentum_comparison.csv", index=False)
    print(f"\n  Saved momentum_comparison.csv")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    engine = _engine()

    print("Computing momentum for all rebalance dates...")
    for r_date in REBALANCE_DATES:
        compute_momentum_for_date(engine, r_date)

    # Export updated CSV
    print(f"\nExporting updated factor_values to {CSV_OUT} ...")
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT symbol, period_date, market_cap, book_value,
                   value_score, run_id, quality_score, low_vol_score,
                   momentum_score, composite_score,
                   bp, ey, cfy, dy, gpa, wca, ltde, roa,
                   z_bp, z_ey, z_cfy, z_dy, z_gpa, z_wca, z_ltde, z_roa,
                   low_vol, z_low_vol, momentum, z_momentum,
                   composite_percentile, quintile
            FROM systematic_equity.factor_values
            ORDER BY period_date, symbol
        """), conn)
    df["symbol"] = df["symbol"].str.strip()
    df.to_csv(CSV_OUT, index=False)
    print(f"  Saved {len(df)} rows")

    # Load original 3-factor quintile returns for comparison
    q3_df = pd.read_csv(RESULTS / "quintile_returns.csv")
    q3_df["start_date"] = pd.to_datetime(q3_df["start_date"])
    q3_df["end_date"]   = pd.to_datetime(q3_df["end_date"])

    # Compute final 3-factor quintile returns
    print("\nComputing final 3-factor portfolio returns...")
    q4_df = compute_3factor_returns(engine)
    q4_df["start_date"] = pd.to_datetime(q4_df["start_date"])
    q4_df["end_date"]   = pd.to_datetime(q4_df["end_date"])
    q4_df.to_csv(RESULTS / "quintile_returns_3factor.csv", index=False)

    # Charts + comparison
    print("\nGenerating charts...")
    chart_4factor_cumulative(q4_df)
    chart_3vs4_comparison(q3_df, q4_df)
    print_comparison(q3_df, q4_df)

    print("\nAll done. Final 3-factor model complete.")


if __name__ == "__main__":
    main()
