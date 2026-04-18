"""Step 11 — Extend backtest history to include 2022 (bear market).

Why this matters:
  The original 3-year backtest (2023–2025) covered an AI bull market where
  Value+Quality factors were structurally penalised. Adding 2022 (a bear market
  where the S&P fell ~18%) provides a regime where defensive factors historically
  outperform — giving a more complete and balanced evaluation.

What this script does:
  1. Complete Dec 2021 scoring — already in DB with partial scores but missing
     low_vol, momentum, quintile. Download price data and fill in.

  2. Add Mar 2022, Jun 2022, Sep 2022 quarterly rebalance dates — using
     Dec 2021 fundamental scores as base (value_score, quality_score carry over)
     with fresh low_vol and momentum computed per date.

  3. Re-run portfolio returns for the 4 new holding periods:
       Dec 2021 → Mar 2022
       Mar 2022 → Jun 2022
       Jun 2022 → Sep 2022
       Sep 2022 → Dec 2022

  4. Append to existing results and regenerate comparison charts.

New composite weights (3-factor model):
  40% Value + 40% Quality + 20% Momentum

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step11_extend_history.py
"""

import math
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from scipy.stats import norm, spearmanr
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres",
          password="postgres", database="fift")

BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"
CHARTS  = RESULTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

W_VALUE    = 0.40
W_QUALITY  = 0.40
W_MOMENTUM = 0.20

BATCH_SIZE  = 50
BATCH_SLEEP = 2
TC_RT       = 0.004

# Rebalance dates we need to complete/add
NEW_DATES = ["2021-12-31", "2022-03-31", "2022-06-30", "2022-09-30"]

# New holding periods this script enables
NEW_PERIODS = [
    ("2021-12-31", "2022-03-31"),
    ("2022-03-31", "2022-06-30"),
    ("2022-06-30", "2022-09-30"),
    ("2022-09-30", "2022-12-31"),
]

WINSOR_LO = 0.05
WINSOR_HI = 0.95
SMALL_SECTOR_MIN = 5

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


# ── DB helpers ────────────────────────────────────────────────────────────────
def engine():
    url = (f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
           f"@{PG['host']}:{PG['port']}/{PG['database']}")
    return create_engine(url)


# ── Price helpers ─────────────────────────────────────────────────────────────
def fetch_prices(symbols, start, end):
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
            s = close[sym.strip()].dropna() if sym.strip() in close.columns else pd.Series()
            if len(s) >= 2:
                result[sym.strip()] = s
    except Exception:
        pass
    return result


def price_on_or_before(series, target):
    t = pd.Timestamp(target)
    before = series[series.index <= t]
    return float(before.iloc[-1]) if not before.empty else None


def price_on_or_after(series, target):
    t = pd.Timestamp(target)
    after = series[series.index >= t]
    return float(after.iloc[0]) if not after.empty else None


# ── Z-scoring (sector-neutral, same as existing pipeline) ─────────────────────
def zscore_factor(series: pd.Series, sectors: pd.Series) -> pd.Series:
    """Winsorise → percentile rank within sector → inverse-normal z-score."""
    out = pd.Series(np.nan, index=series.index)
    lo = series.quantile(WINSOR_LO)
    hi = series.quantile(WINSOR_HI)
    winsorised = series.clip(lo, hi)

    for sector in sectors.unique():
        mask = sectors == sector
        vals = winsorised[mask].dropna()
        if len(vals) < SMALL_SECTOR_MIN:
            # Fall back to cross-sectional rank
            all_vals = winsorised.dropna()
            ranked = all_vals.rank(pct=True).clip(0.001, 0.999)
            out[all_vals.index] = norm.ppf(ranked)
        else:
            ranked = vals.rank(pct=True).clip(0.001, 0.999)
            out[vals.index] = norm.ppf(ranked)
    return out


# ── Compute low vol ───────────────────────────────────────────────────────────
def compute_low_vol(symbols, rebalance_date, all_prices):
    """Compute -annualised_vol for each symbol using 1 year of daily returns."""
    result = {}
    ref = pd.Timestamp(rebalance_date)
    one_year_ago = ref - pd.DateOffset(years=1)

    for sym in symbols:
        series = all_prices.get(sym)
        if series is None or len(series) < 30:
            continue
        window = series[(series.index >= one_year_ago) & (series.index <= ref)]
        if len(window) < 30:
            continue
        daily_ret = window.pct_change().dropna()
        vol = daily_ret.std() * np.sqrt(252)
        result[sym] = -vol   # negate: lower vol → higher score

    return result


# ── Compute momentum (12-1 month) ─────────────────────────────────────────────
def compute_momentum(symbols, rebalance_date, all_prices):
    """Momentum = (P_{t-1m} / P_{t-12m}) - 1."""
    result = {}
    ref = pd.Timestamp(rebalance_date)
    t_minus_1m  = ref - pd.DateOffset(months=1)
    t_minus_12m = ref - pd.DateOffset(months=12)

    for sym in symbols:
        series = all_prices.get(sym)
        if series is None:
            continue
        p1  = price_on_or_before(series, t_minus_1m.strftime("%Y-%m-%d"))
        p12 = price_on_or_before(series, t_minus_12m.strftime("%Y-%m-%d"))
        if p1 and p12 and p12 > 0:
            result[sym] = (p1 / p12) - 1

    return result


# ── Process one rebalance date ────────────────────────────────────────────────
def process_rebalance_date(eng, rebalance_date: str, base_date: str = None):
    """
    Complete or create factor scores for a rebalance date.

    base_date: if provided, copy value_score/quality_score from this date
               (used for quarterly dates that share annual fundamentals).
    """
    print(f"\n{'='*55}")
    print(f"  {rebalance_date}")
    print(f"{'='*55}")

    ref = pd.Timestamp(rebalance_date)

    with eng.connect() as conn:
        # Load existing rows for this date
        existing = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol, value_score, quality_score,
                   composite_score, quintile
            FROM systematic_equity.factor_values
            WHERE period_date = :d
        """), conn, params={"d": rebalance_date})

    if existing.empty and base_date:
        # Create new rows by copying from base_date
        print(f"  Cloning fundamental scores from {base_date}...")
        with eng.connect() as conn:
            base_df = pd.read_sql(text("""
                SELECT TRIM(symbol) AS symbol, value_score, quality_score,
                       bp, ey, cfy, dy, gpa, roa, wca, ltde,
                       z_bp, z_ey, z_cfy, z_dy, z_gpa, z_roa, z_wca, z_ltde,
                       market_cap, book_value
                FROM systematic_equity.factor_values
                WHERE period_date = :d AND quintile IS NOT NULL
            """), conn, params={"d": base_date})

        if base_df.empty:
            print(f"  No scored rows at {base_date} — skipping.")
            return

        # Insert cloned rows for new date
        with eng.begin() as conn:
            conn.execute(text("""
                DELETE FROM systematic_equity.factor_values
                WHERE period_date = :d
            """), {"d": rebalance_date})

            for _, row in base_df.iterrows():
                conn.execute(text("""
                    INSERT INTO systematic_equity.factor_values
                    (symbol, period_date, value_score, quality_score,
                     bp, ey, cfy, dy, gpa, roa, wca, ltde,
                     z_bp, z_ey, z_cfy, z_dy, z_gpa, z_roa, z_wca, z_ltde,
                     market_cap, book_value)
                    VALUES
                    (:sym, :d, :vs, :qs,
                     :bp, :ey, :cfy, :dy, :gpa, :roa, :wca, :ltde,
                     :zbp, :zey, :zcfy, :zdy, :zgpa, :zroa, :zwca, :zltde,
                     :mc, :bv)
                    ON CONFLICT (symbol, period_date) DO NOTHING
                """), {
                    "sym": row["symbol"], "d": rebalance_date,
                    "vs": row["value_score"], "qs": row["quality_score"],
                    "bp": row.get("bp"), "ey": row.get("ey"),
                    "cfy": row.get("cfy"), "dy": row.get("dy"),
                    "gpa": row.get("gpa"), "roa": row.get("roa"),
                    "wca": row.get("wca"), "ltde": row.get("ltde"),
                    "zbp": row.get("z_bp"), "zey": row.get("z_ey"),
                    "zcfy": row.get("z_cfy"), "zdy": row.get("z_dy"),
                    "zgpa": row.get("z_gpa"), "zroa": row.get("z_roa"),
                    "zwca": row.get("z_wca"), "zltde": row.get("z_ltde"),
                    "mc": row.get("market_cap"), "bv": row.get("book_value"),
                })

        print(f"  Cloned {len(base_df)} rows")

    # Reload after potential cloning
    with eng.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(fv.symbol) AS symbol,
                   fv.value_score, fv.quality_score,
                   cs.gics_sector
            FROM systematic_equity.factor_values fv
            JOIN systematic_equity.company_static cs
              ON TRIM(fv.symbol) = TRIM(cs.symbol)
            WHERE fv.period_date = :d
              AND fv.value_score IS NOT NULL
              AND fv.quality_score IS NOT NULL
        """), conn, params={"d": rebalance_date})

    if df.empty:
        print(f"  No scored rows — skipping.")
        return

    print(f"  {len(df)} companies with value+quality scores")
    symbols = df["symbol"].tolist()

    # Download 14 months of prices for momentum + low_vol
    fetch_start = (ref - pd.DateOffset(months=14)).strftime("%Y-%m-%d")
    fetch_end   = (ref + timedelta(days=5)).strftime("%Y-%m-%d")

    print(f"  Downloading prices {fetch_start} → {fetch_end} ...")
    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i: i + BATCH_SIZE]
        bp = fetch_prices(batch, fetch_start, fetch_end)
        all_prices.update(bp)
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    print(f"  Prices retrieved: {len(all_prices)}/{len(symbols)}")

    # GBX → GBP correction for London stocks
    for sym in list(all_prices.keys()):
        if sym.endswith(".L"):
            all_prices[sym] = all_prices[sym] / 100.0

    # Compute low vol and momentum
    lv_raw = compute_low_vol(symbols, rebalance_date, all_prices)
    mo_raw = compute_momentum(symbols, rebalance_date, all_prices)
    print(f"  Low vol computed: {len(lv_raw)}/{len(symbols)}")
    print(f"  Momentum computed: {len(mo_raw)}/{len(symbols)}")

    # Merge into df
    df["low_vol_raw"]  = df["symbol"].map(lv_raw)
    df["momentum_raw"] = df["symbol"].map(mo_raw)

    # Z-score low vol and momentum (sector-neutral)
    lv_valid = df.dropna(subset=["low_vol_raw"])
    mo_valid = df.dropna(subset=["momentum_raw"])

    lv_z = pd.Series(np.nan, index=df.index)
    mo_z = pd.Series(np.nan, index=df.index)

    if len(lv_valid) >= 20:
        lv_z[lv_valid.index] = zscore_factor(lv_valid["low_vol_raw"],
                                              lv_valid["gics_sector"])
    if len(mo_valid) >= 20:
        mo_z[mo_valid.index] = zscore_factor(mo_valid["momentum_raw"],
                                              mo_valid["gics_sector"])

    # Convert z-scores to [0,1] scores
    def z_to_score(z_series):
        mn, mx = z_series.min(), z_series.max()
        if mx == mn:
            return z_series * np.nan
        return (z_series - mn) / (mx - mn)

    df["z_low_vol"]  = lv_z
    df["z_momentum"] = mo_z
    df["low_vol_score"]  = z_to_score(lv_z)
    df["momentum_score"] = z_to_score(mo_z)

    # Recompute composite (3-factor: Value 40% + Quality 40% + Momentum 20%)
    df["composite_score"] = (
        W_VALUE    * df["value_score"].fillna(0.5) +
        W_QUALITY  * df["quality_score"].fillna(0.5) +
        W_MOMENTUM * df["momentum_score"].fillna(0.5)
    )

    # Assign quintiles
    df["composite_percentile"] = df["composite_score"].rank(pct=True)
    df["quintile"] = pd.qcut(df["composite_score"], q=5,
                              labels=[5, 4, 3, 2, 1]).astype(int)

    q_counts = df["quintile"].value_counts().sort_index().to_dict()
    print(f"  Quintiles assigned: {q_counts}")

    # Update DB
    updated = 0
    with eng.begin() as conn:
        for _, row in df.iterrows():
            conn.execute(text("""
                UPDATE systematic_equity.factor_values
                SET low_vol_score        = :lvs,
                    z_low_vol            = :zlv,
                    momentum_score       = :ms,
                    z_momentum           = :zm,
                    composite_score      = :cs,
                    composite_percentile = :cp,
                    quintile             = :q
                WHERE TRIM(symbol) = :sym
                  AND period_date  = :d
            """), {
                "lvs": float(row["low_vol_score"]) if pd.notna(row["low_vol_score"]) else None,
                "zlv": float(row["z_low_vol"])     if pd.notna(row["z_low_vol"])     else None,
                "ms":  float(row["momentum_score"]) if pd.notna(row["momentum_score"]) else None,
                "zm":  float(row["z_momentum"])    if pd.notna(row["z_momentum"])    else None,
                "cs":  float(row["composite_score"]),
                "cp":  float(row["composite_percentile"]),
                "q":   int(row["quintile"]),
                "sym": row["symbol"],
                "d":   rebalance_date,
            })
            updated += 1

    print(f"  DB updated: {updated} rows")


# ── Portfolio returns for new periods ─────────────────────────────────────────
def compute_new_period_returns(eng, start_date: str, end_date: str) -> pd.DataFrame:
    print(f"\n  Computing returns: {start_date} → {end_date}")

    with eng.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol, quintile,
                   value_score, quality_score, composite_score
            FROM systematic_equity.factor_values
            WHERE period_date = :d AND quintile IS NOT NULL
        """), conn, params={"d": start_date})

    if df.empty:
        print(f"    No data — skipping.")
        return pd.DataFrame()

    symbols = df["symbol"].tolist()
    start_dt = date.fromisoformat(start_date)
    end_dt   = date.fromisoformat(end_date)
    fetch_start = (start_dt - timedelta(days=5)).isoformat()
    fetch_end   = (end_dt   + timedelta(days=5)).isoformat()

    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i: i + BATCH_SIZE]
        bp = fetch_prices(batch, fetch_start, fetch_end)
        all_prices.update(bp)
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    print(f"    Prices: {len(all_prices)}/{len(symbols)}")

    rows = []
    for _, row in df.iterrows():
        sym    = row["symbol"]
        series = all_prices.get(sym)
        if series is None:
            continue
        p_s = price_on_or_before(series, start_date)
        p_e = price_on_or_after(series, end_date)
        if not p_s or not p_e or p_s <= 0:
            continue
        if sym.endswith(".L"):
            p_s /= 100.0
            p_e /= 100.0
        gross = (p_e - p_s) / p_s
        rows.append({
            "start_date":      start_date,
            "end_date":        end_date,
            "symbol":          sym,
            "quintile":        int(row["quintile"]),
            "gross_return":    gross,
            "net_return":      gross - TC_RT,
            "value_score":     row.get("value_score"),
            "quality_score":   row.get("quality_score"),
            "composite_score": row.get("composite_score"),
        })

    period_df = pd.DataFrame(rows)
    if period_df.empty:
        return period_df

    bm_gross = period_df["gross_return"].mean()
    bm_net   = period_df["net_return"].mean()
    period_df["excess_return_gross"] = period_df["gross_return"] - bm_gross
    period_df["excess_return_net"]   = period_df["net_return"]   - bm_net
    print(f"    {len(period_df)} stock returns computed")
    return period_df


# ── Chart: extended cumulative NAV ────────────────────────────────────────────
def chart_extended_nav(extended_df: pd.DataFrame):
    """Cumulative NAV with all periods (2022 bear + 2023-2025 bull)."""
    def qret(qn):
        g = extended_df.groupby(["start_date", "end_date"])
        rows = []
        for (s, e), grp in g:
            qg = grp[grp["quintile"] == qn]
            if not qg.empty:
                rows.append({"start_date": pd.Timestamp(s),
                             "end_date": pd.Timestamp(e),
                             "net_return": qg["net_return"].mean(),
                             "bm_net": grp["net_return"].mean()})
        return pd.DataFrame(rows).sort_values("start_date")

    q1 = qret(1)
    q5 = qret(5)
    bm = q1[["start_date", "end_date", "bm_net"]].copy()

    nav_q1 = np.insert((1 + q1["net_return"]).cumprod().values, 0, 1.0)
    nav_q5 = np.insert((1 + q5["net_return"]).cumprod().values, 0, 1.0)
    nav_bm = np.insert((1 + bm["bm_net"]).cumprod().values, 0, 1.0)
    dates  = [q1["start_date"].iloc[0]] + list(q1["end_date"])

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(dates, nav_q1 * 100, label="Q1 (Long)", color="#2166ac", linewidth=2.5)
    ax.plot(dates, nav_q5 * 100, label="Q5 (Short target)", color="#d73027",
            linewidth=2.0, linestyle="--")
    ax.plot(dates, nav_bm * 100, label="Benchmark (EW)", color="black",
            linewidth=1.5, linestyle=":")

    # Shade 2022 bear market period
    ax.axvspan(pd.Timestamp("2021-12-31"), pd.Timestamp("2022-12-31"),
               alpha=0.08, color="#d73027", label="2022 bear market")
    ax.axhline(100, color="grey", linewidth=0.5, linestyle="--")

    ax.set_title("Cumulative NAV: Extended History (Dec 2021 – Dec 2025)\n"
                 "Includes 2022 bear market + 2023–2025 AI bull market",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "19_extended_nav.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


def chart_ic_extended(extended_df: pd.DataFrame):
    """IC per period across extended history."""
    rows = []
    for (s, e), grp in extended_df.groupby(["start_date", "end_date"]):
        grp2 = grp.dropna(subset=["quintile", "gross_return"])
        if len(grp2) < 20:
            continue
        ic, pval = spearmanr(-grp2["quintile"], grp2["gross_return"])
        rows.append({"start_date": pd.Timestamp(s),
                     "ic": ic, "significant": pval < 0.05})
    ic_df = pd.DataFrame(rows).sort_values("start_date")

    colors = ["#2166ac" if v > 0 else "#d73027" for v in ic_df["ic"]]
    labels = [r["start_date"].strftime("%b'%y") for _, r in ic_df.iterrows()]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(ic_df)), ic_df["ic"] * 100, color=colors,
           edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(3.5, color="grey", linewidth=1.5, linestyle="--",
               label="2022/2023 boundary")

    mean_ic = ic_df["ic"].mean()
    hit     = (ic_df["ic"] > 0).mean() * 100
    ax.text(0.98, 0.97,
            f"Mean IC: {mean_ic*100:.2f}%\nHit Rate: {hit:.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))

    ax.set_xticks(range(len(ic_df)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("IC (%)")
    ax.set_title("Information Coefficient per Quarter — Extended History (2022–2025)\n"
                 "Blue = factor worked (Q1 outperformed), Red = factor failed",
                 fontsize=12, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    path = CHARTS / "20_ic_extended.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    eng = engine()

    # Step 1: Complete Dec 2021 + add 2022 quarterly dates
    print("\nPhase 1: Completing rebalance dates for 2022...")
    process_rebalance_date(eng, "2021-12-31")                              # complete existing
    process_rebalance_date(eng, "2022-03-31", base_date="2021-12-31")     # new
    process_rebalance_date(eng, "2022-06-30", base_date="2021-12-31")     # new
    process_rebalance_date(eng, "2022-09-30", base_date="2021-12-31")     # new

    # Step 2: Compute portfolio returns for new periods
    print("\nPhase 2: Computing portfolio returns for 4 new periods...")
    new_stock_rows = []
    for start_date, end_date in NEW_PERIODS:
        period_df = compute_new_period_returns(eng, start_date, end_date)
        if not period_df.empty:
            new_stock_rows.append(period_df)

    if not new_stock_rows:
        print("No return data computed — exiting.")
        return

    new_stock_df = pd.concat(new_stock_rows, ignore_index=True)

    # Step 3: Combine with existing stock returns
    existing_stock = pd.read_csv(RESULTS / "stock_returns.csv")
    existing_stock["start_date"] = pd.to_datetime(existing_stock["start_date"])
    existing_stock["end_date"]   = pd.to_datetime(existing_stock["end_date"])

    new_stock_df["start_date"] = pd.to_datetime(new_stock_df["start_date"])
    new_stock_df["end_date"]   = pd.to_datetime(new_stock_df["end_date"])

    # Remove any existing rows for these periods (idempotent)
    new_period_starts = new_stock_df["start_date"].unique()
    existing_filtered = existing_stock[~existing_stock["start_date"].isin(new_period_starts)]
    combined = pd.concat([new_stock_df, existing_filtered], ignore_index=True)
    combined = combined.sort_values(["start_date", "symbol"]).reset_index(drop=True)

    combined.to_csv(RESULTS / "stock_returns_extended.csv", index=False)
    print(f"\n  Saved stock_returns_extended.csv ({len(combined)} rows, "
          f"{combined['start_date'].nunique()} periods)")

    # Step 4: Summary by period
    print(f"\n{'='*65}")
    print("EXTENDED PERFORMANCE SUMMARY (2022 bear + 2023–2025 bull)")
    print(f"{'='*65}")

    print(f"\n{'Period':<30} {'Q1':>7} {'Q5':>7} {'Spread':>8} {'BM':>7} {'Works':>7}")
    print("-" * 65)

    for (s, e), grp in combined.groupby(["start_date", "end_date"]):
        q1r = grp[grp["quintile"] == 1]["gross_return"].mean()
        q5r = grp[grp["quintile"] == 5]["gross_return"].mean()
        bmr = grp["gross_return"].mean()
        spread = q1r - q5r
        works = "✓" if spread > 0 else "✗"
        year = pd.Timestamp(s).year
        tag = " ← BEAR" if year == 2022 else ""
        print(f"  {pd.Timestamp(s).strftime('%Y-%m-%d')} → "
              f"{pd.Timestamp(e).strftime('%Y-%m-%d')}  "
              f"{q1r*100:>5.2f}%  {q5r*100:>5.2f}%  "
              f"{spread*100:>6.2f}%  {bmr*100:>5.2f}%  {works}{tag}")

    # Overall stats
    q1_all = combined[combined["quintile"] == 1]["net_return"]
    q5_all = combined[combined["quintile"] == 5]["net_return"]
    n_periods = combined["start_date"].nunique()
    n_works = 0
    for (s, e), grp in combined.groupby(["start_date", "end_date"]):
        q1r = grp[grp["quintile"] == 1]["gross_return"].mean()
        q5r = grp[grp["quintile"] == 5]["gross_return"].mean()
        if q1r > q5r:
            n_works += 1

    # Annualised
    def ann(ser):
        avg = ser.mean()
        vol = ser.std(ddof=1) * np.sqrt(4)
        ret = (1 + avg) ** 4 - 1
        sharpe = ret / vol if vol > 0 else np.nan
        return ret, vol, sharpe

    r1, v1, s1 = ann(q1_all)
    r5, v5, s5 = ann(q5_all)

    print(f"\n{'='*65}")
    print(f"SUMMARY OVER {n_periods} QUARTERS")
    print(f"{'='*65}")
    print(f"  Q1 factor works: {n_works}/{n_periods} quarters ({n_works/n_periods*100:.0f}%)")
    print(f"  Q1:  {r1*100:.2f}% p.a.  vol={v1*100:.2f}%  Sharpe={s1:.3f}")
    print(f"  Q5:  {r5*100:.2f}% p.a.  vol={v5*100:.2f}%  Sharpe={s5:.3f}")
    print(f"  Spread: {(r1-r5)*100:.2f}% p.a.")

    print(f"\nAll done. Extended results in {RESULTS}")


if __name__ == "__main__":
    main()
