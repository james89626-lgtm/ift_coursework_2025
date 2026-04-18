"""Step 3 — Compute June 30 rebalance factor scores for semi-annual backtesting.

For each June 30 date we:
  1. Load the December 31 prior-year factor rows as the financial base
     (same eligible companies, same annual financials — 3-month lag still satisfied
     since lag cutoff for Jun 30 is Mar 31, which is after the Dec 31 fiscal year-end).
  2. Download 1 year of daily prices ending June 30 from Yahoo Finance.
     This single download provides:
       - The June 30 closing price (used to recompute price-based metrics)
       - The December 31 price (looked up in the same series, used to back-calculate
         shares outstanding and EPS)
       - The full daily series for annualised volatility (Low Vol metric)
  3. Recompute all price-dependent metrics with the new June 30 price:
       bp  = book_value / june_price
       ey  = (ey_dec × dec_price) / june_price
       cfy = (cfy_dec × market_cap_dec) / new_market_cap
       dy  = (dy_dec  × dec_price) / june_price
       market_cap = june_price × shares
     Quality metrics (gpa, wca, ltde, roa) are unchanged (no price dependency).
  4. Apply full sector-neutral 3-step z-scoring to all 9 metrics.
  5. Compute Value, Quality, Low Vol dimension scores.
  6. Compute composite = 40% Value + 40% Quality + 20% Low Vol.
  7. INSERT new rows into factor_values with period_date = June 30.

Rebalance dates generated (skipping Jun 2022 — Dec 2021 base is too sparse):
  Jun 2023  (base: Dec 2022, ~593 companies)
  Jun 2024  (base: Dec 2023, ~596 companies)
  Jun 2025  (base: Dec 2024, ~597 companies)

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step3_june_rebalance.py
"""

import math
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres", password="postgres", database="fift")
CSV_OUT = Path(__file__).parents[1] / "static" / "factor_values.csv"

# June 30 dates → prior December 31 base
JUNE_SCHEDULE = {
    "2023-06-30": "2022-12-31",
    "2024-06-30": "2023-12-31",
    "2025-06-30": "2024-12-31",
}

MIN_TRADING_DAYS = 20
BATCH_SIZE = 50
BATCH_SLEEP = 2

W_VALUE = 0.40
W_QUALITY = 0.40
W_LOW_VOL = 0.20

WINSOR_LO = 0.05
WINSOR_HI = 0.95
SMALL_SECTOR_MIN = 5


# ── DB helpers ───────────────────────────────────────────────────────────────
def _engine():
    url = (
        f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
        f"@{PG['host']}:{PG['port']}/{PG['database']}"
    )
    return create_engine(url)


def _clean(val):
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val


# ── Scoring helpers ──────────────────────────────────────────────────────────
def _assign_groups(sectors: pd.Series) -> pd.Series:
    counts = sectors.value_counts()
    small = counts[counts < SMALL_SECTOR_MIN].index
    groups = sectors.copy()
    groups[groups.isin(small)] = "__pooled__"
    return groups


def _winsorise(s: pd.Series) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 2:
        return s
    lo, hi = valid.quantile([WINSOR_LO, WINSOR_HI])
    return s.clip(lower=lo, upper=hi)


def _to_zscore(s: pd.Series) -> pd.Series:
    valid_mask = s.notna()
    n = valid_mask.sum()
    if n < 2:
        return pd.Series(np.nan, index=s.index)
    result = pd.Series(np.nan, index=s.index, dtype=float)
    ranks = s[valid_mask].rank(method="average")
    p = ranks / (n + 1)
    result[valid_mask] = p.apply(norm.ppf)
    return result


def sector_neutral_zscore(values: pd.Series, sectors: pd.Series) -> pd.Series:
    groups = _assign_groups(sectors)
    result = pd.Series(np.nan, index=values.index, dtype=float)
    for group, idx in groups.groupby(groups).groups.items():
        s = _winsorise(values.loc[idx].copy())
        result.loc[idx] = _to_zscore(s).values
    return result


def _weighted_dimension(df: pd.DataFrame, z_cols: list, base_weights: dict) -> pd.Series:
    raw = pd.Series(np.nan, index=df.index, dtype=float)
    for i in df.index:
        available = {col: base_weights[col[2:]] for col in z_cols if pd.notna(df.loc[i, col])}
        if not available:
            continue
        total_w = sum(available.values())
        raw[i] = sum(df.loc[i, col] * w for col, w in available.items()) / total_w
    return raw


# ── Price fetching ────────────────────────────────────────────────────────────
def fetch_prices_batch(symbols: list, start: str, end: str) -> dict:
    """Returns {symbol: pd.Series of daily close prices}."""
    result = {}
    try:
        raw = yf.download(
            symbols,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            return result
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        if not isinstance(raw.columns, pd.MultiIndex):
            close.columns = symbols
        for sym in symbols:
            sym_c = sym.strip()
            if sym_c in close.columns:
                s = close[sym_c].dropna()
                if len(s) >= MIN_TRADING_DAYS:
                    result[sym_c] = s
    except Exception as e:
        print(f"    Warning: batch failed — {e}")
    return result


def price_on_or_before(series: pd.Series, target: str) -> float | None:
    """Return the most recent price on or before target date."""
    target_dt = pd.Timestamp(target)
    before = series[series.index <= target_dt]
    if before.empty:
        return None
    return float(before.iloc[-1])


def annualised_vol(series: pd.Series, is_london: bool) -> float | None:
    px = series.values.astype(float)
    if is_london:
        px = px / 100.0
    if len(px) < MIN_TRADING_DAYS + 1:
        return None
    returns = np.diff(px) / px[:-1]
    if len(returns) < 2:
        return None
    return float(np.std(returns, ddof=1)) * np.sqrt(252)


# ── Main processing ──────────────────────────────────────────────────────────
def process_june(engine, june_date: str, prior_dec: str):
    print(f"\n{'='*60}")
    print(f"Processing {june_date}  (base: {prior_dec})")
    print(f"{'='*60}")

    # 1. Load prior December base rows
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                """
            SELECT
                fv.symbol,
                cs.gics_sector,
                fv.market_cap   AS market_cap_dec,
                fv.book_value,
                fv.bp           AS bp_dec,
                fv.ey           AS ey_dec,
                fv.cfy          AS cfy_dec,
                fv.dy           AS dy_dec,
                fv.gpa,
                fv.wca,
                fv.ltde,
                fv.roa,
                fv.run_id
            FROM systematic_equity.factor_values fv
            LEFT JOIN systematic_equity.company_static cs
                ON TRIM(fv.symbol) = TRIM(cs.symbol)
            WHERE fv.period_date = :d
              AND fv.composite_score IS NOT NULL
        """
            ),
            conn,
            params={"d": prior_dec},
        )

    df["symbol"] = df["symbol"].str.strip()
    df["gics_sector"] = df["gics_sector"].fillna("Unknown")
    print(f"  Loaded {len(df)} eligible companies from {prior_dec}.")

    # 2. Fetch 1-year price history ending June 30
    june_dt = date.fromisoformat(june_date)
    start_dt = (june_dt - timedelta(days=370)).isoformat()  # slight buffer
    end_dt = (june_dt + timedelta(days=1)).isoformat()

    symbols = df["symbol"].tolist()
    print(f"  Downloading prices {start_dt} → {june_date} ...")

    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        batch_prices = fetch_prices_batch(batch, start_dt, end_dt)
        all_prices.update(batch_prices)
        print(
            f"    Batch {i // BATCH_SIZE + 1}/{math.ceil(len(symbols) / BATCH_SIZE)}: "
            f"{len(batch_prices)}/{len(batch)} retrieved"
        )
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    # 3. Recompute price-dependent metrics + low vol
    june_prices = {}
    dec_prices = {}
    low_vol_map = {}

    for sym in symbols:
        series = all_prices.get(sym)
        if series is None:
            june_prices[sym] = np.nan
            dec_prices[sym] = np.nan
            low_vol_map[sym] = np.nan
            continue

        jp = price_on_or_before(series, june_date)
        dp = price_on_or_before(series, prior_dec)
        june_prices[sym] = jp if jp else np.nan
        dec_prices[sym] = dp if dp else np.nan

        is_london = sym.endswith(".L")
        av = annualised_vol(series, is_london)
        low_vol_map[sym] = -av if av is not None else np.nan

    df["june_price"] = df["symbol"].map(june_prices)
    df["dec_price"] = df["symbol"].map(dec_prices)
    df["low_vol"] = df["symbol"].map(low_vol_map)

    # GBX → GBP conversion for .L stocks
    is_london = df["symbol"].str.endswith(".L")
    df["june_price"] = df["june_price"].where(~is_london, df["june_price"] / 100.0)
    df["dec_price"] = df["dec_price"].where(~is_london, df["dec_price"] / 100.0)

    # Back-calculate shares from Dec market_cap and Dec price
    df["shares"] = np.where(
        df["dec_price"].notna() & (df["dec_price"] > 0),
        df["market_cap_dec"] / df["dec_price"],
        np.nan,
    )

    # New market cap
    df["market_cap"] = np.where(
        df["june_price"].notna() & df["shares"].notna(),
        df["june_price"] * df["shares"],
        np.nan,
    )

    # Recompute price-based metrics
    df["bp"] = np.where(
        df["book_value"].notna()
        & (df["book_value"] > 0)
        & df["june_price"].notna()
        & (df["june_price"] > 0),
        df["book_value"] / df["june_price"],
        np.nan,
    )

    # EPS back-calculated: eps = ey_dec × dec_price
    eps = np.where(
        df["ey_dec"].notna() & df["dec_price"].notna() & (df["dec_price"] > 0),
        df["ey_dec"] * df["dec_price"],
        np.nan,
    )
    df["ey"] = np.where(
        (eps > 0) & df["june_price"].notna() & (df["june_price"] > 0),
        eps / df["june_price"],
        np.nan,
    )

    # FCF back-calculated: fcf = cfy_dec × market_cap_dec
    fcf = np.where(
        df["cfy_dec"].notna() & df["market_cap_dec"].notna(),
        df["cfy_dec"] * df["market_cap_dec"],
        np.nan,
    )
    df["cfy"] = np.where(
        (fcf is not np.nan) & df["market_cap"].notna() & (df["market_cap"] > 0),
        fcf / df["market_cap"],
        np.nan,
    )

    # Dividend back-calculated: div_rate = dy_dec × dec_price
    div_rate = np.where(
        df["dy_dec"].notna() & df["dec_price"].notna() & (df["dec_price"] > 0),
        df["dy_dec"] * df["dec_price"],
        0.0,
    )
    df["dy"] = np.where(
        df["june_price"].notna() & (df["june_price"] > 0),
        div_rate / df["june_price"],
        np.nan,
    )

    # Quality metrics unchanged
    # gpa, wca, ltde, roa already in df

    n_with_price = df["june_price"].notna().sum()
    n_with_vol = df["low_vol"].notna().sum()
    print(f"  June price available: {n_with_price}/{len(df)} | Low vol: {n_with_vol}/{len(df)}")

    # 4. Sector-neutral z-scoring for all 9 metrics
    for metric in ["bp", "ey", "cfy", "dy", "gpa", "wca", "ltde", "roa", "low_vol"]:
        df[f"z_{metric}"] = sector_neutral_zscore(df[metric], df["gics_sector"])

    # 5. Dimension scores
    value_weights = {"bp": 0.15, "ey": 0.35, "cfy": 0.35, "dy": 0.15}
    quality_weights = {"gpa": 0.33, "wca": 0.17, "ltde": 0.33, "roa": 0.17}
    low_vol_weights = {"low_vol": 1.0}

    v_raw = _weighted_dimension(df, [f"z_{m}" for m in value_weights], value_weights)
    q_raw = _weighted_dimension(df, [f"z_{m}" for m in quality_weights], quality_weights)
    lv_raw = _weighted_dimension(df, ["z_low_vol"], low_vol_weights)

    df["value_score"] = _to_zscore(v_raw)
    df["quality_score"] = _to_zscore(q_raw)
    df["low_vol_score"] = _to_zscore(lv_raw)

    # 6. Composite: 40/40/20 with weight renormalisation
    mask_v = df["value_score"].notna()
    mask_q = df["quality_score"].notna()
    mask_l = df["low_vol_score"].notna()

    v = df["value_score"].fillna(0.0)
    q = df["quality_score"].fillna(0.0)
    lv = df["low_vol_score"].fillna(0.0)

    numerator = mask_v * W_VALUE * v + mask_q * W_QUALITY * q + mask_l * W_LOW_VOL * lv
    denominator = mask_v * W_VALUE + mask_q * W_QUALITY + mask_l * W_LOW_VOL

    composite_raw = pd.Series(
        np.where(denominator > 0, numerator / denominator, np.nan),
        index=df.index,
        dtype=float,
    )
    df["composite_score"] = _to_zscore(composite_raw)

    valid = df["composite_score"].notna()
    n = valid.sum()
    pct = pd.Series(np.nan, index=df.index, dtype=float)
    if n > 0:
        ranks = df.loc[valid, "composite_score"].rank(method="average")
        pct[valid] = ranks / n
    df["composite_percentile"] = pct

    def _quintile(p):
        if pd.isna(p):
            return None
        if p >= 0.80:
            return 1
        if p >= 0.60:
            return 2
        if p >= 0.40:
            return 3
        if p >= 0.20:
            return 4
        return 5

    df["quintile"] = df["composite_percentile"].apply(_quintile)

    q_dist = df["quintile"].value_counts().sort_index().to_dict()
    print(f"  Composite scores: {df['composite_score'].notna().sum()} | Quintiles: {q_dist}")

    # 7. Upsert into DB
    upsert_sql = text(
        """
        INSERT INTO systematic_equity.factor_values
            (symbol, period_date, run_id, market_cap, book_value,
             bp, ey, cfy, dy, gpa, wca, ltde, roa,
             z_bp, z_ey, z_cfy, z_dy, z_gpa, z_wca, z_ltde, z_roa,
             low_vol, z_low_vol,
             value_score, quality_score, low_vol_score,
             composite_score, composite_percentile, quintile)
        VALUES
            (:symbol, :period_date, :run_id, :market_cap, :book_value,
             :bp, :ey, :cfy, :dy, :gpa, :wca, :ltde, :roa,
             :z_bp, :z_ey, :z_cfy, :z_dy, :z_gpa, :z_wca, :z_ltde, :z_roa,
             :low_vol, :z_low_vol,
             :value_score, :quality_score, :low_vol_score,
             :composite_score, :composite_percentile, :quintile)
        ON CONFLICT (symbol, period_date) DO UPDATE SET
            run_id               = EXCLUDED.run_id,
            market_cap           = EXCLUDED.market_cap,
            book_value           = EXCLUDED.book_value,
            bp                   = EXCLUDED.bp,
            ey                   = EXCLUDED.ey,
            cfy                  = EXCLUDED.cfy,
            dy                   = EXCLUDED.dy,
            gpa                  = EXCLUDED.gpa,
            wca                  = EXCLUDED.wca,
            ltde                 = EXCLUDED.ltde,
            roa                  = EXCLUDED.roa,
            z_bp                 = EXCLUDED.z_bp,
            z_ey                 = EXCLUDED.z_ey,
            z_cfy                = EXCLUDED.z_cfy,
            z_dy                 = EXCLUDED.z_dy,
            z_gpa                = EXCLUDED.z_gpa,
            z_wca                = EXCLUDED.z_wca,
            z_ltde               = EXCLUDED.z_ltde,
            z_roa                = EXCLUDED.z_roa,
            low_vol              = EXCLUDED.low_vol,
            z_low_vol            = EXCLUDED.z_low_vol,
            value_score          = EXCLUDED.value_score,
            quality_score        = EXCLUDED.quality_score,
            low_vol_score        = EXCLUDED.low_vol_score,
            composite_score      = EXCLUDED.composite_score,
            composite_percentile = EXCLUDED.composite_percentile,
            quintile             = EXCLUDED.quintile
    """
    )

    output_cols = [
        "bp",
        "ey",
        "cfy",
        "dy",
        "gpa",
        "wca",
        "ltde",
        "roa",
        "z_bp",
        "z_ey",
        "z_cfy",
        "z_dy",
        "z_gpa",
        "z_wca",
        "z_ltde",
        "z_roa",
        "low_vol",
        "z_low_vol",
        "value_score",
        "quality_score",
        "low_vol_score",
        "composite_score",
        "composite_percentile",
        "quintile",
        "market_cap",
        "book_value",
    ]

    records = []
    for row in df.to_dict("records"):
        rec = {col: _clean(row.get(col)) for col in output_cols}
        rec["symbol"] = row["symbol"].ljust(12)
        rec["period_date"] = june_date
        rec["run_id"] = f"june_rebalance_{june_date}"
        records.append(rec)

    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
    print(f"  Inserted/updated {len(records)} rows for {june_date}.")


def export_csv(engine):
    print(f"\nExporting full factor_values to {CSV_OUT} ...")
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                """
            SELECT symbol, period_date, market_cap, book_value,
                   value_score, run_id, quality_score, composite_score,
                   bp, ey, cfy, dy, gpa, wca, ltde, roa,
                   z_bp, z_ey, z_cfy, z_dy, z_gpa, z_wca, z_ltde, z_roa,
                   low_vol, z_low_vol, low_vol_score,
                   composite_percentile, quintile
            FROM systematic_equity.factor_values
            ORDER BY period_date, symbol
        """
            ),
            conn,
        )
    df["symbol"] = df["symbol"].str.strip()
    df.to_csv(CSV_OUT, index=False)
    print(f"Saved {len(df)} rows to {CSV_OUT}")


def main():
    engine = _engine()

    # Verify base data exists
    with engine.connect() as conn:
        counts = pd.read_sql(
            text(
                """
            SELECT TO_CHAR(period_date,'YYYY-MM-DD') as d, COUNT(*) as n
            FROM systematic_equity.factor_values
            GROUP BY period_date ORDER BY period_date
        """
            ),
            conn,
        )
    print("Current factor_values row counts:")
    for _, row in counts.iterrows():
        print(f"  {row['d']}: {row['n']} rows")

    for june_date, prior_dec in JUNE_SCHEDULE.items():
        process_june(engine, june_date, prior_dec)

    export_csv(engine)

    # Final summary
    print("\nFinal rebalance schedule:")
    with engine.connect() as conn:
        counts = pd.read_sql(
            text(
                """
            SELECT TO_CHAR(period_date,'YYYY-MM-DD') as d,
                   COUNT(*) as total,
                   COUNT(composite_score) as with_score,
                   COUNT(CASE WHEN quintile=1 THEN 1 END) as q1
            FROM systematic_equity.factor_values
            GROUP BY period_date ORDER BY period_date
        """
            ),
            conn,
        )
    for _, row in counts.iterrows():
        print(f"  {row['d']}: {row['with_score']} scores, Q1={row['q1']}")

    print("\nAll done. Semi-annual rebalance data ready.")


if __name__ == "__main__":
    main()
