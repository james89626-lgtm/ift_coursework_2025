"""Step 4 — Compute Mar 31 and Sep 30 quarterly rebalance factor scores.

Adds the 6 missing quarter-end dates to give a full quarterly backtest schedule:

  Mar 2023  (base: Dec 2022)   Sep 2023  (base: Dec 2022)
  Mar 2024  (base: Dec 2023)   Sep 2024  (base: Dec 2023)
  Mar 2025  (base: Dec 2024)   Sep 2025  (base: Dec 2024)

Methodology (same as step3_june_rebalance.py):
  - Annual financials from the prior December 31 (no look-ahead bias:
      Mar 31 lag cutoff = Dec 31, Sep 30 lag cutoff = Jun 30 — both clear)
  - Prices and volatility updated to the quarter-end date
  - Price-based metrics recomputed: bp, ey, cfy, dy, market_cap
  - Quality metrics unchanged: gpa, wca, ltde, roa
  - Composite = 40% Value + 40% Quality + 20% Low Vol

Full quarterly schedule after this script:
  Dec 22 → Mar 23 → Jun 23 → Sep 23 → Dec 23
  Dec 23 → Mar 24 → Jun 24 → Sep 24 → Dec 24
  Dec 24 → Mar 25 → Jun 25 → Sep 25 → Dec 25
  = 12 complete holding periods

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step4_quarterly_rebalance.py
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

# ── Config ───────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres", password="postgres", database="fift")
CSV_OUT = Path(__file__).parents[1] / "static" / "factor_values.csv"

# quarter-end date → prior December 31 financial base
QUARTERLY_SCHEDULE = {
    "2023-03-31": "2022-12-31",
    "2023-09-30": "2022-12-31",
    "2024-03-31": "2023-12-31",
    "2024-09-30": "2023-12-31",
    "2025-03-31": "2024-12-31",
    "2025-09-30": "2024-12-31",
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


# ── DB helpers ────────────────────────────────────────────────────────────────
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


# ── Scoring helpers ───────────────────────────────────────────────────────────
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


# ── Price helpers ─────────────────────────────────────────────────────────────
def fetch_prices_batch(symbols: list, start: str, end: str) -> dict:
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


# ── Core processing ───────────────────────────────────────────────────────────
def process_quarter(engine, qdate: str, prior_dec: str):
    print(f"\n{'='*60}")
    print(f"Processing {qdate}  (base: {prior_dec})")
    print(f"{'='*60}")

    # Load prior December base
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

    # Download 1 year of daily prices ending at qdate
    q_dt = date.fromisoformat(qdate)
    start_dt = (q_dt - timedelta(days=370)).isoformat()
    end_dt = (q_dt + timedelta(days=1)).isoformat()

    symbols = df["symbol"].tolist()
    print(f"  Downloading prices {start_dt} → {qdate} ...")

    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        bp = fetch_prices_batch(batch, start_dt, end_dt)
        all_prices.update(bp)
        print(
            f"    Batch {i//BATCH_SIZE+1}/{math.ceil(len(symbols)/BATCH_SIZE)}: "
            f"{len(bp)}/{len(batch)} retrieved"
        )
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    # Extract quarter-end price, prior Dec price, and vol
    q_prices = {}
    dec_prices = {}
    low_vol_map = {}

    for sym in symbols:
        series = all_prices.get(sym)
        if series is None:
            q_prices[sym] = dec_prices[sym] = low_vol_map[sym] = np.nan
            continue
        qp = price_on_or_before(series, qdate)
        dp = price_on_or_before(series, prior_dec)
        q_prices[sym] = qp if qp else np.nan
        dec_prices[sym] = dp if dp else np.nan
        av = annualised_vol(series, sym.endswith(".L"))
        low_vol_map[sym] = -av if av is not None else np.nan

    df["q_price"] = df["symbol"].map(q_prices)
    df["dec_price"] = df["symbol"].map(dec_prices)
    df["low_vol"] = df["symbol"].map(low_vol_map)

    # GBX → GBP for London stocks
    is_london = df["symbol"].str.endswith(".L")
    df["q_price"] = df["q_price"].where(~is_london, df["q_price"] / 100.0)
    df["dec_price"] = df["dec_price"].where(~is_london, df["dec_price"] / 100.0)

    # Shares from Dec market_cap / Dec price
    df["shares"] = np.where(
        df["dec_price"].notna() & (df["dec_price"] > 0),
        df["market_cap_dec"] / df["dec_price"],
        np.nan,
    )

    # New market cap
    df["market_cap"] = np.where(
        df["q_price"].notna() & df["shares"].notna(),
        df["q_price"] * df["shares"],
        np.nan,
    )

    # Recompute price-based metrics
    df["bp"] = np.where(
        df["book_value"].notna()
        & (df["book_value"] > 0)
        & df["q_price"].notna()
        & (df["q_price"] > 0),
        df["book_value"] / df["q_price"],
        np.nan,
    )

    eps = np.where(
        df["ey_dec"].notna() & df["dec_price"].notna() & (df["dec_price"] > 0),
        df["ey_dec"] * df["dec_price"],
        np.nan,
    )
    df["ey"] = np.where(
        (eps > 0) & df["q_price"].notna() & (df["q_price"] > 0),
        eps / df["q_price"],
        np.nan,
    )

    fcf = np.where(
        df["cfy_dec"].notna() & df["market_cap_dec"].notna(),
        df["cfy_dec"] * df["market_cap_dec"],
        np.nan,
    )
    df["cfy"] = np.where(
        pd.notna(fcf) & df["market_cap"].notna() & (df["market_cap"] > 0),
        fcf / df["market_cap"],
        np.nan,
    )

    div_rate = np.where(
        df["dy_dec"].notna() & df["dec_price"].notna() & (df["dec_price"] > 0),
        df["dy_dec"] * df["dec_price"],
        0.0,
    )
    df["dy"] = np.where(
        df["q_price"].notna() & (df["q_price"] > 0),
        div_rate / df["q_price"],
        np.nan,
    )

    n_price = df["q_price"].notna().sum()
    n_vol = df["low_vol"].notna().sum()
    print(f"  Quarter price: {n_price}/{len(df)} | Low vol: {n_vol}/{len(df)}")

    # Sector-neutral z-scores for all 9 metrics
    for metric in ["bp", "ey", "cfy", "dy", "gpa", "wca", "ltde", "roa", "low_vol"]:
        df[f"z_{metric}"] = sector_neutral_zscore(df[metric], df["gics_sector"])

    # Dimension scores
    value_w = {"bp": 0.15, "ey": 0.35, "cfy": 0.35, "dy": 0.15}
    quality_w = {"gpa": 0.33, "wca": 0.17, "ltde": 0.33, "roa": 0.17}
    low_vol_w = {"low_vol": 1.0}

    df["value_score"] = _to_zscore(_weighted_dimension(df, [f"z_{m}" for m in value_w], value_w))
    df["quality_score"] = _to_zscore(
        _weighted_dimension(df, [f"z_{m}" for m in quality_w], quality_w)
    )
    df["low_vol_score"] = _to_zscore(_weighted_dimension(df, ["z_low_vol"], low_vol_w))

    # Composite 40/40/20
    mask_v = df["value_score"].notna()
    mask_q = df["quality_score"].notna()
    mask_l = df["low_vol_score"].notna()

    num = (
        mask_v * W_VALUE * df["value_score"].fillna(0.0)
        + mask_q * W_QUALITY * df["quality_score"].fillna(0.0)
        + mask_l * W_LOW_VOL * df["low_vol_score"].fillna(0.0)
    )
    den = mask_v * W_VALUE + mask_q * W_QUALITY + mask_l * W_LOW_VOL

    df["composite_score"] = _to_zscore(
        pd.Series(np.where(den > 0, num / den, np.nan), index=df.index, dtype=float)
    )

    valid = df["composite_score"].notna()
    n = valid.sum()
    pct = pd.Series(np.nan, index=df.index, dtype=float)
    if n > 0:
        ranks = df.loc[valid, "composite_score"].rank(method="average")
        pct[valid] = ranks / n
    df["composite_percentile"] = pct

    def _q(p):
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

    df["quintile"] = df["composite_percentile"].apply(_q)

    q_dist = df["quintile"].value_counts().sort_index().to_dict()
    print(f"  Composite scores: {df['composite_score'].notna().sum()} | Quintiles: {q_dist}")

    # Upsert into DB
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
        rec["period_date"] = qdate
        rec["run_id"] = f"quarterly_rebalance_{qdate}"
        records.append(rec)

    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
    print(f"  Inserted/updated {len(records)} rows for {qdate}.")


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

    for qdate, prior_dec in QUARTERLY_SCHEDULE.items():
        process_quarter(engine, qdate, prior_dec)

    export_csv(engine)

    # Final summary
    print("\nFull quarterly rebalance schedule:")
    with engine.connect() as conn:
        counts = pd.read_sql(
            text(
                """
            SELECT TO_CHAR(period_date,'YYYY-MM-DD') as d,
                   COUNT(composite_score) as scores,
                   COUNT(CASE WHEN quintile=1 THEN 1 END) as q1
            FROM systematic_equity.factor_values
            GROUP BY period_date ORDER BY period_date
        """
            ),
            conn,
        )
    for _, row in counts.iterrows():
        print(f"  {row['d']}: {row['scores']} scores, Q1={row['q1']}")

    print("\nDone. 12 complete quarterly holding periods ready.")


if __name__ == "__main__":
    main()
