"""Step 2 — Fetch daily prices via yfinance, compute Low Volatility, update DB.

For each rebalance date:
  1. Loads all symbols and their value_score / quality_score from factor_values.
  2. Downloads 1 year of daily prices from Yahoo Finance.
  3. Computes annualised volatility = σ(daily returns) × √252, negates it.
  4. Applies sector-neutral 3-step z-scoring (winsorise → rank → Φ⁻¹).
  5. Re-computes composite_score = 40% Value + 40% Quality + 20% Low Vol.
  6. UPDATEs factor_values with low_vol, z_low_vol, low_vol_score, composite_score,
     composite_percentile, quintile.
  7. Exports updated factor_values.csv.

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step2_add_low_vol.py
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

REBALANCE_DATES = ["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
LOOKBACK_DAYS = 365  # calendar days back from rebalance date
MIN_TRADING_DAYS = 20  # minimum rows needed to compute vol
BATCH_SIZE = 50  # symbols per yfinance batch download
BATCH_SLEEP = 2  # seconds between batches

# Composite weights
W_VALUE = 0.40
W_QUALITY = 0.40
W_LOW_VOL = 0.20

# Winsorisation bounds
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
    """Apply 3-step sector-neutral z-score to a metric Series."""
    groups = _assign_groups(sectors)
    result = pd.Series(np.nan, index=values.index, dtype=float)
    for group, idx in groups.groupby(groups).groups.items():
        s = _winsorise(values.loc[idx].copy())
        result.loc[idx] = _to_zscore(s).values
    return result


# ── Volatility computation ───────────────────────────────────────────────────
def compute_annualised_vol(prices: pd.Series) -> float | None:
    """Compute annualised volatility from a price series. Returns None if insufficient data."""
    px = prices.dropna().values.astype(float)
    if len(px) < MIN_TRADING_DAYS + 1:
        return None
    returns = np.diff(px) / px[:-1]
    if len(returns) < 2:
        return None
    return float(np.std(returns, ddof=1)) * np.sqrt(252)


def fetch_prices_batch(symbols: list, start: str, end: str) -> dict:
    """Download daily close prices for a batch of symbols. Returns {symbol: pd.Series}."""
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

        # yfinance returns MultiIndex columns when multiple symbols
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"]
        else:
            close = raw[["Close"]]
            close.columns = symbols

        for sym in symbols:
            sym_clean = sym.strip()
            if sym_clean in close.columns:
                result[sym_clean] = close[sym_clean].dropna()
    except Exception as e:
        print(f"    Warning: batch download failed — {e}")
    return result


# ── Main processing ──────────────────────────────────────────────────────────
def process_date(engine, run_date: str):
    print(f"\n{'='*60}")
    print(f"Processing {run_date}")
    print(f"{'='*60}")

    # Load existing factor rows for this date
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                """
                SELECT fv.symbol, fv.value_score, fv.quality_score,
                       cs.gics_sector
                FROM systematic_equity.factor_values fv
                LEFT JOIN systematic_equity.company_static cs
                    ON TRIM(fv.symbol) = TRIM(cs.symbol)
                WHERE fv.period_date = :d
            """
            ),
            conn,
            params={"d": run_date},
        )

    if df.empty:
        print(f"  No rows found for {run_date} — skipping.")
        return

    df["symbol"] = df["symbol"].str.strip()
    df["gics_sector"] = df["gics_sector"].fillna("Unknown")
    print(f"  Loaded {len(df)} companies from factor_values.")

    # Fetch prices for vol computation
    run_dt = date.fromisoformat(run_date)
    start_dt = (run_dt - timedelta(days=LOOKBACK_DAYS)).isoformat()
    end_dt = (run_dt + timedelta(days=1)).isoformat()  # yfinance end is exclusive

    symbols = df["symbol"].tolist()
    print(f"  Downloading prices {start_dt} → {run_date} for {len(symbols)} symbols ...")

    all_prices = {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        batch_prices = fetch_prices_batch(batch, start_dt, end_dt)
        all_prices.update(batch_prices)
        print(
            f"    Batch {i//BATCH_SIZE + 1}/{math.ceil(len(symbols)/BATCH_SIZE)}: "
            f"{len(batch_prices)}/{len(batch)} symbols retrieved"
        )
        if i + BATCH_SIZE < len(symbols):
            time.sleep(BATCH_SLEEP)

    # Compute low_vol metric (negated annualised vol)
    vol_map = {}
    for sym in symbols:
        sym_yf = sym  # symbols already have .L suffix etc.
        prices = all_prices.get(sym_yf)
        if prices is None or len(prices) < MIN_TRADING_DAYS:
            vol_map[sym] = np.nan
            continue
        # GBX → GBP conversion for London stocks
        px = prices.values.astype(float)
        if sym.endswith(".L"):
            px = px / 100.0
        vol = compute_annualised_vol(pd.Series(px))
        vol_map[sym] = -vol if vol is not None else np.nan

    df["low_vol"] = df["symbol"].map(vol_map)
    n_with_vol = df["low_vol"].notna().sum()
    print(f"  Low vol computed for {n_with_vol}/{len(df)} companies.")

    # Sector-neutral z-score for low_vol
    df["z_low_vol"] = sector_neutral_zscore(df["low_vol"], df["gics_sector"])

    # Low vol dimension score = re-rank z_low_vol across universe
    df["low_vol_score"] = _to_zscore(df["z_low_vol"])

    # Recompute composite with 40/40/20 weights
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

    # Percentile and quintile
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

    # Update DB
    update_sql = text(
        """
        UPDATE systematic_equity.factor_values SET
            low_vol              = :low_vol,
            z_low_vol            = :z_low_vol,
            low_vol_score        = :low_vol_score,
            composite_score      = :composite_score,
            composite_percentile = :composite_percentile,
            quintile             = :quintile
        WHERE TRIM(symbol) = :symbol
          AND period_date = :period_date
    """
    )

    records = [
        {
            "symbol": row["symbol"],
            "period_date": run_date,
            "low_vol": _clean(row["low_vol"]),
            "z_low_vol": _clean(row["z_low_vol"]),
            "low_vol_score": _clean(row["low_vol_score"]),
            "composite_score": _clean(row["composite_score"]),
            "composite_percentile": _clean(row["composite_percentile"]),
            "quintile": _clean(row["quintile"]),
        }
        for row in df.to_dict("records")
    ]

    with engine.begin() as conn:
        conn.execute(update_sql, records)

    print(f"  Updated {len(records)} rows in DB for {run_date}.")


def export_csv(engine):
    """Export full factor_values table back to CSV."""
    print(f"\nExporting updated factor_values to {CSV_OUT} ...")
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
    for run_date in REBALANCE_DATES:
        process_date(engine, run_date)
    export_csv(engine)
    print("\nAll done.")


if __name__ == "__main__":
    main()
