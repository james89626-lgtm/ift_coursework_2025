"""Step 01 — Pull QUARTERLY fundamentals from WRDS/Compustat with TTM metrics.

Uses comp.fundq (US) and comp.g_fundq (Global) so that Value and Quality
scores refresh every quarter, not just at December annual reports.

TTM (Trailing Twelve Months) approach:
  Balance sheet items (assets, equity, debt, working capital):
    → Use the most recent quarter-end value directly (point-in-time)
  Flow items (EPS, net income, revenue, gross profit, dividends):
    → Sum the last 4 quarters = TTM

Reporting lag:
  45 days. For each rebalance date R, only use reports with
  datadate <= R - 45 days (i.e. publicly available at rebalance time).

  Example for March 31 rebalance:
    Cutoff = Feb 14. Use most recent quarter ending on or before Feb 14.
    → Typically the Q3 report (Sep 30, filed ~Nov).

Process:
  1. Pull all quarterly rows from comp.fundq for US tickers (2014-2025)
  2. Pull comp.g_fundq for European/Canadian companies; fetch prices via yfinance
  3. For each of the 40 rebalance dates:
       a. Apply 45-day lag to find each company's latest available quarter
       b. Compute TTM flow items (rolling sum of last 4 quarters)
       c. Compute 8 factor metrics, sector-neutral z-scores, value/quality scores
       d. Upsert into factor_values for that rebalance date
  4. After this step, ALL 40 rebalance dates have proper quarterly scores.
     step05 then adds momentum and computes composite + quintiles per date.

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step01_wrds_pull.py
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wrds
import yfinance as yf
from scipy.stats import norm
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres",
          password="postgres", database="fift")

BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"

REBALANCE_DATES = pd.date_range("2015-12-31", "2025-12-31", freq="QE").tolist()
REPORTING_LAG   = pd.Timedelta(days=45)

W_VALUE    = 0.40
W_QUALITY  = 0.40
W_MOMENTUM = 0.20

WINSOR_LO        = 0.05
WINSOR_HI        = 0.95
SMALL_SECTOR_MIN = 5


# ── DB ────────────────────────────────────────────────────────────────────────
def local_engine():
    return create_engine(
        f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
        f"@{PG['host']}:{PG['port']}/{PG['database']}"
    )


def load_universe(eng) -> pd.DataFrame:
    with eng.connect() as conn:
        return pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol, security, gics_sector, country
            FROM systematic_equity.company_static
        """), conn)


# ── WRDS pull — US quarterly ──────────────────────────────────────────────────
def pull_us_quarterly(db, tickers: list) -> pd.DataFrame:
    ticker_list = "', '".join(tickers)
    print("  Pulling US quarterly data from comp.fundq ...")
    df = db.raw_sql(f"""
        SELECT
            tic         AS symbol,
            datadate    AS quarter_end,
            fyearq      AS fyear,
            fqtr        AS fqtr,
            ceqq        AS book_equity,
            epspxq      AS eps_q,
            niq         AS ni_q,
            saleq       AS revenue_q,
            cogsq       AS cogs_q,
            dvpq        AS dps_q,
            atq         AS total_assets,
            wcapq       AS working_capital,
            dlttq       AS lt_debt,
            seqq        AS stockholders_equity,
            cshoq       AS shares,
            prccq       AS price
        FROM comp.fundq
        WHERE tic IN ('{ticker_list}')
          AND datadate BETWEEN '2013-01-01' AND '2025-12-31'
          AND indfmt = 'INDL'
          AND datafmt = 'STD'
          AND popsrc = 'D'
          AND consol = 'C'
          AND atq > 0
        ORDER BY tic, datadate
    """, date_cols=["quarter_end"])
    print(f"  Got {len(df):,} US rows for {df['symbol'].nunique()} companies")
    return df


# ── WRDS pull — Global quarterly ─────────────────────────────────────────────
def pull_global_quarterly(db, universe_df: pd.DataFrame) -> pd.DataFrame:
    print("  Pulling Global quarterly data from comp.g_fundq ...")
    suffix_to_loc = {
        "L": "GBR", "PA": "FRA", "DE": "DEU", "MC": "ESP",
        "MI": "ITA", "S": "CHE", "TO": "CAN", "AS": "NLD",
    }
    target_locs = set()
    for sym in universe_df["symbol"]:
        parts = sym.split(".")
        if len(parts) > 1:
            loc = suffix_to_loc.get(parts[-1])
            if loc:
                target_locs.add(loc)

    country_map = {"CA": "CAN", "GB": "GBR", "DE": "DEU", "FR": "FRA",
                   "ES": "ESP", "IT": "ITA", "CH": "CHE"}
    for c in universe_df.get("country", pd.Series([])).dropna().unique():
        if c in country_map:
            target_locs.add(country_map[c])

    if not target_locs:
        print("  No target countries — skipping global pull")
        return pd.DataFrame()

    loc_list = "', '".join(sorted(target_locs))
    print(f"  Target countries: {sorted(target_locs)}")

    df = db.raw_sql(f"""
        SELECT
            f.gvkey,
            c.conm,
            c.loc,
            f.datadate        AS quarter_end,
            f.fyearq          AS fyear,
            f.fqtr            AS fqtr,
            f.ceqq            AS book_equity,
            f.ibq             AS eps_q,
            f.ibq             AS ni_q,
            f.saleq           AS revenue_q,
            f.cogsq           AS cogs_q,
            f.dvtq            AS dps_q,
            f.gpq             AS gross_profit_q,
            f.atq             AS total_assets,
            (f.actq - f.lctq) AS working_capital,
            f.dlttq           AS lt_debt,
            f.seqq            AS stockholders_equity,
            CASE WHEN f.prcq > 0 THEN f.capsq / f.prcq ELSE NULL END AS shares,
            f.prcq            AS price
        FROM comp.g_fundq f
        JOIN comp.g_company c ON f.gvkey = c.gvkey
        WHERE c.loc IN ('{loc_list}')
          AND f.datadate BETWEEN '2013-01-01' AND '2025-12-31'
          AND f.indfmt IN ('INDL', 'FS')
          AND f.datafmt = 'HIST_STD'
          AND f.consol = 'C'
          AND f.atq > 0
        ORDER BY c.conm, f.datadate
    """, date_cols=["quarter_end"])

    print(f"  Got {len(df):,} Global rows")
    if df.empty:
        return df

    name_index = _build_name_index(universe_df)
    df["symbol"] = df["conm"].apply(lambda n: _match_name(n, name_index))
    matched = df[df["symbol"].notna()].copy()
    print(f"  Matched {matched['symbol'].nunique()} companies")
    return matched


def _norm_name(name: str) -> str:
    import re
    name = str(name).lower()
    for s in [" plc", " sa", " se", " ag", " nv", " spa", " group",
              " holdings", " holding", " ltd", " limited", " inc",
              " corp", " co", "-reg", " pte", " bank", " financial"]:
        name = name.replace(s, "")
    name = re.sub(r"[^a-z0-9 ]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def _build_name_index(universe_df: pd.DataFrame) -> dict:
    mapping = {}
    for _, row in universe_df.iterrows():
        n = _norm_name(row["security"])
        mapping[n] = row["symbol"]
        words = n.split()
        if words:
            mapping[words[0]] = row["symbol"]
    return mapping


def _match_name(conm, name_index):
    n = _norm_name(conm)
    if n in name_index:
        return name_index[n]
    words = n.split()
    if words and words[0] in name_index:
        return name_index[words[0]]
    return None


# ── Quarter-end prices for European stocks ────────────────────────────────────
def fetch_eu_prices(symbols: list, dates: list) -> pd.DataFrame:
    print(f"  Fetching quarter-end prices for {len(symbols)} EU/CA symbols...")
    start = (min(dates) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end   = max(dates).strftime("%Y-%m-%d")
    try:
        raw   = yf.download(symbols, start=start, end=end,
                            auto_adjust=True, progress=False)
        close = raw["Close"] if "Close" in raw else raw
    except Exception as e:
        print(f"  yfinance failed: {e}")
        return pd.DataFrame(columns=["symbol", "quarter_end", "price"])

    if hasattr(close.index, "tz") and close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    close.index = pd.to_datetime(close.index)

    records = []
    for d in dates:
        window = close[close.index <= d].tail(5)
        if window.empty:
            continue
        row = window.iloc[-1]
        for sym in symbols:
            price = row.get(sym, np.nan) if isinstance(row, pd.Series) else np.nan
            if pd.notna(price) and price > 0:
                records.append({"symbol": sym, "quarter_end": d, "price": float(price)})

    result = pd.DataFrame(records)
    print(f"  Got {len(result)} price observations")
    return result


# ── TTM rolling sum ───────────────────────────────────────────────────────────
def compute_ttm(df: pd.DataFrame) -> pd.DataFrame:
    """Sum last 4 quarters of flow items per company (TTM)."""
    df = df.sort_values(["symbol", "quarter_end"]).copy()
    for col in ["eps_q", "ni_q", "revenue_q", "cogs_q", "dps_q"]:
        ttm = col.replace("_q", "_ttm")
        df[ttm] = (df.groupby("symbol")[col]
                     .transform(lambda s: s.rolling(4, min_periods=2).sum()))
    return df


# ── Factor metrics ────────────────────────────────────────────────────────────
def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out    = df.copy()
    price  = out["price"].replace(0, np.nan)
    shares = out["shares"].replace(0, np.nan)
    assets = out["total_assets"].replace(0, np.nan)
    equity = out["stockholders_equity"].replace(0, np.nan)

    mktcap = price * shares
    out["market_cap"] = mktcap

    gp_ttm = (out["revenue_ttm"] - out["cogs_ttm"]).where(
        out["revenue_ttm"].notna() & out["cogs_ttm"].notna()
    )

    # Value
    out["bp"]  = out["book_equity"] / mktcap.replace(0, np.nan)
    out["ey"]  = out["eps_ttm"]     / price
    out["cfy"] = out["ni_ttm"]      / mktcap.replace(0, np.nan)
    out["dy"]  = (out["dps_ttm"] * shares) / mktcap.replace(0, np.nan)

    # Quality
    out["gpa"]  = gp_ttm / assets
    out["roa"]  = out["ni_ttm"] / assets
    out["wca"]  = out["working_capital"] / assets
    out["ltde"] = -(out["lt_debt"] / equity.replace(0, np.nan))

    return out


# ── Z-scoring ─────────────────────────────────────────────────────────────────
def zscore_factor(series: pd.Series, sectors: pd.Series) -> pd.Series:
    out  = pd.Series(np.nan, index=series.index)
    lo   = series.quantile(WINSOR_LO)
    hi   = series.quantile(WINSOR_HI)
    wins = series.clip(lo, hi)
    for sector in sectors.dropna().unique():
        mask = sectors == sector
        vals = wins[mask].dropna()
        pool = wins.dropna() if len(vals) < SMALL_SECTOR_MIN else vals
        ranked = pool.rank(pct=True).clip(0.001, 0.999)
        out[pool.index] = norm.ppf(ranked)
    return out


def compute_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    value_m   = ["bp", "ey", "cfy", "dy"]
    quality_m = ["gpa", "roa", "wca", "ltde"]
    for m in value_m + quality_m:
        col = df[m].replace([np.inf, -np.inf], np.nan)
        df[f"z_{m}"] = zscore_factor(col, df["gics_sector"])
    df["value_score"]   = df[[f"z_{m}" for m in value_m]].mean(axis=1)
    df["quality_score"] = df[[f"z_{m}" for m in quality_m]].mean(axis=1)
    for col in ["value_score", "quality_score"]:
        mn, mx = df[col].min(), df[col].max()
        if mx > mn:
            df[col] = (df[col] - mn) / (mx - mn)
    return df


# ── Upsert to DB ──────────────────────────────────────────────────────────────
def _safe(row, col):
    v = row.get(col)
    if v is None or v is pd.NA:
        return None
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def upsert_to_db(eng, scored_df: pd.DataFrame, period_date: str) -> int:
    n = 0
    with eng.begin() as conn:
        for _, row in scored_df.iterrows():
            conn.execute(text("""
                INSERT INTO systematic_equity.factor_values
                    (symbol, period_date, market_cap, book_value,
                     bp, ey, cfy, dy, gpa, roa, wca, ltde,
                     z_bp, z_ey, z_cfy, z_dy, z_gpa, z_roa, z_wca, z_ltde,
                     value_score, quality_score)
                VALUES
                    (:sym, :d, :mc, :bv,
                     :bp, :ey, :cfy, :dy, :gpa, :roa, :wca, :ltde,
                     :zbp, :zey, :zcfy, :zdy, :zgpa, :zroa, :zwca, :zltde,
                     :vs, :qs)
                ON CONFLICT (symbol, period_date) DO UPDATE SET
                    market_cap    = EXCLUDED.market_cap,
                    book_value    = EXCLUDED.book_value,
                    bp = EXCLUDED.bp, ey = EXCLUDED.ey,
                    cfy = EXCLUDED.cfy, dy = EXCLUDED.dy,
                    gpa = EXCLUDED.gpa, roa = EXCLUDED.roa,
                    wca = EXCLUDED.wca, ltde = EXCLUDED.ltde,
                    z_bp = EXCLUDED.z_bp, z_ey = EXCLUDED.z_ey,
                    z_cfy = EXCLUDED.z_cfy, z_dy = EXCLUDED.z_dy,
                    z_gpa = EXCLUDED.z_gpa, z_roa = EXCLUDED.z_roa,
                    z_wca = EXCLUDED.z_wca, z_ltde = EXCLUDED.z_ltde,
                    value_score   = EXCLUDED.value_score,
                    quality_score = EXCLUDED.quality_score
            """), {
                "sym": row["symbol"], "d": period_date,
                "mc": _safe(row, "market_cap"), "bv": _safe(row, "book_equity"),
                "bp": _safe(row, "bp"),   "ey": _safe(row, "ey"),
                "cfy": _safe(row, "cfy"), "dy": _safe(row, "dy"),
                "gpa": _safe(row, "gpa"), "roa": _safe(row, "roa"),
                "wca": _safe(row, "wca"), "ltde": _safe(row, "ltde"),
                "zbp": _safe(row, "z_bp"),   "zey": _safe(row, "z_ey"),
                "zcfy": _safe(row, "z_cfy"), "zdy": _safe(row, "z_dy"),
                "zgpa": _safe(row, "z_gpa"), "zroa": _safe(row, "z_roa"),
                "zwca": _safe(row, "z_wca"), "zltde": _safe(row, "z_ltde"),
                "vs": _safe(row, "value_score"),
                "qs": _safe(row, "quality_score"),
            })
            n += 1
    return n


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    eng      = local_engine()
    universe = load_universe(eng)
    us_ticks = universe[universe["country"] == "US"]["symbol"].tolist()
    eu_univ  = universe[universe["country"] != "US"].copy()
    print(f"Universe: {len(us_ticks)} US + {len(eu_univ)} non-US")

    # WRDS connection — reads credentials from ~/.pgpass
    print("\nConnecting to WRDS...")
    pgpass    = os.path.expanduser("~/.pgpass")
    wrds_user = None
    if os.path.exists(pgpass):
        with open(pgpass) as f:
            for line in f:
                line = line.strip()
                if "wrds" in line.lower():
                    parts = line.split(":")
                    if len(parts) >= 4:
                        wrds_user = parts[3]
                        break
    if not wrds_user:
        raise RuntimeError("WRDS username not found in ~/.pgpass")
    print(f"  Username: {wrds_user}")
    db = wrds.Connection(wrds_username=wrds_user)

    us_raw = pull_us_quarterly(db, us_ticks)
    eu_raw = pull_global_quarterly(db, eu_univ)
    db.close()
    print("WRDS connection closed.")

    # Prices for European stocks (comp.g_fundq has no price column)
    if not eu_raw.empty:
        all_qdates = sorted(eu_raw["quarter_end"].dropna().unique())
        eu_prices  = fetch_eu_prices(eu_univ["symbol"].tolist(), all_qdates)
        if not eu_prices.empty:
            eu_raw = eu_raw.merge(eu_prices, on=["symbol", "quarter_end"], how="left")
        else:
            eu_raw["price"] = np.nan

    # Combine and add sector
    all_raw = pd.concat([us_raw, eu_raw], ignore_index=True)
    all_raw = all_raw.merge(
        universe[["symbol", "gics_sector", "country"]], on="symbol", how="left"
    )
    all_raw["quarter_end"] = pd.to_datetime(all_raw["quarter_end"])
    print(f"\nTotal rows: {len(all_raw):,} | Companies: {all_raw['symbol'].nunique()}")

    # Compute TTM
    print("Computing TTM flow metrics (rolling 4-quarter sums) ...")
    all_raw = compute_ttm(all_raw)

    print(f"\n{'='*65}")
    print(f"PROCESSING ALL 40 REBALANCE DATES  (45-day reporting lag)")
    print(f"{'='*65}")

    for rebal_date in REBALANCE_DATES:
        period_str = rebal_date.strftime("%Y-%m-%d")
        cutoff     = rebal_date - REPORTING_LAG

        # Most recent available quarterly report per company
        available = all_raw[all_raw["quarter_end"] <= cutoff].copy()
        if available.empty:
            print(f"  {period_str}: no data")
            continue

        latest = (available
                  .sort_values("quarter_end")
                  .groupby("symbol")
                  .last()
                  .reset_index())

        # Staleness check: warn if report is more than 12 months old
        latest["data_age_days"] = (rebal_date - latest["quarter_end"]).dt.days
        stale = (latest["data_age_days"] > 365).sum()
        if stale:
            print(f"  {period_str}: {stale} companies using data >12 months old")

        # Filter: exclude Financials sector and loss-makers
        is_fin  = latest["gics_sector"].isin(["Financials", "Real Estate"])
        is_loss = latest["eps_q"].fillna(-1) <= 0
        eligible = latest[~is_fin & ~is_loss].copy()

        print(f"  {period_str}: {len(latest)} available, {len(eligible)} eligible "
              f"(cutoff {cutoff.date()})")

        if len(eligible) < 10:
            print(f"    Too few — skipping.")
            continue

        eligible = compute_metrics(eligible)
        eligible = compute_scores(eligible)

        n = upsert_to_db(eng, eligible, period_str)
        print(f"    Upserted {n} rows")

    # Summary
    print(f"\n{'='*65}")
    print("SUMMARY — quarterly value/quality score coverage")
    print(f"{'='*65}")
    with eng.connect() as conn:
        summary = pd.read_sql(text("""
            SELECT period_date,
                   COUNT(*) AS total,
                   COUNT(value_score) AS has_value,
                   COUNT(quality_score) AS has_quality
            FROM systematic_equity.factor_values
            WHERE period_date <= '2025-12-31'
            GROUP BY period_date
            ORDER BY period_date
        """), conn)
    print(summary.to_string(index=False))
    print("\nDone. Run step05 to add momentum and compute composite scores.")


if __name__ == "__main__":
    main()
