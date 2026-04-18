"""Step 13 — Pull historical fundamentals from WRDS/Compustat.

Pulls annual fundamental data for fiscal years 2019–2024 for all US companies
in our universe, then uses Compustat Global for European companies.

Data pulled:
  - ceq    → Common/shareholders equity (for Book-to-Price)
  - epspx  → EPS diluted (for Earnings Yield)
  - oancf  → Operating cash flow (for Cash Flow Yield)
  - dvt    → Total dividends (for Dividend Yield)
  - gp     → Gross profit (for GPA)
  - at     → Total assets (for GPA, ROA, WCA)
  - ni     → Net income (for ROA)
  - wcap   → Working capital (for WCA)
  - dltt   → Long-term debt (for LTDE)
  - seq    → Stockholders equity (for LTDE)
  - csho   → Common shares outstanding
  - prcc_f → Fiscal year end price (for market cap)
  - sich   → SIC code (for filtering)

Process:
  1. Pull US companies from comp.funda (North America)
  2. Pull European companies from comp.g_funda (Global)
  3. Match to our universe by ticker
  4. Compute all 8 factor metrics for each fiscal year
  5. Insert/update into factor_values for Dec 31 rebalance dates
     (2019-12-31, 2020-12-31, 2021-12-31, 2022-12-31)
  6. Export updated factor_values CSV

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step13_wrds_pull.py
"""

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
STATIC  = BASE / "static"

# Fiscal years to pull (we'll map to Dec 31 rebalance dates)
# Going back to 2015 gives us a 10-year backtest covering:
#   2018 correction, 2020 COVID crash, 2022 bear market, 2023-25 bull market
FISCAL_YEARS = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]

# Factor weights — 3-factor model: Value 40% + Quality 40% + Momentum 20%
W_VALUE    = 0.40
W_QUALITY  = 0.40
W_MOMENTUM = 0.20

WINSOR_LO = 0.05
WINSOR_HI = 0.95
SMALL_SECTOR_MIN = 5


# ── DB helpers ────────────────────────────────────────────────────────────────
def local_engine():
    return create_engine(
        f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
        f"@{PG['host']}:{PG['port']}/{PG['database']}"
    )


def load_universe(eng) -> pd.DataFrame:
    with eng.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(symbol) as symbol, security, gics_sector, country
            FROM systematic_equity.company_static
        """), conn)
    return df


# ── WRDS pull — US companies ──────────────────────────────────────────────────
def pull_us_fundamentals(db: wrds.Connection, tickers: list) -> pd.DataFrame:
    """Pull from comp.funda (Compustat North America)."""
    ticker_list = "', '".join(tickers)
    print(f"  Pulling US fundamentals from comp.funda...")

    df = db.raw_sql(f"""
        SELECT
            tic         AS symbol,
            fyear,
            datadate    AS fiscal_date,
            ceq         AS book_equity,
            epspx       AS eps,
            oancf       AS operating_cf,
            dvt         AS dividends,
            gp          AS gross_profit,
            at          AS total_assets,
            ni          AS net_income,
            wcap        AS working_capital,
            dltt        AS lt_debt,
            seq         AS stockholders_equity,
            csho        AS shares_outstanding,
            prcc_f      AS fiscal_price,
            sale        AS revenue,
            sich        AS sic_code
        FROM comp.funda
        WHERE tic IN ('{ticker_list}')
          AND fyear BETWEEN 2015 AND 2024
          AND indfmt = 'INDL'
          AND datafmt = 'STD'
          AND popsrc = 'D'
          AND consol = 'C'
          AND at > 0
        ORDER BY tic, fyear
    """, date_cols=['fiscal_date'])

    print(f"  Retrieved {len(df)} US fundamental rows")
    return df


# ── Year-end price fetch from yfinance (for European stocks) ─────────────────
def fetch_yearend_prices(symbols: list, years: list) -> pd.DataFrame:
    """Download Dec 31 closing prices from yfinance for a list of symbols.

    Returns a DataFrame with columns: symbol, fyear, fiscal_price.
    Price is in local currency (GBP for .L, EUR for .PA/.DE etc.).
    """
    records = []
    print(f"  Fetching year-end prices from yfinance for {len(symbols)} symbols...")

    # Download all symbols in one batch for the full date range
    start = f"{min(years) - 1}-12-01"
    end   = f"{max(years)}-12-31"

    try:
        raw = yf.download(symbols, start=start, end=end,
                          auto_adjust=True, progress=False)
        close = raw['Close'] if 'Close' in raw else raw
    except Exception as e:
        print(f"  yfinance batch download failed ({e}), falling back to individual...")
        close = pd.DataFrame()

    if close.empty:
        # Fallback: download one by one
        for sym in symbols:
            try:
                df = yf.download(sym, start=start, end=end,
                                 auto_adjust=True, progress=False)
                if not df.empty:
                    close[sym] = df['Close']
            except Exception:
                pass

    if hasattr(close.index, 'tz') and close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    close.index = pd.to_datetime(close.index)

    # For each year, find the last trading day on or before Dec 31
    for yr in years:
        dec31 = pd.Timestamp(f"{yr}-12-31")
        window = close[close.index <= dec31].tail(5)  # last 5 trading days
        if window.empty:
            continue
        last_row = window.iloc[-1]
        for sym in symbols:
            if isinstance(last_row, pd.Series):
                price = last_row.get(sym, np.nan)
            else:
                price = last_row if len(symbols) == 1 else np.nan
            if pd.notna(price) and price > 0:
                records.append({'symbol': sym, 'fyear': yr, 'fiscal_price': float(price)})

    result = pd.DataFrame(records)
    print(f"  Got {len(result)} price observations")
    return result


# ── WRDS pull — European/Canadian companies ───────────────────────────────────
def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation and common suffixes for fuzzy name matching."""
    import re
    name = str(name).lower()
    # Remove common legal suffixes
    for suffix in [' plc', ' sa', ' se', ' ag', ' nv', ' spa', ' sa/nv',
                   ' group', ' holdings', ' holding', ' ltd', ' limited',
                   ' inc', ' corp', ' co', '-reg', '-br', ' pte',
                   ' bank', ' banking', ' financial', ' insurance']:
        name = name.replace(suffix, '')
    name = re.sub(r'[^a-z0-9 ]', ' ', name)  # keep letters, digits, spaces
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def _build_name_index(universe_df: pd.DataFrame) -> dict:
    """Build normalised-name → original-symbol lookup for non-US companies."""
    mapping = {}
    for _, row in universe_df.iterrows():
        norm = _normalize_name(row['security'])
        mapping[norm] = row['symbol']
        # Also index first significant word (for partial matches)
        words = norm.split()
        if words:
            mapping[words[0]] = row['symbol']
    return mapping


def match_name_to_symbol(conm: str, name_index: dict) -> str | None:
    """Try to match a Compustat company name to a symbol in our universe."""
    norm = _normalize_name(conm)
    # Exact match
    if norm in name_index:
        return name_index[norm]
    # First-word match (catches "LVMH" → "louis vuitton moet hennessy")
    words = norm.split()
    if words and words[0] in name_index:
        return name_index[words[0]]
    return None


def pull_global_fundamentals(db: wrds.Connection, universe_df: pd.DataFrame) -> pd.DataFrame:
    """Pull from comp.g_funda (Compustat Global).

    Compustat Global has NO ticker column for European stocks.
    Strategy: pull all companies from target countries, then match by company name.

    Args:
        universe_df: DataFrame with columns ['symbol', 'security', 'country']
                     for non-US companies only.
    """
    print(f"  Pulling Global fundamentals from comp.g_funda...")

    # Map our country codes (2-letter from tickers) to Compustat 3-letter
    # We use the ticker suffix as a proxy: .L→GBR, .PA→FRA, .DE→DEU, etc.
    suffix_to_loc = {
        'L': 'GBR', 'PA': 'FRA', 'DE': 'DEU', 'MC': 'ESP',
        'MI': 'ITA', 'S': 'CHE', 'TO': 'CAN', 'AS': 'NLD',
    }
    # Collect unique loc codes from our universe
    target_locs = set()
    for sym in universe_df['symbol']:
        parts = sym.split('.')
        if len(parts) > 1:
            suffix = parts[-1]
            loc = suffix_to_loc.get(suffix)
            if loc:
                target_locs.add(loc)
        else:
            # Canadian/other without dot suffix — use country column
            pass

    # Also add from the country column
    country_col_map = {'CA': 'CAN', 'GB': 'GBR', 'DE': 'DEU', 'FR': 'FRA',
                       'ES': 'ESP', 'IT': 'ITA', 'CH': 'CHE'}
    for c in universe_df.get('country', pd.Series([])).dropna().unique():
        if c in country_col_map:
            target_locs.add(country_col_map[c])

    if not target_locs:
        print("  No target country codes found — skipping global pull")
        return pd.DataFrame()

    loc_list = "', '".join(sorted(target_locs))
    print(f"  Target countries: {sorted(target_locs)}")

    # Note: comp.g_funda column differences vs comp.funda (North America):
    #   epspx   → epsexcon  (EPS excl. extraordinary items, consolidated)
    #   csho    → cshoi     (common shares outstanding, issue level)
    #   ni      → ninc      (net income, consolidated)
    #   gp      → opprft    (operating profit — closest available proxy)
    #   prcc_f  → not available; prices pulled separately from yfinance
    df = db.raw_sql(f"""
        SELECT
            f.gvkey,
            c.conm,
            c.loc,
            f.fyear,
            f.datadate    AS fiscal_date,
            f.ceq         AS book_equity,
            f.epsexcon    AS eps,
            f.oancf       AS operating_cf,
            f.dvt         AS dividends,
            f.opprft      AS gross_profit,
            f.at          AS total_assets,
            f.ninc        AS net_income,
            f.wcap        AS working_capital,
            f.dltt        AS lt_debt,
            f.seq         AS stockholders_equity,
            f.cshoi       AS shares_outstanding,
            f.sale        AS revenue,
            f.curcd       AS currency,
            f.sich        AS sic_code
        FROM comp.g_funda f
        JOIN comp.g_company c ON f.gvkey = c.gvkey
        WHERE c.loc IN ('{loc_list}')
          AND f.fyear BETWEEN 2015 AND 2024
          AND f.indfmt IN ('INDL', 'FS')
          AND f.datafmt = 'HIST_STD'
          AND f.consol = 'C'
          AND f.at > 0
        ORDER BY c.conm, f.fyear
    """, date_cols=['fiscal_date'])

    print(f"  Retrieved {len(df)} raw Global rows for {df['gvkey'].nunique() if len(df) else 0} companies")

    if df.empty:
        return df

    # Match company names to our universe symbols
    name_index = _build_name_index(universe_df)
    df['symbol'] = df['conm'].apply(lambda n: match_name_to_symbol(n, name_index))

    matched = df[df['symbol'].notna()].copy()
    print(f"  Matched {matched['symbol'].nunique()} companies out of {len(universe_df)} in universe")

    # Show unmatched universe companies
    matched_symbols = set(matched['symbol'].dropna())
    unmatched_universe = [
        f"{row['symbol']} ({row['security']})"
        for _, row in universe_df.iterrows()
        if row['symbol'] not in matched_symbols
    ]
    if unmatched_universe:
        print(f"  Unmatched universe companies ({len(unmatched_universe)}): "
              f"{', '.join(unmatched_universe[:20])}")

    print(f"  Keeping {len(matched)} matched rows")
    return matched


# ── Compute raw factor metrics ────────────────────────────────────────────────
def compute_metrics(df: pd.DataFrame, price_col: str = 'fiscal_price') -> pd.DataFrame:
    """
    Compute the 8 raw factor metrics from fundamental data.
    Price col = fiscal year end price (used for B/P, E/Y etc.)
    """
    out = df.copy()

    price = out[price_col].replace(0, np.nan)
    shares = out['shares_outstanding'].replace(0, np.nan)
    assets = out['total_assets'].replace(0, np.nan)
    equity = out['stockholders_equity'].replace(0, np.nan)

    # Market cap
    out['market_cap'] = price * shares

    # Value metrics
    out['bp']  = out['book_equity'] / (price * shares)            # Book-to-Price
    out['ey']  = out['eps'] / price                               # Earnings Yield
    out['cfy'] = out['operating_cf'] / out['market_cap']          # Cash Flow Yield
    out['dy']  = out['dividends'] / (price * shares)              # Dividend Yield

    # Quality metrics
    out['gpa']  = out['gross_profit'] / assets                    # Gross Profitability
    out['roa']  = out['net_income']   / assets                    # Return on Assets
    out['wca']  = out['working_capital'] / assets                 # Working Capital ratio
    out['ltde'] = -(out['lt_debt'] / equity.replace(0, np.nan))  # Long-term D/E (negated)

    return out


# ── Z-scoring (same as pipeline) ──────────────────────────────────────────────
def zscore_factor(series: pd.Series, sectors: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index)
    lo = series.quantile(WINSOR_LO)
    hi = series.quantile(WINSOR_HI)
    winsorised = series.clip(lo, hi)

    for sector in sectors.dropna().unique():
        mask = sectors == sector
        vals = winsorised[mask].dropna()
        if len(vals) < SMALL_SECTOR_MIN:
            all_vals = winsorised.dropna()
            ranked = all_vals.rank(pct=True).clip(0.001, 0.999)
            out[all_vals.index] = norm.ppf(ranked)
        else:
            ranked = vals.rank(pct=True).clip(0.001, 0.999)
            out[vals.index] = norm.ppf(ranked)
    return out


def compute_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute value_score and quality_score via sector-neutral z-scoring."""
    df = df.copy()

    value_metrics  = ['bp', 'ey', 'cfy', 'dy']
    quality_metrics = ['gpa', 'roa', 'wca', 'ltde']

    # Z-score each metric
    for m in value_metrics + quality_metrics:
        col = df[m].replace([np.inf, -np.inf], np.nan)
        df[f'z_{m}'] = zscore_factor(col, df['gics_sector'])

    # Average z-scores within each factor group
    df['value_score']   = df[[f'z_{m}' for m in value_metrics]].mean(axis=1)
    df['quality_score'] = df[[f'z_{m}' for m in quality_metrics]].mean(axis=1)

    # Normalise to [0,1]
    for col in ['value_score', 'quality_score']:
        mn, mx = df[col].min(), df[col].max()
        if mx > mn:
            df[col] = (df[col] - mn) / (mx - mn)

    return df


# ── Write to DB ───────────────────────────────────────────────────────────────
def upsert_to_db(eng, scored_df: pd.DataFrame, period_date: str):
    """Upsert fundamental scores into factor_values for a given rebalance date."""
    updated = 0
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
                    bp            = EXCLUDED.bp,
                    ey            = EXCLUDED.ey,
                    cfy           = EXCLUDED.cfy,
                    dy            = EXCLUDED.dy,
                    gpa           = EXCLUDED.gpa,
                    roa           = EXCLUDED.roa,
                    wca           = EXCLUDED.wca,
                    ltde          = EXCLUDED.ltde,
                    z_bp          = EXCLUDED.z_bp,
                    z_ey          = EXCLUDED.z_ey,
                    z_cfy         = EXCLUDED.z_cfy,
                    z_dy          = EXCLUDED.z_dy,
                    z_gpa         = EXCLUDED.z_gpa,
                    z_roa         = EXCLUDED.z_roa,
                    z_wca         = EXCLUDED.z_wca,
                    z_ltde        = EXCLUDED.z_ltde,
                    value_score   = EXCLUDED.value_score,
                    quality_score = EXCLUDED.quality_score
            """), {
                "sym": row["symbol"], "d": period_date,
                "mc":  _safe(row, "market_cap"),
                "bv":  _safe(row, "book_equity"),
                "bp":  _safe(row, "bp"),   "ey":  _safe(row, "ey"),
                "cfy": _safe(row, "cfy"),  "dy":  _safe(row, "dy"),
                "gpa": _safe(row, "gpa"),  "roa": _safe(row, "roa"),
                "wca": _safe(row, "wca"),  "ltde": _safe(row, "ltde"),
                "zbp":  _safe(row, "z_bp"),  "zey":  _safe(row, "z_ey"),
                "zcfy": _safe(row, "z_cfy"), "zdy":  _safe(row, "z_dy"),
                "zgpa": _safe(row, "z_gpa"), "zroa": _safe(row, "z_roa"),
                "zwca": _safe(row, "z_wca"), "zltde": _safe(row, "z_ltde"),
                "vs": _safe(row, "value_score"),
                "qs": _safe(row, "quality_score"),
            })
            updated += 1
    return updated


def _safe(row, col):
    v = row.get(col)
    if v is None or v is pd.NA:
        return None
    try:
        f = float(v)
        return None if np.isnan(f) or np.isinf(f) else f
    except (TypeError, ValueError):
        return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    eng = local_engine()
    universe = load_universe(eng)

    us_tickers  = universe[universe['country'] == 'US']['symbol'].tolist()
    eu_universe = universe[universe['country'] != 'US'].copy()

    print(f"Universe: {len(us_tickers)} US + {len(eu_universe)} European/Canadian companies")

    # Connect to WRDS — read username from ~/.pgpass (non-interactive)
    print("\nConnecting to WRDS...")
    import os, re
    pgpass = os.path.expanduser("~/.pgpass")
    wrds_user = None
    if os.path.exists(pgpass):
        with open(pgpass) as f:
            for line in f:
                line = line.strip()
                if 'wrds' in line.lower():
                    parts = line.split(':')
                    if len(parts) >= 4:
                        wrds_user = parts[3]
                        break
    if not wrds_user:
        raise RuntimeError("WRDS username not found in ~/.pgpass. "
                           "Run: python -c \"import wrds; wrds.Connection()\" interactively first.")
    print(f"  Using WRDS username: {wrds_user}")
    db = wrds.Connection(wrds_username=wrds_user)

    # Pull data
    us_raw  = pull_us_fundamentals(db, us_tickers)
    eu_raw  = pull_global_fundamentals(db, eu_universe)
    db.close()
    print("WRDS connection closed.")

    # Fetch Dec 31 prices for European/Canadian stocks via yfinance
    # (comp.g_funda has no fiscal-year price column)
    if not eu_raw.empty:
        eu_prices = fetch_yearend_prices(
            eu_universe['symbol'].tolist(), FISCAL_YEARS
        )
        eu_raw = eu_raw.merge(eu_prices, on=['symbol', 'fyear'], how='left')

    # Combine
    all_raw = pd.concat([us_raw, eu_raw], ignore_index=True)

    # Merge with universe to get sector
    all_raw = all_raw.merge(
        universe[['symbol', 'gics_sector', 'country']],
        on='symbol', how='left'
    )

    print(f"\nTotal rows after merge: {len(all_raw)}")
    print(f"Fiscal years: {sorted(all_raw['fyear'].unique())}")
    print(f"Companies matched: {all_raw['symbol'].nunique()}")

    # ── Process each fiscal year → Dec 31 rebalance date ─────────────────────
    # Fiscal year 2021 → period_date 2021-12-31
    # Fiscal year 2022 → period_date 2022-12-31 etc.
    year_to_date = {yr: f"{yr}-12-31" for yr in FISCAL_YEARS}

    print(f"\n{'='*60}")
    print("PROCESSING BY FISCAL YEAR")
    print(f"{'='*60}")

    all_scored = []
    for fyear, period_date in year_to_date.items():
        yr_df = all_raw[all_raw['fyear'] == fyear].copy()

        if yr_df.empty:
            print(f"\n  {fyear} → {period_date}: no data")
            continue

        # Use most recent row per company (some have multiple entries per year)
        yr_df = yr_df.sort_values('fiscal_date').groupby('symbol').last().reset_index()

        # Exclude Financials (SIC 6000-6999) and Real Estate (SIC 6500-6552)
        # Also exclude loss-making (eps <= 0)
        yr_df['sic_code'] = pd.to_numeric(yr_df.get('sic_code', np.nan), errors='coerce')
        is_financial = (yr_df['sic_code'] >= 6000) & (yr_df['sic_code'] <= 6999)
        is_loss      = yr_df['eps'].fillna(-1) <= 0
        eligible = yr_df[~is_financial & ~is_loss].copy()

        print(f"\n  {fyear} → {period_date}: {len(yr_df)} total, "
              f"{len(eligible)} eligible after filtering")

        if len(eligible) < 10:
            print(f"    Too few companies — skipping.")
            continue

        # Compute raw metrics
        eligible = compute_metrics(eligible)

        # Compute z-scores and composite scores
        eligible = compute_scores(eligible)
        eligible['period_date'] = period_date

        # Write to DB
        n = upsert_to_db(eng, eligible, period_date)
        print(f"    DB upserted: {n} rows")

        all_scored.append(eligible)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    with eng.connect() as conn:
        summary = pd.read_sql(text("""
            SELECT period_date,
                   COUNT(*) as total,
                   COUNT(value_score) as has_value,
                   COUNT(quality_score) as has_quality,
                   COUNT(bp) as has_raw_metrics
            FROM systematic_equity.factor_values
            WHERE period_date <= '2024-12-31'
            GROUP BY period_date
            ORDER BY period_date
        """), conn)
    print(summary.to_string(index=False))

    print("\nDone. Raw fundamental metrics backfilled from WRDS/Compustat.")
    print("Next step: re-run step8 and step11 to recompute composite scores")
    print("with full universe for all historical dates.")


if __name__ == "__main__":
    main()
