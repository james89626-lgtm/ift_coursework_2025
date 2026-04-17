"""Compute the composite Value + Quality + Low Volatility factor score.

Factor methodology (Amundi + JPM approach):

    Eligibility (Step 2):
        - EPS > 0: loss-making firms excluded
        - GICS sectors Financials and Real Estate excluded

    Value component - JPM weights (Step 3-5):
        B/P 15%  E/Y 35%  CF/Y 35%  DY 15%

    Quality component - Amundi weights (Step 3-5):
        GPA 33%  WCA 17%  LTDE 33%  ROA 17%

    Low Volatility component (Step 3-5):
        low_vol = −(annualised_vol) where annualised_vol = σ(daily returns) × √252
        Negated so that low actual volatility → high metric value → high z-score.
        Single metric — dimension z-score equals its sector-neutral z-score re-ranked.

    Per-metric scoring - sector-neutral (Step 4):
        1. Winsorise at 5th/95th percentile within each GICS sector group
        2. Percentile rank 0-1 within sector via rank / (N+1)
        3. Inverse-normal z-score  Z = norm.ppf(p)
        Sectors with fewer than 5 eligible firms are pooled.
        Firms missing a metric are excluded from that metric scoring but
        still scored on remaining metrics.

    Dimension scores (Step 5):
        Weighted sum of per-metric z-scores with weight renormalisation for
        any missing metrics -> re-rank across full universe -> dimension z-score.

    Composite (Step 6):
        40% Value_Z + 40% Quality_Z + 20% LowVol_Z
        (renormalise if one or more dimensions missing)
        -> re-rank across full universe -> composite z-score
        -> composite_percentile = rank / N
        -> quintile: Q1 = top 20% (best), Q5 = bottom 20% (worst)
"""

import logging

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)

_EXCLUDED_SECTORS = frozenset({"Financials", "Real Estate"})
_SMALL_SECTOR_MIN = 5
_WINSOR_LOW = 0.05
_WINSOR_HIGH = 0.95

_VALUE_WEIGHTS = {"bp": 0.15, "ey": 0.35, "cfy": 0.35, "dy": 0.15}
_QUALITY_WEIGHTS = {"gpa": 0.33, "wca": 0.17, "ltde": 0.33, "roa": 0.17}
_LOW_VOL_WEIGHTS = {"low_vol": 1.0}

# Composite dimension weights: 40% Value + 40% Quality + 20% Low Volatility
_COMPOSITE_WEIGHTS = {"value_score": 0.40, "quality_score": 0.40, "low_vol_score": 0.20}

# Minimum trading days required to compute a reliable volatility estimate
_MIN_VOL_DAYS = 20


# ---------------------------------------------------------------------------
# Step 2 - Eligibility filter
# ---------------------------------------------------------------------------

def apply_eligibility_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Remove ineligible firms: EPS <= 0 or GICS Financials / Real Estate.

    Args:
        df: Input DataFrame with net_income_ttm, shares_outstanding, gics_sector.

    Returns:
        Filtered DataFrame with index reset.
    """
    eps = df["net_income_ttm"] / df["shares_outstanding"]
    eps_ok = eps > 0
    sector_ok = ~df["gics_sector"].isin(_EXCLUDED_SECTORS)
    mask = eps_ok & sector_ok
    logger.info(
        f"Eligibility filter removed {(~mask).sum()} of {len(df)} companies "
        f"({(~eps_ok).sum()} EPS <= 0, {(~sector_ok).sum()} excluded sector)."
    )
    return df[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3 - Raw metric computation
# ---------------------------------------------------------------------------

def compute_raw_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 8 raw factor metrics and market_cap.

    Value metrics:
        bp   = book_value / closing_price          exclude if book_value <= 0
        ey   = eps / closing_price                 exclude if eps <= 0
        cfy  = free_cash_flow / market_cap         exclude if FCF null or mktcap <= 0
        dy   = annual_dividend_rate / price        0.0 for non-payers

    Quality metrics:
        gpa  = gross_margin x roa / profit_margin  fallback: gross_margin
               simplifies to gross_profit / total_assets (Novy-Marx 2013)
        wca  = current_assets / current_liabilities  exclude if current_liab <= 0
        ltde = -(total_debt / book_value)           exclude if book_value <= 0
        roa  = net_income_ttm / total_assets        exclude if total_assets <= 0

    Args:
        df: DataFrame from data_loader.load_factor_inputs().

    Returns:
        DataFrame with market_cap, bp, ey, cfy, dy, gpa, wca, ltde, roa added.
    """
    df = df.copy()

    # London-listed stocks (suffix .L) quote in pence (GBX); convert to GBP
    # so price-based metrics are consistent with financials reported in GBP.
    is_london = df["symbol"].str.strip().str.endswith(".L")
    price = df["closing_price"].where(~is_london, df["closing_price"] / 100)

    shares = df["shares_outstanding"]
    net_income = df["net_income_ttm"]
    total_assets = df["total_assets"]
    book_value = df["book_value"]
    revenue = df["revenue"]
    gross_profit = df["gross_profit"]

    market_cap = price * shares
    df["market_cap"] = market_cap

    df["bp"] = np.where(book_value > 0, book_value / price, np.nan)

    eps = net_income / shares
    df["ey"] = np.where(eps > 0, eps / price, np.nan)

    df["cfy"] = np.where(
        df["free_cash_flow"].notna() & (market_cap > 0),
        df["free_cash_flow"] / market_cap,
        np.nan,
    )

    df["dy"] = np.where(price > 0, df["annual_dividend_rate"].fillna(0.0) / price, np.nan)

    valid_rev = revenue.notna() & (revenue > 0)
    valid_assets = total_assets.notna() & (total_assets > 0)

    gross_margin = pd.Series(
        np.where(valid_rev, gross_profit / revenue, np.nan), index=df.index
    )
    roa_arr = pd.Series(
        np.where(valid_assets, net_income / total_assets, np.nan), index=df.index
    )
    profit_margin = pd.Series(
        np.where(valid_rev, net_income / revenue, np.nan), index=df.index
    )

    # GPA = gross_margin x roa / profit_margin; fallback to gross_margin when
    # profit_margin is 0 or NaN to avoid division by zero
    pm_valid = profit_margin.notna() & (profit_margin != 0)
    df["gpa"] = np.where(
        pm_valid & gross_margin.notna() & roa_arr.notna(),
        gross_margin * roa_arr / profit_margin,
        gross_margin,
    )

    df["wca"] = np.where(
        df["current_liabilities"].notna() & (df["current_liabilities"] > 0),
        df["current_assets"] / df["current_liabilities"],
        np.nan,
    )

    df["ltde"] = np.where(book_value > 0, -(df["total_debt"] / book_value), np.nan)
    df["roa"] = np.where(valid_assets, net_income / total_assets, np.nan)

    return df


# ---------------------------------------------------------------------------
# Step 3b - Low Volatility metric from price history
# ---------------------------------------------------------------------------

def compute_low_vol_metric(df: pd.DataFrame, prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute annualised volatility from daily returns and negate it.

    low_vol = −(σ(daily returns) × √252)

    Negating ensures that a firm with low realised volatility gets a high
    (positive) metric value and therefore a high z-score (low vol = desirable).

    London-listed stocks (.L suffix) are quoted in pence; prices are divided
    by 100 before computing returns so the scale matches GBP financials.
    This does not affect return calculations but ensures consistency.

    Args:
        df: DataFrame of eligible companies (after apply_eligibility_filter).
        prices_df: DataFrame with columns symbol, price_date, closing_price
                   covering the lookback window (typically 1 year of daily data).

    Returns:
        df with low_vol column added (NaN for symbols with < _MIN_VOL_DAYS rows).
    """
    if prices_df is None or prices_df.empty:
        df = df.copy()
        df["low_vol"] = np.nan
        return df

    df = df.copy()

    vol_map: dict = {}
    for symbol in df["symbol"]:
        px = prices_df.loc[prices_df["symbol"] == symbol, "closing_price"].values.astype(float)
        if len(px) < _MIN_VOL_DAYS:
            vol_map[symbol] = np.nan
            continue
        if str(symbol).strip().endswith(".L"):
            px = px / 100.0
        returns = np.diff(px) / px[:-1]
        if len(returns) < 2:
            vol_map[symbol] = np.nan
            continue
        annualised_vol = float(np.std(returns, ddof=1)) * np.sqrt(252)
        vol_map[symbol] = -annualised_vol  # negate: lower vol → higher score

    df["low_vol"] = df["symbol"].map(vol_map)
    logger.info(
        f"Low Volatility: {df['low_vol'].notna().sum()} of {len(df)} companies "
        f"have sufficient price history (>= {_MIN_VOL_DAYS} days)."
    )
    return df


# ---------------------------------------------------------------------------
# Step 4 - Sector-neutral 3-step scoring
# ---------------------------------------------------------------------------

def _assign_groups(df: pd.DataFrame) -> pd.Series:
    """Pool small sectors (< _SMALL_SECTOR_MIN firms) into '__pooled__'."""
    counts = df["gics_sector"].value_counts()
    small = counts[counts < _SMALL_SECTOR_MIN].index
    groups = df["gics_sector"].copy()
    groups[groups.isin(small)] = "__pooled__"
    return groups


def _winsorise(series: pd.Series) -> pd.Series:
    """Clip values at the 5th and 95th percentiles within the group."""
    valid = series.dropna()
    if len(valid) < 2:
        return series
    lo, hi = valid.quantile([_WINSOR_LOW, _WINSOR_HIGH])
    return series.clip(lower=lo, upper=hi)


def _to_zscore(series: pd.Series) -> pd.Series:
    """Convert values to inverse-normal z-scores via percentile rank.

    Uses rank / (N+1) so percentiles never reach exactly 0 or 1,
    avoiding +/-inf from norm.ppf.
    """
    valid_mask = series.notna()
    n = valid_mask.sum()
    if n < 2:
        return pd.Series(np.nan, index=series.index)
    result = pd.Series(np.nan, index=series.index, dtype=float)
    ranks = series[valid_mask].rank(method="average")
    p = ranks / (n + 1)
    result[valid_mask] = p.apply(norm.ppf)
    return result


def score_all_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Apply 3-step Amundi scoring to all metrics, sector-neutrally.

    Scores 8 base metrics (Value + Quality) and low_vol if the column is present.
    Adds columns z_bp, z_ey, z_cfy, z_dy, z_gpa, z_wca, z_ltde, z_roa,
    and z_low_vol when low_vol is present.

    Args:
        df: DataFrame with raw metric columns and gics_sector.

    Returns:
        DataFrame with z-score columns and internal __group__ column added.
    """
    df = df.copy()
    df["__group__"] = _assign_groups(df)

    metrics = list(_VALUE_WEIGHTS) + list(_QUALITY_WEIGHTS)
    if "low_vol" in df.columns:
        metrics = metrics + list(_LOW_VOL_WEIGHTS)

    for metric in metrics:
        z_col = f"z_{metric}"
        result = pd.Series(np.nan, index=df.index, dtype=float)
        for group, idx in df.groupby("__group__").groups.items():
            s = _winsorise(df.loc[idx, metric].copy())
            result.loc[idx] = _to_zscore(s).values
        df[z_col] = result

    return df


# ---------------------------------------------------------------------------
# Step 5 - Weighted dimension scores -> re-rank to dimension z-score
# ---------------------------------------------------------------------------

def _weighted_dimension(df: pd.DataFrame, z_cols: list, base_weights: dict) -> pd.Series:
    """Weighted sum of z-scores with renormalisation for missing metrics.

    Args:
        df: DataFrame with z-score columns.
        z_cols: List of z-score column names (e.g. ['z_bp', 'z_ey', ...]).
        base_weights: Dict mapping metric name -> weight (keys without 'z_' prefix).

    Returns:
        Series of raw weighted dimension scores (before re-ranking).
    """
    raw = pd.Series(np.nan, index=df.index, dtype=float)
    for i in df.index:
        available = {
            col: base_weights[col[2:]]
            for col in z_cols
            if pd.notna(df.loc[i, col])
        }
        if not available:
            continue
        total_w = sum(available.values())
        raw[i] = sum(df.loc[i, col] * w for col, w in available.items()) / total_w
    return raw


def compute_value_score(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted value z-scores -> re-rank across universe -> value_score.

    Args:
        df: DataFrame with z_bp, z_ey, z_cfy, z_dy columns.

    Returns:
        DataFrame with value_score (z-score) column added.
    """
    df = df.copy()
    z_cols = [f"z_{m}" for m in _VALUE_WEIGHTS]
    raw = _weighted_dimension(df, z_cols, _VALUE_WEIGHTS)
    df["value_score"] = _to_zscore(raw)
    return df


def compute_quality_score(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted quality z-scores -> re-rank across universe -> quality_score.

    Args:
        df: DataFrame with z_gpa, z_wca, z_ltde, z_roa columns.

    Returns:
        DataFrame with quality_score (z-score) column added.
    """
    df = df.copy()
    z_cols = [f"z_{m}" for m in _QUALITY_WEIGHTS]
    raw = _weighted_dimension(df, z_cols, _QUALITY_WEIGHTS)
    df["quality_score"] = _to_zscore(raw)
    return df


def compute_low_vol_score(df: pd.DataFrame) -> pd.DataFrame:
    """Low volatility z-score -> re-rank across universe -> low_vol_score.

    Since Low Volatility is a single metric, the dimension score is simply
    z_low_vol re-ranked across the full universe to normalise its scale
    before compositing with Value and Quality.

    Args:
        df: DataFrame with z_low_vol column.

    Returns:
        DataFrame with low_vol_score (z-score) column added.
    """
    df = df.copy()
    z_cols = [f"z_{m}" for m in _LOW_VOL_WEIGHTS]
    raw = _weighted_dimension(df, z_cols, _LOW_VOL_WEIGHTS)
    df["low_vol_score"] = _to_zscore(raw)
    return df


# ---------------------------------------------------------------------------
# Step 6 - Composite score, percentile, and quintile
# ---------------------------------------------------------------------------

def compute_composite(df: pd.DataFrame) -> pd.DataFrame:
    """40% Value_Z + 40% Quality_Z + 20% LowVol_Z -> re-rank -> composite_score, percentile, quintile.

    Weights are renormalised across whichever dimensions are present for each firm.
    If low_vol_score is absent (no price history supplied), falls back to 50/50 Value/Quality.

    Args:
        df: DataFrame with value_score, quality_score, and optionally low_vol_score.

    Returns:
        DataFrame with composite_score, composite_percentile, quintile added.
    """
    df = df.copy()

    has_lv_col = "low_vol_score" in df.columns

    # Boolean masks for available dimensions
    mask_v = df["value_score"].notna()
    mask_q = df["quality_score"].notna()
    mask_l = df["low_vol_score"].notna() if has_lv_col else pd.Series(False, index=df.index)

    w_v = _COMPOSITE_WEIGHTS["value_score"]
    w_q = _COMPOSITE_WEIGHTS["quality_score"]
    w_l = _COMPOSITE_WEIGHTS["low_vol_score"]

    v_vals = df["value_score"].fillna(0.0)
    q_vals = df["quality_score"].fillna(0.0)
    l_vals = df["low_vol_score"].fillna(0.0) if has_lv_col else pd.Series(0.0, index=df.index)

    numerator = mask_v * w_v * v_vals + mask_q * w_q * q_vals + mask_l * w_l * l_vals
    denominator = mask_v * w_v + mask_q * w_q + mask_l * w_l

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
    return df


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_factor_pipeline(
    df: pd.DataFrame,
    prices_df: "pd.DataFrame | None" = None,
) -> pd.DataFrame:
    """Full pipeline: eligibility -> raw metrics -> [low vol] -> sector z-scores -> composite.

    Args:
        df: DataFrame from data_loader.load_factor_inputs().
        prices_df: Optional daily price history DataFrame from
                   data_loader.load_price_history_for_vol().
                   When supplied, Low Volatility is computed and included
                   in the composite (40% Value + 40% Quality + 20% Low Vol).
                   When None or empty, composite falls back to Value/Quality only.

    Returns:
        DataFrame of eligible companies with all factor columns added.
        Internal column __group__ is dropped before return.
    """
    df = apply_eligibility_filter(df)
    df = compute_raw_metrics(df)

    if prices_df is not None and not prices_df.empty:
        df = compute_low_vol_metric(df, prices_df)

    df = score_all_metrics(df)
    df = compute_value_score(df)
    df = compute_quality_score(df)

    if "low_vol" in df.columns:
        df = compute_low_vol_score(df)

    df = compute_composite(df)

    q_counts = df["quintile"].value_counts().sort_index().to_dict()
    has_lv = "low_vol_score" in df.columns
    logger.info(
        f"Factor pipeline complete: {len(df)} eligible companies - "
        f"{df['composite_score'].notna().sum()} composite scores "
        f"({'40/40/20 Value/Quality/LowVol' if has_lv else '50/50 Value/Quality fallback'}). "
        f"Quintile distribution: {q_counts}"
    )

    df = df.drop(columns=["__group__"], errors="ignore")
    return df


# Backward-compatible alias (main.py calls run_value_factor before [0.4.0])
run_value_factor = run_factor_pipeline
