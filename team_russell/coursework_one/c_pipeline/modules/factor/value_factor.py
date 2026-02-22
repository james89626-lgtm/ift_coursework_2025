"""Compute the composite Value + Quality factor score.

Factor methodology:
    Value component (weight 0.75):
        1. Compute P/B, P/E, EV/EBITDA for each eligible company.
        2. Apply eligibility filters (exclude negative/zero denominators).
        3. Rank each ratio ascending (lower multiple = more undervalued).
        4. Percentile = 1 - (rank - 1) / (N - 1)
        5. Value Score = mean of available value percentiles.

    Quality component (weight 0.25):
        1. Compute ROE = Net Income / Book Value (where book_value > 0).
        2. Rank ROE descending (higher ROE = better quality).
        3. Percentile = 1 - (rank - 1) / (N - 1)
        4. Quality Score = Percentile_ROE.

    Composite Score = 0.75 * Value Score + 0.25 * Quality Score
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute market_cap, enterprise_value, book_value, P/B, P/E, EV/EBITDA, ROE.

    Ineligible values are set to NaN per eligibility rules:
        - P/B:       exclude if book_value <= 0
        - P/E:       exclude if net_income_ttm <= 0
        - EV/EBITDA: exclude if ebitda_ttm is null or <= 0
        - ROE:       exclude if book_value <= 0

    Args:
        df: DataFrame with columns closing_price, shares_outstanding,
            total_assets, total_liabilities, net_income_ttm, ebitda_ttm,
            total_debt, cash_and_equivalents.

    Returns:
        DataFrame with additional columns market_cap, enterprise_value,
        book_value, pb, pe, ev_ebitda, roe.
    """
    df = df.copy()

    df["market_cap"] = df["closing_price"] * df["shares_outstanding"]
    df["book_value"] = df["total_assets"] - df["total_liabilities"]
    df["enterprise_value"] = df["market_cap"] + df["total_debt"] - df["cash_and_equivalents"]

    # P/B — exclude if book_value <= 0
    df["pb"] = np.where(df["book_value"] > 0, df["market_cap"] / df["book_value"], np.nan)

    # P/E — exclude if net_income <= 0
    df["pe"] = np.where(df["net_income_ttm"] > 0, df["market_cap"] / df["net_income_ttm"], np.nan)

    # EV/EBITDA — exclude if ebitda is null or <= 0
    valid_ebitda = df["ebitda_ttm"].notna() & (df["ebitda_ttm"] > 0)
    df["ev_ebitda"] = np.where(valid_ebitda, df["enterprise_value"] / df["ebitda_ttm"], np.nan)

    # ROE = Net Income / Book Value — exclude if book_value <= 0
    df["roe"] = np.where(df["book_value"] > 0, df["net_income_ttm"] / df["book_value"], np.nan)

    return df


def compute_percentile_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Convert each ratio into a cross-sectional percentile score.

    Value ratios (P/B, P/E, EV/EBITDA): lower → higher score.
    ROE (quality):                        higher → higher score.
    Formula: percentile_i = 1 - (rank_i - 1) / (N - 1)

    Args:
        df: DataFrame with pb, pe, ev_ebitda, roe columns.

    Returns:
        DataFrame with percentile_pb, percentile_pe, percentile_ev_ebitda,
        percentile_roe columns.
    """
    df = df.copy()

    # (ratio_col, percentile_col, ascending)
    # ascending=True  → lower ratio gets rank 1 → highest percentile (value metrics)
    # ascending=False → higher ROE gets rank 1 → highest percentile (quality metric)
    rank_specs = [
        ("pb",       "percentile_pb",       True),
        ("pe",       "percentile_pe",       True),
        ("ev_ebitda","percentile_ev_ebitda",True),
        ("roe",      "percentile_roe",      False),
    ]

    for ratio, pct_col, ascending in rank_specs:
        valid = df[ratio].notna()
        n_valid = valid.sum()

        if n_valid < 2:
            df[pct_col] = np.nan
            continue

        ranks = df.loc[valid, ratio].rank(ascending=ascending, method="average")
        df.loc[valid, pct_col] = 1 - (ranks - 1) / (n_valid - 1)
        df.loc[~valid, pct_col] = np.nan

    return df


def compute_value_score(df: pd.DataFrame) -> pd.DataFrame:
    """Average available value percentile scores into a value_score.

    Companies missing all three value percentiles receive NaN.

    Args:
        df: DataFrame with percentile_pb, percentile_pe, percentile_ev_ebitda.

    Returns:
        DataFrame with value_score column added.
    """
    df = df.copy()
    pct_cols = ["percentile_pb", "percentile_pe", "percentile_ev_ebitda"]

    df["value_score"] = df[pct_cols].mean(axis=1, skipna=True)

    # Exclude companies where ALL value percentiles are missing
    all_missing = df[pct_cols].isna().all(axis=1)
    df.loc[all_missing, "value_score"] = np.nan

    return df


def compute_quality_score(df: pd.DataFrame) -> pd.DataFrame:
    """Set quality_score = percentile_roe.

    Args:
        df: DataFrame with percentile_roe column.

    Returns:
        DataFrame with quality_score column added.
    """
    df = df.copy()
    df["quality_score"] = df["percentile_roe"]
    return df


def compute_composite_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute composite_score = 0.75 * value_score + 0.25 * quality_score.

    Companies missing both value and quality scores receive NaN.

    Args:
        df: DataFrame with value_score and quality_score columns.

    Returns:
        DataFrame with composite_score column added.
    """
    df = df.copy()

    has_value = df["value_score"].notna()
    has_quality = df["quality_score"].notna()

    # Weighted sum — treat missing components as 0 weight, renormalize
    composite = pd.Series(np.nan, index=df.index)

    both = has_value & has_quality
    composite[both] = 0.75 * df.loc[both, "value_score"] + 0.25 * df.loc[both, "quality_score"]

    # Only value available — full weight on value
    only_value = has_value & ~has_quality
    composite[only_value] = df.loc[only_value, "value_score"]

    # Only quality available — full weight on quality
    only_quality = ~has_value & has_quality
    composite[only_quality] = df.loc[only_quality, "quality_score"]

    df["composite_score"] = composite
    return df


def run_value_factor(df: pd.DataFrame) -> pd.DataFrame:
    """Full factor pipeline: raw inputs → composite_score.

    Args:
        df: DataFrame from data_loader.load_factor_inputs().

    Returns:
        DataFrame with all ratio, percentile, value, quality, and composite
        score columns added.
    """
    df = compute_ratios(df)
    df = compute_percentile_ranks(df)
    df = compute_value_score(df)
    df = compute_quality_score(df)
    df = compute_composite_score(df)
    logger.info(
        f"Composite factor computed for {len(df)} companies — "
        f"{df['composite_score'].notna().sum()} with valid composite scores, "
        f"{df['value_score'].notna().sum()} with value scores, "
        f"{df['quality_score'].notna().sum()} with quality scores."
    )
    return df
