"""Unit tests for Pipeline C value + quality composite factor module."""

import numpy as np
import pandas as pd
import pytest

from modules.factor.value_factor import (
    compute_ratios,
    compute_percentile_ranks,
    compute_value_score,
    compute_quality_score,
    compute_composite_score,
    run_value_factor,
)


def _sample_df():
    return pd.DataFrame(
        {
            "symbol": ["A", "B", "C", "D"],
            "closing_price": [100.0, 50.0, 200.0, 80.0],
            "shares_outstanding": [1_000_000, 2_000_000, 500_000, 1_500_000],
            "total_assets": [500_000_000, 300_000_000, 800_000_000, 200_000_000],
            "total_liabilities": [200_000_000, 250_000_000, 400_000_000, 180_000_000],
            "net_income_ttm": [10_000_000, -5_000_000, 30_000_000, 8_000_000],
            "ebitda_ttm": [20_000_000, 15_000_000, None, 12_000_000],
            "total_debt": [50_000_000, 80_000_000, 100_000_000, 30_000_000],
            "cash_and_equivalents": [10_000_000, 5_000_000, 20_000_000, 8_000_000],
        }
    )


class TestComputeRatios:
    def test_market_cap_is_price_times_shares(self):
        df = compute_ratios(_sample_df())
        assert df.loc[0, "market_cap"] == pytest.approx(100.0 * 1_000_000)

    def test_negative_net_income_gives_nan_pe(self):
        df = compute_ratios(_sample_df())
        assert np.isnan(df.loc[1, "pe"])

    def test_null_ebitda_gives_nan_ev_ebitda(self):
        df = compute_ratios(_sample_df())
        assert np.isnan(df.loc[2, "ev_ebitda"])

    def test_book_value_computed(self):
        df = compute_ratios(_sample_df())
        assert df.loc[0, "book_value"] == pytest.approx(300_000_000.0)

    def test_roe_is_net_income_over_book_value(self):
        df = compute_ratios(_sample_df())
        # Company A: net_income=10M, book_value=300M → ROE=10/300
        assert df.loc[0, "roe"] == pytest.approx(10_000_000 / 300_000_000)

    def test_negative_net_income_still_gives_roe_when_book_positive(self):
        # ROE can be negative — only excluded when book_value <= 0
        df = compute_ratios(_sample_df())
        # Company B: net_income=-5M, book_value=50M → ROE=-5/50 (not NaN)
        assert df.loc[1, "roe"] == pytest.approx(-5_000_000 / 50_000_000)

    def test_negative_book_value_gives_nan_roe(self):
        df = _sample_df()
        df.loc[0, "total_liabilities"] = 600_000_000  # book_value → -100M
        result = compute_ratios(df)
        assert np.isnan(result.loc[0, "roe"])


class TestComputePercentileRanks:
    def test_lowest_pb_gets_highest_percentile(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        min_pb_idx = df["pb"].idxmin()
        assert df.loc[min_pb_idx, "percentile_pb"] == pytest.approx(1.0)

    def test_highest_roe_gets_highest_percentile(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        max_roe_idx = df["roe"].idxmax()
        assert df.loc[max_roe_idx, "percentile_roe"] == pytest.approx(1.0)

    def test_percentiles_in_zero_one_range(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        for col in ["percentile_pb", "percentile_pe", "percentile_ev_ebitda", "percentile_roe"]:
            valid = df[col].dropna()
            assert (valid >= 0).all() and (valid <= 1).all()

    def test_nan_ratio_gives_nan_percentile(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        # Company B has null ebitda → nan ev_ebitda → nan percentile_ev_ebitda
        assert np.isnan(df.loc[2, "percentile_ev_ebitda"])


class TestComputeValueScore:
    def test_value_score_is_mean_of_percentiles(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        df = compute_value_score(df)
        expected = df.loc[0, ["percentile_pb", "percentile_pe", "percentile_ev_ebitda"]].mean()
        assert df.loc[0, "value_score"] == pytest.approx(expected)

    def test_all_missing_gives_nan_score(self):
        df = pd.DataFrame(
            {
                "symbol": ["X"],
                "closing_price": [0.0],
                "shares_outstanding": [0],
                "total_assets": [0.0],
                "total_liabilities": [100.0],
                "net_income_ttm": [-1.0],
                "ebitda_ttm": [None],
                "total_debt": [0.0],
                "cash_and_equivalents": [0.0],
            }
        )
        df = compute_ratios(df)
        df = compute_percentile_ranks(df)
        df = compute_value_score(df)
        assert np.isnan(df.loc[0, "value_score"])


class TestComputeQualityScore:
    def test_quality_score_equals_percentile_roe(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        df = compute_quality_score(df)
        pd.testing.assert_series_equal(
            df["quality_score"], df["percentile_roe"], check_names=False
        )


class TestComputeCompositeScore:
    def test_composite_is_75_25_weighted(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        df = compute_value_score(df)
        df = compute_quality_score(df)
        df = compute_composite_score(df)
        # Company A has both scores — check weighted blend
        expected = 0.75 * df.loc[0, "value_score"] + 0.25 * df.loc[0, "quality_score"]
        assert df.loc[0, "composite_score"] == pytest.approx(expected)

    def test_composite_in_zero_one_range(self):
        df = compute_ratios(_sample_df())
        df = compute_percentile_ranks(df)
        df = compute_value_score(df)
        df = compute_quality_score(df)
        df = compute_composite_score(df)
        valid = df["composite_score"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()


class TestRunValueFactor:
    def test_end_to_end_returns_expected_columns(self):
        df = run_value_factor(_sample_df())
        expected_cols = [
            "pb", "pe", "ev_ebitda", "roe",
            "percentile_pb", "percentile_pe", "percentile_ev_ebitda", "percentile_roe",
            "value_score", "quality_score", "composite_score",
        ]
        for col in expected_cols:
            assert col in df.columns

    def test_composite_score_is_not_all_nan(self):
        df = run_value_factor(_sample_df())
        assert df["composite_score"].notna().any()
