"""Unit tests for Pipeline A fetcher modules."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from modules.fetcher.yfinance_fetcher import fetch_prices
from modules.fetcher.alpha_vantage_fetcher import fetch_balance_sheet, fetch_income_statement


class TestYfinanceFetcher:
    @patch("modules.fetcher.yfinance_fetcher.yf.Ticker")
    def test_fetch_prices_returns_dict(self, mock_ticker):
        mock_hist = pd.DataFrame(
            {"Close": [150.0, 151.0]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        )
        mock_ticker.return_value.history.return_value = mock_hist
        mock_ticker.return_value.info = {"sharesOutstanding": 1_000_000}

        result = fetch_prices("AAPL", "2024-01-01", "2024-01-03")

        assert result is not None
        assert result["symbol"] == "AAPL"
        assert "prices" in result
        assert result["shares_outstanding"] == 1_000_000

    @patch("modules.fetcher.yfinance_fetcher.yf.Ticker")
    def test_fetch_prices_returns_none_on_empty(self, mock_ticker):
        mock_ticker.return_value.history.return_value = pd.DataFrame()

        result = fetch_prices("INVALID", "2024-01-01", "2024-01-03")

        assert result is None

    @patch("modules.fetcher.yfinance_fetcher.yf.Ticker")
    def test_fetch_prices_returns_none_on_exception(self, mock_ticker):
        mock_ticker.return_value.history.side_effect = Exception("network error")

        result = fetch_prices("AAPL", "2024-01-01", "2024-01-03")

        assert result is None


class TestAlphaVantageFetcher:
    @patch("modules.fetcher.alpha_vantage_fetcher.requests.get")
    @patch("modules.fetcher.alpha_vantage_fetcher.time.sleep")
    def test_fetch_balance_sheet_success(self, mock_sleep, mock_get):
        mock_get.return_value.status_code = 200
        mock_get.return_value.raise_for_status = MagicMock()
        mock_get.return_value.json.return_value = {
            "symbol": "AAPL",
            "quarterlyReports": [{"fiscalDateEnding": "2024-09-30", "totalAssets": "300000000"}],
        }

        result = fetch_balance_sheet("AAPL", "demo")

        assert result is not None
        assert result["type"] == "balance_sheet"
        assert result["symbol"] == "AAPL"

    @patch("modules.fetcher.alpha_vantage_fetcher.requests.get")
    @patch("modules.fetcher.alpha_vantage_fetcher.time.sleep")
    def test_fetch_balance_sheet_returns_none_on_rate_limit(self, mock_sleep, mock_get):
        mock_get.return_value.raise_for_status = MagicMock()
        mock_get.return_value.json.return_value = {
            "Note": "API call frequency limit reached."
        }

        result = fetch_balance_sheet("AAPL", "demo")

        assert result is None

    @patch("modules.fetcher.alpha_vantage_fetcher.requests.get")
    @patch("modules.fetcher.alpha_vantage_fetcher.time.sleep")
    def test_fetch_income_statement_success(self, mock_sleep, mock_get):
        mock_get.return_value.raise_for_status = MagicMock()
        mock_get.return_value.json.return_value = {
            "symbol": "AAPL",
            "quarterlyReports": [{"fiscalDateEnding": "2024-09-30", "netIncome": "20000000"}],
        }

        result = fetch_income_statement("AAPL", "demo")

        assert result is not None
        assert result["type"] == "income_statement"
