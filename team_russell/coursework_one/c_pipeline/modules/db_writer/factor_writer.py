"""Write computed composite factor scores to PostgreSQL systematic_equity.factor_values."""

import logging
import math

import pandas as pd
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

_UPSERT_SQL = text("""
    INSERT INTO systematic_equity.factor_values
        (symbol, period_date, run_id, market_cap, book_value, enterprise_value,
         pb, pe, ev_ebitda, roe,
         percentile_pb, percentile_pe, percentile_ev_ebitda, percentile_roe,
         value_score, quality_score, composite_score)
    VALUES
        (:symbol, :period_date, :run_id, :market_cap, :book_value, :enterprise_value,
         :pb, :pe, :ev_ebitda, :roe,
         :percentile_pb, :percentile_pe, :percentile_ev_ebitda, :percentile_roe,
         :value_score, :quality_score, :composite_score)
    ON CONFLICT (symbol, period_date) DO UPDATE SET
        run_id                = EXCLUDED.run_id,
        market_cap            = EXCLUDED.market_cap,
        book_value            = EXCLUDED.book_value,
        enterprise_value      = EXCLUDED.enterprise_value,
        pb                    = EXCLUDED.pb,
        pe                    = EXCLUDED.pe,
        ev_ebitda             = EXCLUDED.ev_ebitda,
        roe                   = EXCLUDED.roe,
        percentile_pb         = EXCLUDED.percentile_pb,
        percentile_pe         = EXCLUDED.percentile_pe,
        percentile_ev_ebitda  = EXCLUDED.percentile_ev_ebitda,
        percentile_roe        = EXCLUDED.percentile_roe,
        value_score           = EXCLUDED.value_score,
        quality_score         = EXCLUDED.quality_score,
        composite_score       = EXCLUDED.composite_score
""")

_OUTPUT_COLS = [
    "symbol", "period_date", "run_id",
    "market_cap", "book_value", "enterprise_value",
    "pb", "pe", "ev_ebitda", "roe",
    "percentile_pb", "percentile_pe", "percentile_ev_ebitda", "percentile_roe",
    "value_score", "quality_score", "composite_score",
]


class FactorWriter:
    """Upserts composite factor scores into systematic_equity.factor_values.

    Args:
        pg_config: PostgreSQL connection config dict.
        quarter_end_date: The year-end date string used as period_date.
        run_id: Pipeline run identifier (e.g. a timestamp string).
    """

    def __init__(self, pg_config: dict, quarter_end_date: str, run_id: str = "") -> None:
        url = (
            f"postgresql+psycopg2://{pg_config['user']}:{pg_config['password']}"
            f"@{pg_config['host']}:{pg_config['port']}/{pg_config['database']}"
        )
        self._engine = create_engine(url)
        self._quarter_end_date = quarter_end_date
        self._run_id = run_id

    def write(self, df: pd.DataFrame) -> None:
        """Upsert all rows from df into factor_values.

        Args:
            df: Output DataFrame from value_factor.run_value_factor().
        """
        df = df.copy()
        df["period_date"] = self._quarter_end_date
        df["run_id"] = self._run_id

        # Replace NaN/inf with None so PostgreSQL stores NULL (not 'NaN')
        def _clean(val):
            if val is None:
                return None
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                return None
            return val

        records = [
            {k: _clean(v) for k, v in row.items()}
            for row in df[_OUTPUT_COLS].to_dict("records")
        ]

        with self._engine.begin() as conn:
            conn.execute(_UPSERT_SQL, records)

        logger.info(
            f"Upserted {len(records)} factor records for period {self._quarter_end_date} "
            f"(run_id={self._run_id})"
        )
