"""Step 1 — Load factor_values.csv into systematic_equity.factor_values.

Reads the CSV produced by CW1 Pipeline C and upserts all rows into PostgreSQL.
Handles the date format (12/31/24 → 2024-12-31) and symbol padding.

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step1_load_csv.py
"""

import math
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

# ── Config ──────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres", password="postgres", database="fift")
CSV_PATH = Path(__file__).parents[1] / "static" / "factor_values.csv"


# ── Helpers ──────────────────────────────────────────────────────────────────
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


UPSERT = text(
    """
    INSERT INTO systematic_equity.factor_values
        (symbol, period_date, run_id, market_cap, book_value,
         bp, ey, cfy, dy, gpa, wca, ltde, roa,
         z_bp, z_ey, z_cfy, z_dy, z_gpa, z_wca, z_ltde, z_roa,
         value_score, quality_score, composite_score,
         composite_percentile, quintile)
    VALUES
        (:symbol, :period_date, :run_id, :market_cap, :book_value,
         :bp, :ey, :cfy, :dy, :gpa, :wca, :ltde, :roa,
         :z_bp, :z_ey, :z_cfy, :z_dy, :z_gpa, :z_wca, :z_ltde, :z_roa,
         :value_score, :quality_score, :composite_score,
         :composite_percentile, :quintile)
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
        value_score          = EXCLUDED.value_score,
        quality_score        = EXCLUDED.quality_score,
        composite_score      = EXCLUDED.composite_score,
        composite_percentile = EXCLUDED.composite_percentile,
        quintile             = EXCLUDED.quintile
"""
)


def main():
    print(f"Reading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)

    # Normalise symbol: strip whitespace, pad to 12 chars (CHAR(12) column)
    df["symbol"] = df["symbol"].str.strip().str.ljust(12)

    # Parse date: "12/31/24" → "2024-12-31"
    df["period_date"] = pd.to_datetime(df["period_date"], format="%m/%d/%y").dt.date

    # Fetch valid symbols from company_static to avoid FK violations
    engine = _engine()
    with engine.connect() as conn:
        valid = (
            pd.read_sql(
                text("SELECT TRIM(symbol) AS symbol FROM systematic_equity.company_static"),
                conn,
            )["symbol"]
            .str.ljust(12)
            .tolist()
        )

    valid_set = set(valid)
    before = len(df)
    df = df[df["symbol"].isin(valid_set)].reset_index(drop=True)
    skipped = before - len(df)
    if skipped:
        print(f"  Skipped {skipped} rows — symbols not in company_static.")

    # Build records
    cols = [
        "symbol",
        "period_date",
        "run_id",
        "market_cap",
        "book_value",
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
        "value_score",
        "quality_score",
        "composite_score",
        "composite_percentile",
        "quintile",
    ]
    records = [{k: _clean(row.get(k)) for k in cols} for row in df.to_dict("records")]

    print(f"Upserting {len(records)} rows into factor_values ...")
    with engine.begin() as conn:
        conn.execute(UPSERT, records)

    print("Done. Verifying row counts:")
    with engine.connect() as conn:
        result = conn.execute(
            text(
                """
            SELECT TO_CHAR(period_date, 'YYYY-MM-DD') AS period_date, COUNT(*) AS n
            FROM systematic_equity.factor_values
            GROUP BY period_date ORDER BY period_date
        """
            )
        )
        for row in result:
            print(f"  {row[0]}: {row[1]} rows")


if __name__ == "__main__":
    main()
