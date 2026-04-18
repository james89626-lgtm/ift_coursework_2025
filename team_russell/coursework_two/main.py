"""CW2 Pipeline — Team RUSSEL Systematic Equity Strategy.

Single entry point that runs all pipeline steps in order.

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/main.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE 1 — DATA BUILD  (writes to PostgreSQL + CSV)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Step 01  Portfolio returns — initial 12-quarter dataset (2022–2025)
  Step 02  Add Momentum as 3rd factor; recompute composite scores
  Step 03  Extend to Dec 2021 — adds 2022 bear market quarters
  Step 04  WRDS/Compustat pull — 10-year fundamentals  ← SKIPPED by default
  Step 05  Extend to Dec 2015 — builds full 40-quarter dataset

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE 2 — ANALYSIS  (all read from stock_returns_10year.csv)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Step 06  IC analysis — Spearman IC per quarter (40 periods)
  Step 07  Turnover analysis — 40 quarters
  Step 08  Buffer zone robustness test — 40 quarters
  Step 09  Benchmark comparison (SPY, MSCI World, MSCI ACWI)
  Step 10  Final presentation charts (10-year NAV, Q1 vs Q5)
  Step 11  Factor attribution — Value vs Quality vs Momentum vs Composite
  Step 12  Long-short portfolio (optional robustness test)

Charts produced (numbered by report appearance):
  01_10year_nav.png          — PRIMARY: 10-year quintile NAV
  02_q1_vs_q5.png            — Q1 vs Q5 all quintiles
  03_ic_per_period.png       — IC per quarter (40 periods)
  04_benchmark_comparison.png — Q1 vs SPY / MSCI World / MSCI ACWI
  05_buffer_zone.png         — Buffer zone robustness test
  06_model_comparison.png    — 3-Factor vs 4-Factor model
  07_factor_attribution_nav.png — Single-factor vs composite NAV
  08_factor_attribution_bar.png — Per-quarter attribution bars
"""

import sys
import time
import traceback
from pathlib import Path

SCRIPTS = Path(__file__).parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

# ── Pipeline definition ───────────────────────────────────────────────────────
PIPELINE = [
    # ── PHASE 1: Data Build ──────────────────────────────────────────────────
    ("01", "step01_portfolio_returns", "build"),
    ("02", "step02_add_momentum",      "build"),
    ("03", "step03_extend_2022",       "build"),
    # ("04", "step04_wrds_pull",       "build"),  # SKIPPED — needs WRDS credentials
    ("05", "step05_extend_2015",       "build"),

    # ── PHASE 2: Analysis ────────────────────────────────────────────────────
    ("06", "step06_ic_analysis",       "analysis"),
    ("07", "step07_turnover",          "analysis"),
    ("08", "step08_buffer_zone",       "analysis"),
    ("09", "step09_benchmark",         "analysis"),
    ("10", "step10_final_charts",      "analysis"),
    ("11", "step11_factor_attribution","analysis"),
    # ("12", "step12_long_short",      "analysis"),  # optional robustness test
]


def run_step(number: str, module_name: str) -> bool:
    """Import and run a single pipeline step. Returns True on success."""
    print(f"\n{'='*65}")
    print(f"  STEP {number}  —  {module_name}")
    print(f"{'='*65}")
    t0 = time.time()
    try:
        import importlib
        mod = importlib.import_module(module_name)
        mod.main()
        print(f"\n  ✓ Step {number} completed in {time.time() - t0:.1f}s")
        return True
    except Exception as e:
        print(f"\n  ✗ Step {number} FAILED after {time.time() - t0:.1f}s: {e}")
        traceback.print_exc()
        return False


def main():
    print("=" * 65)
    print("  RUSSEL CW2 PIPELINE  —  Systematic Equity Strategy")
    print("  3-Factor: Value 40% + Quality 40% + Momentum 20%")
    print("=" * 65)
    print(f"\n  {len(PIPELINE)} steps  |  Steps 04 and 12 excluded from default run")

    results   = {}
    t_total   = time.time()
    cur_phase = None

    for number, module_name, phase in PIPELINE:
        if phase != cur_phase:
            cur_phase = phase
            label = ("DATA BUILD  (writes to PostgreSQL + CSV)"
                     if phase == "build"
                     else "ANALYSIS   (reads from stock_returns_10year.csv)")
            print(f"\n\n{'─'*65}")
            print(f"  PHASE: {label}")
            print(f"{'─'*65}")

        ok = run_step(number, module_name)
        results[number] = ok

        if not ok:
            ans = input(f"\n  Step {number} failed. Continue? [y/N]: ").strip().lower()
            if ans != "y":
                print("\n  Pipeline stopped.")
                break

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_total
    passed  = sum(1 for v in results.values() if v)
    failed  = sum(1 for v in results.values() if not v)

    print(f"\n\n{'='*65}")
    print("  PIPELINE SUMMARY")
    print(f"{'='*65}")

    prev_phase = None
    for number, module_name, phase in PIPELINE:
        if number not in results:
            continue
        if phase != prev_phase:
            prev_phase = phase
            print(f"\n  {'Data Build' if phase == 'build' else 'Analysis'}:")
        status = "✓" if results[number] else "✗ FAILED"
        print(f"    Step {number}  {status:<10}  {module_name}")

    print(f"\n  {passed} passed  |  {failed} failed  |  {elapsed/60:.1f} min total")

    # ── Output file check ─────────────────────────────────────────────────────
    charts_dir = Path(__file__).parent / "results" / "charts"
    print(f"\n  Charts ({charts_dir}):")
    chart_files = [
        ("01_10year_nav.png",           "PRIMARY: 10-year quintile NAV"),
        ("02_q1_vs_q5.png",             "Q1 vs Q5 all quintiles"),
        ("03_ic_per_period.png",        "IC per quarter (40 periods)"),
        ("04_benchmark_comparison.png", "Q1 vs SPY / MSCI World / ACWI"),
        ("05_buffer_zone.png",          "Buffer zone robustness test"),
        ("06_model_comparison.png",     "3-Factor vs 4-Factor model"),
        ("07_factor_attribution_nav.png","Factor attribution NAV"),
        ("08_factor_attribution_bar.png","Factor attribution per-quarter bars"),
    ]
    for fname, desc in chart_files:
        mark = "✓" if (charts_dir / fname).exists() else "✗ missing"
        print(f"    {mark}  {fname:<38} {desc}")

    print(f"\n{'='*65}\n")


if __name__ == "__main__":
    main()
