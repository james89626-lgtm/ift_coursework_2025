# Changelog — Team RUSSEL CW2 Pipeline

All notable changes to the CW2 pipeline are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- `step07_final_charts.py`: `compute_annual_returns()` and `chart_annual_returns_table()`
  generate a styled PNG table (`07c_q1_annual_returns_table.png`) showing compounded
  annual Q1 gross/net returns vs EW Universe for each calendar year 2016–2025,
  with colour-coded ▲/▼ benchmark beat flag and FAIL-row amber highlight.
- `tests/test_step07_charts.py`: 14 new tests for `compute_annual_returns` covering
  schema, sorting, vs_bm logic, result logic, TC deduction, compounding correctness,
  out-of-REGIMES exclusion, no-Q1 year skipping, and NaN handling (218 tests total).
- `main.py` and `README.md` updated to register `07c_q1_annual_returns_table.png`
  in the expected chart manifest and output structure documentation.

### Fixed
- `compute_annual_returns()` now returns an empty DataFrame with correct column
  schema (instead of raising `KeyError: 'year'`) when no qualifying rows exist.

### Changed
- `step07_final_charts.py`: docstring updated to list all three charts produced.

---

## [0.3.0] — 2026-04-25

### Added
- `tests/test_table_utils.py`: 19 tests for `_table_utils.save_table_png`.
- `tests/test_step07_charts.py`: 18 tests for `make_nav` and `shade_regimes`.
- Full flake8 clean pass: removed unused imports (`mpatches`, `np` in `_table_utils`,
  `np` in `step04_turnover`), fixed F541 f-strings without placeholders across six
  scripts, removed unused `fail_idx` variable in `step09_long_short`, fixed E225/E231
  inside f-string expressions.
- `pyproject.toml`: added `[tool.coverage.*]` config and `[tool.pytest.ini_options]`.
- `.flake8`: added `E402` to `extend-ignore` (unavoidable for `sys.path.insert` pattern).

### Changed
- Factor weights updated throughout to **35% Value / 35% Quality / 30% Momentum**
  (previously 40/40/20).
- README results table updated to reflect 35/35/30 backtest numbers.
- All nine pipeline scripts reformatted by `black --line-length 100`.

---

## [0.2.0] — 2026-04-22

### Added
- Steps 03–09: full Phase 2 analytics pipeline (IC, turnover, buffer zone,
  benchmark comparison, final charts, factor attribution, long-short backtest).
- `_table_utils.py`: shared `save_table_png()` utility for styled PNG tables.
- `api/`: FastAPI + DuckDB REST API with 8 endpoints over result CSVs.
- `dashboard/`: Streamlit 4-page interactive dashboard.
- Sphinx documentation skeleton (`docs/`).
- Unit tests for steps 02–09 (204 tests at 100% coverage on computation code).

### Changed
- `step02_extend_2015.py`: switched from annual to quarterly rebalancing;
  added momentum score computation; extended universe to Dec 2025 (40 quarters).

---

## [0.1.0] — 2026-04-14

### Added
- Initial CW2 scaffold: `main.py` orchestrator, `step01_wrds_pull.py`,
  `step02_extend_2015.py` Phase 1 data build.
- `pyproject.toml` with Poetry dependency declarations.
- `.gitignore` excluding result CSVs, price cache, and exploratory scripts.
