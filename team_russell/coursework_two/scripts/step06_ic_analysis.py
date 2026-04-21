"""Step 06 — IC Analysis and Performance Summary Table.

Reads from stock_returns_10year.csv (40 quarters, 2015–2025).

Produces:
  results/ic_analysis.csv          — Spearman IC per quarter
  results/charts/03_ic_per_period.png — IC bar chart (40 periods)

  Prints a full performance summary table to terminal for the report.

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step06_ic_analysis.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"
CHARTS  = BASE / "results" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

# ── Risk-free rate ────────────────────────────────────────────────────────────
# Mean annualised 3-month T-bill yield (^IRX) over Dec 2015 – Dec 2025 = 2.14%
RISK_FREE_ANNUAL = 0.0214

STOCK_CSV = RESULTS / "stock_returns_10year.csv"
TC_RT     = 0.004   # round-trip transaction cost


# ── Load ──────────────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    df = pd.read_csv(STOCK_CSV)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"]   = pd.to_datetime(df["end_date"])
    df["net_return"] = df["gross_return"] - TC_RT
    df["quintile"]   = pd.to_numeric(df["quintile"], errors="coerce")
    df = df.dropna(subset=["quintile"])
    df["quintile"] = df["quintile"].astype(int)
    print(f"  Loaded {len(df):,} stock-period rows across "
          f"{df['start_date'].nunique()} quarters")
    return df


# ── IC Analysis ───────────────────────────────────────────────────────────────
def compute_ic(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman IC between composite_score and next-quarter gross_return per period."""
    rows = []
    for s_date, grp in df.groupby("start_date"):
        grp = grp.dropna(subset=["composite_score", "gross_return"])
        if len(grp) < 10:
            continue
        ic, pval = stats.spearmanr(grp["composite_score"], grp["gross_return"])
        rows.append({
            "start_date":  s_date,
            "end_date":    grp["end_date"].iloc[0],
            "ic":          ic,
            "p_value":     pval,
            "n_stocks":    len(grp),
            "significant": pval < 0.05,
        })
    ic_df = pd.DataFrame(rows).sort_values("start_date").reset_index(drop=True)
    ic_df.to_csv(RESULTS / "ic_analysis.csv", index=False)
    print(f"  Saved ic_analysis.csv ({len(ic_df)} periods)")
    return ic_df


# ── Chart 03 — IC per period ──────────────────────────────────────────────────
def chart_ic(ic_df: pd.DataFrame):
    labels = [pd.Timestamp(d).strftime("%b'%y") for d in ic_df["start_date"]]
    colors = ["#2166ac" if v > 0 else "#d73027" for v in ic_df["ic"]]

    mean_ic  = ic_df["ic"].mean()
    std_ic   = ic_df["ic"].std(ddof=1)
    icir     = mean_ic / std_ic if std_ic > 0 else np.nan
    hit_rate = (ic_df["ic"] > 0).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(ic_df)), ic_df["ic"] * 100, color=colors, edgecolor="white", width=0.7)
    ax.set_xticks(range(len(ic_df)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)

    stats_text = (f"Mean IC: {mean_ic*100:.2f}%\n"
                  f"IC IR:   {icir:.3f}\n"
                  f"Hit Rate: {hit_rate*100:.1f}%  ({(ic_df['ic'] > 0).sum()}/{len(ic_df)})")
    ax.text(0.02, 0.97, stats_text, transform=ax.transAxes,
            va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))

    ax.set_title(
        "Spearman Information Coefficient (IC) per Quarter — 40 Periods (Dec 2015 – Dec 2025)\n"
        "Blue = factor predicted returns correctly, Red = factor predicted incorrectly",
        fontsize=12, fontweight="bold"
    )
    ax.set_ylabel("IC (%)")
    fig.tight_layout()
    path = CHARTS / "03_ic_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Performance Summary Table ─────────────────────────────────────────────────
def print_performance_table(df: pd.DataFrame, ic_df: pd.DataFrame):
    """Print quintile performance table for the report."""
    rows = []
    for q in range(1, 6):
        q_df = df[df["quintile"] == q]
        # Average net return per period (one observation per period = EW portfolio)
        period_net = q_df.groupby("start_date")["net_return"].mean()
        ann_ret  = (1 + period_net.mean()) ** 4 - 1   # arithmetic mean annualisation
        ann_vol  = period_net.std(ddof=1) * np.sqrt(4)
        sharpe   = (ann_ret - RISK_FREE_ANNUAL) / ann_vol if ann_vol > 0 else np.nan
        hit_rate = (period_net > 0).mean()
        rows.append({
            "quintile":    q,
            "n_periods":   len(period_net),
            "ann_ret_pct": ann_ret * 100,
            "ann_vol_pct": ann_vol * 100,
            "sharpe":      sharpe,
            "hit_rate_pct": hit_rate * 100,
        })
    perf = pd.DataFrame(rows)

    q1 = perf[perf["quintile"] == 1].iloc[0]
    q5 = perf[perf["quintile"] == 5].iloc[0]
    spread = q1["ann_ret_pct"] - q5["ann_ret_pct"]

    mean_ic  = ic_df["ic"].mean()
    std_ic   = ic_df["ic"].std(ddof=1)
    icir     = mean_ic / std_ic if std_ic > 0 else np.nan
    hit_ic   = (ic_df["ic"] > 0).mean()

    print("\n" + "=" * 75)
    print("PERFORMANCE SUMMARY TABLE (for report)  — 40 quarters, Dec 2015–Dec 2025")
    print("=" * 75)
    print(f"\n{'Quintile':<10} {'Ann.Return%':>12} {'Ann.Vol%':>10} {'Sharpe':>8} {'HitRate%':>10}")
    print("-" * 55)
    for _, row in perf.iterrows():
        print(f"  Q{int(row['quintile'])}      {row['ann_ret_pct']:>10.2f}%  "
              f"{row['ann_vol_pct']:>8.2f}%  {row['sharpe']:>8.3f}  {row['hit_rate_pct']:>8.1f}%")
    print(f"  Q1-Q5    {spread:>10.2f}%")

    print(f"\nIC Analysis (Spearman, composite score vs. forward gross returns):")
    print(f"  Mean IC:   {mean_ic*100:.3f}%")
    print(f"  IC Std:    {std_ic*100:.3f}%")
    print(f"  IC IR:     {icir:.4f}")
    print(f"  Hit Rate:  {hit_ic*100:.1f}%  ({(ic_df['ic'] > 0).sum()}/{len(ic_df)} periods)")
    print(f"  Sig (p<.05): {ic_df['significant'].sum()}/{len(ic_df)} periods")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Step 06 — IC Analysis (40 quarters)")
    df    = load_data()
    ic_df = compute_ic(df)
    chart_ic(ic_df)
    print_performance_table(df, ic_df)
    print(f"  Done. Chart saved to {CHARTS}/03_ic_per_period.png")


if __name__ == "__main__":
    main()
