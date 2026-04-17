"""Step 9 — Turnover and Sector Diversification Analysis.

Computes two key portfolio diagnostics missing from earlier steps:

1. TURNOVER ANALYSIS
   For each quarter transition (t → t+1):
     - Which symbols were in Q1 at t but not in Q1 at t+1?  (exits)
     - Which symbols entered Q1 at t+1 but were not in Q1 at t?  (entries)
     - Turnover rate = (entries + exits) / (2 × avg Q1 size)
   A high turnover rate means high transaction costs in practice,
   which makes the strategy less realistic.

2. SECTOR DIVERSIFICATION
   For each quarter, compute the sector weight in Q1 vs the benchmark (full universe).
   Active sector weight = Q1 sector weight − benchmark sector weight.
   A large active weight means the strategy is implicitly a sector bet,
   not a pure stock-selection strategy.

Outputs:
  results/turnover.csv
  results/sector_weights.csv
  results/charts/14_turnover_per_period.png
  results/charts/15_sector_active_weights.png
  results/charts/16_sector_heatmap.png

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step9_turnover_and_diversification.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PG = dict(host="localhost", port=5439, user="postgres",
          password="postgres", database="fift")

BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"
CHARTS  = RESULTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

REBALANCE_DATES = [
    "2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30",
    "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30",
    "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30",
    "2025-12-31",
]

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


# ── Load data ─────────────────────────────────────────────────────────────────
def load_quintile_memberships(engine) -> pd.DataFrame:
    """Load symbol, quintile, period_date for all rebalance dates."""
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(fv.symbol) AS symbol,
                   fv.period_date,
                   fv.quintile,
                   cs.gics_sector
            FROM systematic_equity.factor_values fv
            JOIN systematic_equity.company_static cs
              ON TRIM(fv.symbol) = TRIM(cs.symbol)
            WHERE fv.quintile IS NOT NULL
            ORDER BY fv.period_date, fv.symbol
        """), conn)
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df


# ── Turnover ──────────────────────────────────────────────────────────────────
def compute_turnover(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Q1 turnover at each rebalance transition."""
    rows = []
    dates = sorted(df["period_date"].unique())

    for i in range(len(dates) - 1):
        d_from = dates[i]
        d_to   = dates[i + 1]

        q1_from = set(df[(df["period_date"] == d_from) & (df["quintile"] == 1)]["symbol"])
        q1_to   = set(df[(df["period_date"] == d_to)   & (df["quintile"] == 1)]["symbol"])

        exits   = q1_from - q1_to
        entries = q1_to   - q1_from
        stays   = q1_from & q1_to

        avg_size   = (len(q1_from) + len(q1_to)) / 2
        turnover   = (len(exits) + len(entries)) / (2 * avg_size) if avg_size > 0 else 0

        rows.append({
            "from_date":      d_from,
            "to_date":        d_to,
            "q1_size_from":   len(q1_from),
            "q1_size_to":     len(q1_to),
            "exits":          len(exits),
            "entries":        len(entries),
            "stays":          len(stays),
            "turnover_rate":  round(turnover * 100, 1),
        })

    return pd.DataFrame(rows)


# ── Sector diversification ─────────────────────────────────────────────────────
def compute_sector_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sector weights in Q1 vs universe per period."""
    rows = []
    for d in sorted(df["period_date"].unique()):
        period = df[df["period_date"] == d]
        universe = period
        q1       = period[period["quintile"] == 1]

        if q1.empty or universe.empty:
            continue

        total_u = len(universe)
        total_q1 = len(q1)

        for sector in universe["gics_sector"].dropna().unique():
            w_universe = (universe["gics_sector"] == sector).sum() / total_u
            w_q1       = (q1["gics_sector"] == sector).sum() / total_q1
            active_wt  = w_q1 - w_universe

            rows.append({
                "period_date":   d,
                "sector":        sector,
                "w_universe":    round(w_universe * 100, 2),
                "w_q1":          round(w_q1 * 100, 2),
                "active_weight": round(active_wt * 100, 2),
                "n_universe":    (universe["gics_sector"] == sector).sum(),
                "n_q1":          (q1["gics_sector"] == sector).sum(),
            })

    return pd.DataFrame(rows)


# ── Chart 14 — Turnover per period ────────────────────────────────────────────
def chart_turnover(turnover_df: pd.DataFrame):
    labels = [r["from_date"].strftime("%b'%y") + "→" + r["to_date"].strftime("%b'%y")
              for _, r in turnover_df.iterrows()]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(turnover_df)), turnover_df["turnover_rate"],
                  color="#2166ac", edgecolor="white", linewidth=0.8)

    avg_to = turnover_df["turnover_rate"].mean()
    ax.axhline(avg_to, color="#d73027", linewidth=1.5, linestyle="--",
               label=f"Average: {avg_to:.1f}%")

    ax.set_xticks(range(len(turnover_df)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Q1 Turnover Rate (%)")
    ax.set_title("Q1 Portfolio Turnover per Rebalance Period\n"
                 "Turnover = (entries + exits) / (2 × avg Q1 size)",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))

    # Annotate bars
    for bar, val in zip(bars, turnover_df["turnover_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    path = CHARTS / "14_turnover_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Chart 15 — Average active sector weights ─────────────────────────────────
def chart_active_sector_weights(sector_df: pd.DataFrame):
    avg_active = (sector_df.groupby("sector")["active_weight"]
                  .mean()
                  .sort_values(ascending=False))

    colors = ["#2166ac" if v >= 0 else "#d73027" for v in avg_active]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(avg_active)), avg_active.values, color=colors,
           edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(avg_active)))
    ax.set_xticklabels(avg_active.index, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Active Weight vs Universe (%)")
    ax.set_title("Average Active Sector Weights: Q1 vs Universe\n"
                 "Blue = overweight in Q1, Red = underweight in Q1 (averaged across all periods)",
                 fontsize=12, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f%%'))
    fig.tight_layout()
    path = CHARTS / "15_sector_active_weights.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Chart 16 — Sector weight heatmap over time ────────────────────────────────
def chart_sector_heatmap(sector_df: pd.DataFrame):
    pivot = sector_df.pivot_table(
        index="sector", columns="period_date", values="active_weight", aggfunc="mean"
    )
    pivot.columns = [c.strftime("%b'%y") for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(pivot, ax=ax, cmap="RdBu_r", center=0,
                annot=True, fmt=".1f", linewidths=0.5,
                cbar_kws={"label": "Active Weight (%)"})
    ax.set_title("Q1 Active Sector Weights vs Universe Over Time (%)\n"
                 "Positive = Q1 overweight, Negative = Q1 underweight",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("")
    ax.set_xlabel("")
    fig.tight_layout()
    path = CHARTS / "16_sector_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    engine = create_engine(
        f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
        f"@{PG['host']}:{PG['port']}/{PG['database']}"
    )

    print("Loading quintile memberships from DB...")
    df = load_quintile_memberships(engine)
    print(f"  {len(df)} rows loaded across {df['period_date'].nunique()} rebalance dates")

    # ── Turnover ──────────────────────────────────────────────────────────────
    print("\nComputing Q1 turnover...")
    turnover_df = compute_turnover(df)
    turnover_df.to_csv(RESULTS / "turnover.csv", index=False)

    avg_to = turnover_df["turnover_rate"].mean()
    min_to = turnover_df["turnover_rate"].min()
    max_to = turnover_df["turnover_rate"].max()

    print(f"\n{'='*60}")
    print("Q1 TURNOVER ANALYSIS")
    print(f"{'='*60}")
    print(f"\n{'Transition':<30} {'Exits':>6} {'Entries':>8} {'Stays':>7} {'Turnover':>10}")
    print("-"*60)
    for _, r in turnover_df.iterrows():
        label = f"{r['from_date'].strftime('%Y-%m-%d')} → {r['to_date'].strftime('%Y-%m-%d')}"
        print(f"  {label:<28} {r['exits']:>5}   {r['entries']:>5}    {r['stays']:>5}    {r['turnover_rate']:>7.1f}%")

    print(f"\nSummary:")
    print(f"  Average turnover: {avg_to:.1f}% per quarter")
    print(f"  Min turnover:     {min_to:.1f}%")
    print(f"  Max turnover:     {max_to:.1f}%")
    ann_to = (1 - (1 - avg_to / 100) ** 4) * 100
    print(f"  Implied annual:   ~{ann_to:.0f}% of portfolio replaced per year")

    # ── Sector diversification ────────────────────────────────────────────────
    print("\nComputing sector diversification...")
    sector_df = compute_sector_weights(df)
    sector_df.to_csv(RESULTS / "sector_weights.csv", index=False)

    avg_active = sector_df.groupby("sector")["active_weight"].mean().sort_values(ascending=False)

    print(f"\n{'='*60}")
    print("AVERAGE SECTOR ACTIVE WEIGHTS (Q1 vs Universe)")
    print(f"{'='*60}")
    print(f"\n{'Sector':<35} {'Avg Q1 Wt':>10} {'Avg Univ Wt':>12} {'Active Wt':>10}")
    print("-"*70)
    for sector in avg_active.index:
        s = sector_df[sector_df["sector"] == sector]
        wq1 = s["w_q1"].mean()
        wu  = s["w_universe"].mean()
        wa  = s["active_weight"].mean()
        flag = " ◄ LARGE" if abs(wa) > 3 else ""
        print(f"  {sector:<33} {wq1:>9.1f}%  {wu:>10.1f}%  {wa:>9.1f}%{flag}")

    # ── Charts ────────────────────────────────────────────────────────────────
    print("\nGenerating charts...")
    chart_turnover(turnover_df)
    chart_active_sector_weights(sector_df)
    chart_sector_heatmap(sector_df)

    print(f"\nAll outputs saved to {RESULTS}")


if __name__ == "__main__":
    main()
