"""Step 6 — IC Analysis, Performance Charts, and Report Tables.

Produces:
  charts/01_quintile_cumulative_returns.png   — cumulative Q1-Q5 returns over time
  charts/02_quintile_bar_returns.png          — avg quarterly return per quintile
  charts/03_q1_q5_spread_per_period.png       — Q1-Q5 spread per quarter
  charts/04_ic_per_period.png                 — Spearman IC bar chart
  charts/05_factor_decomposition.png          — Value / Quality / Momentum contribution
  charts/06_quintile_sharpe.png               — Sharpe ratio per quintile
  charts/07_return_distribution.png           — Box plot of quarterly returns per quintile
  charts/08_cumulative_nav.png                — NAV curve Q1 vs Q5 vs Benchmark

  results/ic_analysis.csv                     — Spearman IC per period + summary
  results/factor_decomposition.csv            — dimension score contribution analysis

Usage:
    cd team_russell/coursework_one
    poetry run python scripts/step6_analysis_charts.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE      = Path(__file__).parent.parent
RESULTS   = BASE / "results"
CHARTS    = BASE / "results" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

STOCK_CSV    = RESULTS / "stock_returns_10year.csv"
QUINTILE_CSV = RESULTS / "quintile_returns.csv"
SUMMARY_CSV  = RESULTS / "summary_stats.csv"

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
QUINTILE_COLORS = {1: "#2166ac", 2: "#74add1", 3: "#fee090", 4: "#f46d43", 5: "#d73027"}
FIGSIZE = (11, 5)

# ── Load data ─────────────────────────────────────────────────────────────────
stock_df    = pd.read_csv(STOCK_CSV)
quintile_df = pd.read_csv(QUINTILE_CSV)
summary_df  = pd.read_csv(SUMMARY_CSV)

stock_df["start_date"] = pd.to_datetime(stock_df["start_date"])
stock_df["end_date"]   = pd.to_datetime(stock_df["end_date"])
quintile_df["start_date"] = pd.to_datetime(quintile_df["start_date"])
quintile_df["end_date"]   = pd.to_datetime(quintile_df["end_date"])

periods = sorted(quintile_df["start_date"].unique())
period_labels = [f"{p.strftime('%b %y')}→{quintile_df[quintile_df['start_date']==p]['end_date'].iloc[0].strftime('%b %y')}"
                 for p in periods]

print(f"Loaded {len(stock_df)} stock-period rows, {len(quintile_df)} quintile-period rows")

# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — Cumulative returns Q1-Q5 + benchmark
# ─────────────────────────────────────────────────────────────────────────────
def chart_cumulative_returns():
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for q in range(1, 6):
        q_df = quintile_df[quintile_df["quintile"] == q].sort_values("start_date")
        nav  = (1 + q_df["net_return"]).cumprod().values
        nav  = np.insert(nav, 0, 1.0)
        dates = [q_df["start_date"].iloc[0]] + list(q_df["end_date"])
        ax.plot(dates, nav * 100, label=f"Q{q}", color=QUINTILE_COLORS[q], linewidth=2)

    # Benchmark
    bm = quintile_df.groupby("start_date")["benchmark_net"].first().sort_index()
    bm_nav = (1 + bm).cumprod().values
    bm_nav = np.insert(bm_nav, 0, 1.0)
    bm_dates = [bm.index[0]] + list(quintile_df.groupby("start_date")["end_date"].first().sort_index())
    ax.plot(bm_dates, bm_nav * 100, label="Benchmark", color="black",
            linewidth=1.5, linestyle="--")

    ax.set_title("Cumulative NAV by Quintile (net of transaction costs, base=100)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.set_xlabel("")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "01_quintile_cumulative_returns.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — Average quarterly net return per quintile (bar)
# ─────────────────────────────────────────────────────────────────────────────
def chart_avg_quarterly_return():
    data = summary_df[summary_df["quintile"].apply(lambda x: str(x).isdigit())].copy()
    data["quintile"] = data["quintile"].astype(int)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        [f"Q{q}" for q in data["quintile"]],
        data["avg_quarterly_net"],
        color=[QUINTILE_COLORS[q] for q in data["quintile"]],
        edgecolor="white", linewidth=0.8,
    )
    for bar, val in zip(bars, data["avg_quarterly_net"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=10)

    ax.set_title("Average Quarterly Net Return by Quintile\n(40 periods, net of 0.4% transaction cost)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Avg Quarterly Net Return (%)")
    ax.set_xlabel("Quintile (Q1 = highest factor score)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    fig.tight_layout()
    path = CHARTS / "02_quintile_bar_returns.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — Q1-Q5 spread per period
# ─────────────────────────────────────────────────────────────────────────────
def chart_q1_q5_spread():
    spreads = []
    for s_date in sorted(quintile_df["start_date"].unique()):
        grp = quintile_df[quintile_df["start_date"] == s_date]
        q1r = grp.loc[grp["quintile"] == 1, "net_return"].values
        q5r = grp.loc[grp["quintile"] == 5, "net_return"].values
        if len(q1r) and len(q5r):
            spreads.append({"start_date": s_date, "spread": (q1r[0] - q5r[0]) * 100})

    spread_df = pd.DataFrame(spreads)
    labels = [pd.Timestamp(d).strftime("%b'%y") for d in spread_df["start_date"]]
    colors = ["#2166ac" if v > 0 else "#d73027" for v in spread_df["spread"]]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(range(len(spread_df)), spread_df["spread"], color=colors, edgecolor="white")
    ax.set_xticks(range(len(spread_df)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Q1 − Q5 Spread per Quarter (net return, %)\nBlue = Q1 outperforms, Red = Q5 outperforms",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Q1 − Q5 Net Return (%)")

    wins = (spread_df["spread"] > 0).sum()
    ax.text(0.98, 0.95, f"Q1 wins: {wins}/{len(spread_df)} quarters",
            transform=ax.transAxes, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.tight_layout()
    path = CHARTS / "03_q1_q5_spread_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 4 + IC CSV — Spearman IC per period
# ─────────────────────────────────────────────────────────────────────────────
def chart_ic_analysis():
    ic_rows = []
    for s_date, grp in stock_df.groupby("start_date"):
        grp = grp.dropna(subset=["composite_score", "net_return"])
        if len(grp) < 10:
            continue
        ic, pval = stats.spearmanr(grp["composite_score"], grp["net_return"])
        ic_rows.append({
            "start_date": s_date,
            "end_date":   grp["end_date"].iloc[0],
            "ic":         ic,
            "p_value":    pval,
            "n":          len(grp),
            "significant": pval < 0.05,
        })

    ic_df = pd.DataFrame(ic_rows).sort_values("start_date")

    # Summary stats
    mean_ic  = ic_df["ic"].mean()
    std_ic   = ic_df["ic"].std(ddof=1)
    icir     = mean_ic / std_ic if std_ic > 0 else np.nan
    hit_rate = (ic_df["ic"] > 0).mean()

    ic_df.to_csv(RESULTS / "ic_analysis.csv", index=False)

    labels = [pd.Timestamp(d).strftime("%b'%y") for d in ic_df["start_date"]]
    colors = ["#2166ac" if v > 0 else "#d73027" for v in ic_df["ic"]]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(range(len(ic_df)), ic_df["ic"] * 100, color=colors, edgecolor="white")
    ax.set_xticks(range(len(ic_df)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axhline(0, color="black", linewidth=0.8)

    stats_text = (f"Mean IC: {mean_ic*100:.2f}%\n"
                  f"IC IR: {icir:.3f}\n"
                  f"Hit Rate: {hit_rate*100:.1f}%")
    ax.text(0.02, 0.97, stats_text, transform=ax.transAxes,
            va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))

    ax.set_title("Spearman Information Coefficient (IC) per Quarter\nBlue = factor predicted returns correctly",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("IC (%)")
    fig.tight_layout()
    path = CHARTS / "04_ic_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")
    print(f"  IC Summary — Mean: {mean_ic*100:.2f}%, ICIR: {icir:.3f}, Hit Rate: {hit_rate*100:.1f}%")

    return ic_df


# ─────────────────────────────────────────────────────────────────────────────
# Chart 5 — Factor decomposition (Value / Quality / Low Vol contribution)
# ─────────────────────────────────────────────────────────────────────────────
def chart_factor_decomposition():
    """IC of each dimension score with forward returns."""
    rows = []
    for s_date, grp in stock_df.groupby("start_date"):
        for dim in ["value_score", "quality_score", "momentum_score"]:
            g = grp.dropna(subset=[dim, "net_return"])
            if len(g) < 10:
                continue
            ic, _ = stats.spearmanr(g[dim], g["net_return"])
            rows.append({"start_date": s_date, "dimension": dim, "ic": ic, "n": len(g)})

    decomp_df = pd.DataFrame(rows)
    decomp_df.to_csv(RESULTS / "factor_decomposition.csv", index=False)

    dim_labels = {"value_score": "Value", "quality_score": "Quality", "momentum_score": "Momentum"}
    dim_colors = {"value_score": "#4393c3", "quality_score": "#74c476", "momentum_score": "#fd8d3c"}

    fig, ax = plt.subplots(figsize=FIGSIZE)
    summary = decomp_df.groupby("dimension")["ic"].agg(["mean", "std"]).reset_index()
    summary["label"] = summary["dimension"].map(dim_labels)
    summary["color"] = summary["dimension"].map(dim_colors)

    bars = ax.bar(summary["label"], summary["mean"] * 100,
                  yerr=summary["std"] * 100,
                  color=summary["color"].tolist(),
                  capsize=5, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, summary["mean"] * 100):
        offset = 0.05 if val >= 0 else -0.3
        ax.text(bar.get_x() + bar.get_width()/2, val + offset,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Mean IC by Factor Dimension (±1 std dev)\nSpearman correlation of dimension score with forward returns",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean IC (%)")
    fig.tight_layout()
    path = CHARTS / "05_factor_decomposition.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 6 — Sharpe ratio per quintile
# ─────────────────────────────────────────────────────────────────────────────
def chart_sharpe():
    data = summary_df[summary_df["quintile"].apply(lambda x: str(x).isdigit())].copy()
    data["quintile"] = data["quintile"].astype(int)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        [f"Q{q}" for q in data["quintile"]],
        data["sharpe_ratio"],
        color=[QUINTILE_COLORS[q] for q in data["quintile"]],
        edgecolor="white",
    )
    for bar, val in zip(bars, data["sharpe_ratio"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="Sharpe = 1.0")
    ax.set_title("Annualised Sharpe Ratio by Quintile\n(net of transaction costs, 40 quarterly periods)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_xlabel("Quintile (Q1 = highest factor score)")
    ax.legend()
    fig.tight_layout()
    path = CHARTS / "06_quintile_sharpe.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 7 — Box plot of quarterly returns per quintile
# ─────────────────────────────────────────────────────────────────────────────
def chart_return_distribution():
    q_nets = []
    for s_date, grp in stock_df.groupby("start_date"):
        bm = grp["net_return"].mean()
        for q in range(1, 6):
            q_df = grp[grp["quintile"] == q]
            if not q_df.empty:
                q_nets.append({"quintile": f"Q{q}", "net_return_pct": q_df["net_return"].mean() * 100})

    plot_df = pd.DataFrame(q_nets)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=plot_df, x="quintile", y="net_return_pct",
                palette=[QUINTILE_COLORS[i] for i in range(1, 6)],
                order=[f"Q{i}" for i in range(1, 6)], ax=ax, width=0.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Distribution of Quarterly Net Returns by Quintile\n(one data point per quarter per quintile)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Quarterly Net Return (%)")
    ax.set_xlabel("Quintile (Q1 = highest factor score)")
    fig.tight_layout()
    path = CHARTS / "07_return_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 8 — Cumulative NAV: Q1 vs Q5 vs Benchmark (clean comparison)
# ─────────────────────────────────────────────────────────────────────────────
def chart_nav_q1_q5():
    fig, ax = plt.subplots(figsize=FIGSIZE)

    for q, label, color, lw, ls in [
        (1, "Q1 (Best)",  "#2166ac", 2.5, "-"),
        (5, "Q5 (Worst)", "#d73027", 2.5, "-"),
    ]:
        q_df = quintile_df[quintile_df["quintile"] == q].sort_values("start_date")
        nav  = (1 + q_df["net_return"]).cumprod().values
        nav  = np.insert(nav, 0, 1.0)
        dates = [q_df["start_date"].iloc[0]] + list(q_df["end_date"])
        ax.plot(dates, nav * 100, label=label, color=color, linewidth=lw, linestyle=ls)

    bm = quintile_df.groupby("start_date")["benchmark_net"].first().sort_index()
    bm_nav = (1 + bm).cumprod().values
    bm_nav = np.insert(bm_nav, 0, 1.0)
    bm_dates = [bm.index[0]] + list(quintile_df.groupby("start_date")["end_date"].first().sort_index())
    ax.plot(bm_dates, bm_nav * 100, label="Benchmark (EW Universe)",
            color="black", linewidth=1.5, linestyle="--")

    # Shade periods where Q1 > Q5
    ax.fill_between(bm_dates, 95, 200, alpha=0)  # invisible — just to set y range

    ax.set_title("Q1 vs Q5 vs Benchmark — Cumulative NAV (base=100)\nNet of 0.4% round-trip transaction cost",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "08_cumulative_nav.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Print final report table
# ─────────────────────────────────────────────────────────────────────────────
def print_report_table(ic_df):
    print("\n" + "="*75)
    print("PERFORMANCE SUMMARY TABLE (for report)")
    print("="*75)
    data = summary_df[summary_df["quintile"].apply(lambda x: str(x).isdigit())].copy()
    data["quintile"] = data["quintile"].astype(int)
    print(f"\n{'Quintile':<10} {'Ann.Return%':>12} {'Ann.Vol%':>10} {'Sharpe':>8} {'HitRate%':>10}")
    print("-"*55)
    for _, row in data.iterrows():
        print(f"  Q{int(row['quintile'])}      {row['ann_net_pct']:>10.2f}%  "
              f"{row['ann_vol_pct']:>8.2f}%  {row['sharpe_ratio']:>8.3f}  {row['hit_rate_pct']:>8.1f}%")

    spread_row = summary_df[summary_df["quintile"] == "Q1-Q5 spread"].iloc[0]
    print(f"  Q1-Q5    {spread_row['ann_net_pct']:>10.2f}%")

    print(f"\nIC Analysis (Spearman, composite score vs. forward returns):")
    mean_ic = ic_df["ic"].mean()
    std_ic  = ic_df["ic"].std(ddof=1)
    icir    = mean_ic / std_ic if std_ic > 0 else np.nan
    print(f"  Mean IC:   {mean_ic*100:.3f}%")
    print(f"  IC Std:    {std_ic*100:.3f}%")
    print(f"  IC IR:     {icir:.4f}")
    print(f"  Hit Rate:  {(ic_df['ic'] > 0).mean()*100:.1f}%  ({(ic_df['ic'] > 0).sum()}/{len(ic_df)} periods)")
    print(f"  Sig (p<.05): {ic_df['significant'].sum()}/{len(ic_df)} periods")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Generating charts and analysis...")
    chart_cumulative_returns()
    chart_avg_quarterly_return()
    chart_q1_q5_spread()
    ic_df = chart_ic_analysis()
    chart_factor_decomposition()
    chart_sharpe()
    chart_return_distribution()
    chart_nav_q1_q5()
    print_report_table(ic_df)
    print(f"\nAll charts saved to {CHARTS}")


if __name__ == "__main__":
    main()
