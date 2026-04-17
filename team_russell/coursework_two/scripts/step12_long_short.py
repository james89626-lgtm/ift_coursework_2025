"""Step 7 — Long-Short Portfolio Backtest.

Constructs a dollar-neutral long-short portfolio:
  LONG  Q1 (top 20% composite score) — equal weighted
  SHORT Q5 (bottom 20% composite score) — equal weighted

Transaction costs:
  Long leg:  0.4% round-trip (same as long-only)
  Short leg: 0.4% round-trip + 0.5% annualised stock borrow cost
             = 0.4% + 0.125% per quarter = 0.525% per quarter

Long-short return = Long Q1 net return - Short Q5 net return
  (if Q1 > Q5: positive — factor worked)
  (if Q1 < Q5: negative — factor did not work)

Also computes:
  - Long-only Q1 vs benchmark (for comparison)
  - Market-neutral return (long-short is independent of market direction)

Outputs:
  results/long_short_returns.csv
  results/charts/09_long_short_cumulative.png
  results/charts/10_long_short_vs_longonly.png
  results/charts/11_long_short_per_period.png

Usage:
    cd team_russell/coursework_two
    poetry run python scripts/step7_long_short_backtest.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).parent.parent
RESULTS = BASE / "results"
CHARTS  = BASE / "results" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

QUINTILE_CSV = RESULTS / "quintile_returns.csv"

# ── Config ────────────────────────────────────────────────────────────────────
# Stock borrow cost for short leg: ~2% per year = 0.5% per quarter
BORROW_COST_PER_QUARTER = 0.005

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

# ── Load data ─────────────────────────────────────────────────────────────────
quintile_df = pd.read_csv(QUINTILE_CSV)
quintile_df["start_date"] = pd.to_datetime(quintile_df["start_date"])
quintile_df["end_date"]   = pd.to_datetime(quintile_df["end_date"])

periods = sorted(quintile_df["start_date"].unique())

# ── Build long-short returns ──────────────────────────────────────────────────
rows = []
for s_date in periods:
    grp = quintile_df[quintile_df["start_date"] == s_date]
    e_date = grp["end_date"].iloc[0]

    q1 = grp[grp["quintile"] == 1]
    q5 = grp[grp["quintile"] == 5]

    if q1.empty or q5.empty:
        continue

    q1_gross = q1["gross_return"].iloc[0]
    q5_gross = q5["gross_return"].iloc[0]
    bm_gross = grp["benchmark_gross"].iloc[0]

    # Long Q1: buy at start, sell at end → pay round-trip cost
    q1_net = q1_gross - 0.004

    # Short Q5: sell (borrow) at start, buy back at end
    #   Profit = -(Q5 gross return) − borrow cost − round-trip cost
    q5_short_net = -q5_gross - BORROW_COST_PER_QUARTER - 0.004

    # Long-short return (dollar neutral: $1 long, $1 short)
    ls_return = (q1_net + q5_short_net) / 2

    # Long-only Q1 net (for comparison)
    q1_long_only = q1_net

    # Benchmark net
    bm_net = bm_gross - 0.004

    rows.append({
        "start_date":     s_date,
        "end_date":       e_date,
        "q1_gross":       q1_gross,
        "q5_gross":       q5_gross,
        "q1_net":         q1_net,
        "q5_short_net":   q5_short_net,
        "ls_return":      ls_return,
        "q1_long_only":   q1_long_only,
        "benchmark_net":  bm_net,
        "q1_beats_q5":    q1_gross > q5_gross,
    })

ls_df = pd.DataFrame(rows)

# ── Summary stats ─────────────────────────────────────────────────────────────
def annualise(q_return, n_periods_per_year=4):
    return (1 + q_return) ** n_periods_per_year - 1

avg_ls      = ls_df["ls_return"].mean()
std_ls      = ls_df["ls_return"].std(ddof=1)
ann_ls      = annualise(avg_ls)
ann_vol_ls  = std_ls * np.sqrt(4)
sharpe_ls   = ann_ls / ann_vol_ls if ann_vol_ls > 0 else np.nan
hit_rate_ls = (ls_df["ls_return"] > 0).mean()

avg_lo      = ls_df["q1_long_only"].mean()
std_lo      = ls_df["q1_long_only"].std(ddof=1)
ann_lo      = annualise(avg_lo)
ann_vol_lo  = std_lo * np.sqrt(4)
sharpe_lo   = ann_lo / ann_vol_lo if ann_vol_lo > 0 else np.nan
hit_rate_lo = (ls_df["q1_long_only"] > 0).mean()

print("\n" + "="*65)
print("LONG-SHORT vs LONG-ONLY COMPARISON")
print("="*65)
print(f"\n{'Strategy':<25} {'Ann.Return':>12} {'Ann.Vol':>10} {'Sharpe':>8} {'HitRate':>9}")
print("-"*65)
print(f"  Long-Short (Q1-Q5)   {ann_ls*100:>10.2f}%  {ann_vol_ls*100:>8.2f}%  "
      f"{sharpe_ls:>8.3f}  {hit_rate_ls*100:>7.1f}%")
print(f"  Long-Only Q1         {ann_lo*100:>10.2f}%  {ann_vol_lo*100:>8.2f}%  "
      f"{sharpe_lo:>8.3f}  {hit_rate_lo*100:>7.1f}%")

print(f"\nLong-Short period detail:")
print(f"{'Period':<28} {'Q1':>7} {'Q5':>7} {'L-S':>8} {'Result':>8}")
print("-"*57)
for _, row in ls_df.iterrows():
    result = "✓ WORKS" if row["ls_return"] > 0 else "✗ FAILS"
    print(f"  {row['start_date'].strftime('%Y-%m-%d')} → "
          f"{row['end_date'].strftime('%Y-%m-%d')}  "
          f"{row['q1_gross']*100:>5.2f}%  {row['q5_gross']*100:>5.2f}%  "
          f"{row['ls_return']*100:>6.2f}%  {result}")

print(f"\nLong-Short summary:")
print(f"  Works in: {(ls_df['ls_return'] > 0).sum()}/{len(ls_df)} quarters")
print(f"  Best quarter:  {ls_df['ls_return'].max()*100:.2f}%")
print(f"  Worst quarter: {ls_df['ls_return'].min()*100:.2f}%")
print(f"  Max drawdown:  {((ls_df['ls_return'] + 1).cumprod().cummax() - (ls_df['ls_return'] + 1).cumprod()).max()*100:.2f}%")

# Save CSV
ls_df.to_csv(RESULTS / "long_short_returns.csv", index=False)

# ── Chart 9 — Cumulative NAV: Long-Short vs Long-Only vs Benchmark ────────────
def chart_ls_cumulative():
    nav_ls = np.insert((1 + ls_df["ls_return"]).cumprod().values, 0, 1.0)
    nav_lo = np.insert((1 + ls_df["q1_long_only"]).cumprod().values, 0, 1.0)
    nav_bm = np.insert((1 + ls_df["benchmark_net"]).cumprod().values, 0, 1.0)

    dates = [ls_df["start_date"].iloc[0]] + list(ls_df["end_date"])

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, nav_ls * 100, label="Long-Short (Q1 long, Q5 short)",
            color="#6a3d9a", linewidth=2.5)
    ax.plot(dates, nav_lo * 100, label="Long-Only Q1",
            color="#2166ac", linewidth=2.0, linestyle="--")
    ax.plot(dates, nav_bm * 100, label="Benchmark (EW Universe)",
            color="black", linewidth=1.5, linestyle=":")

    ax.axhline(100, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title("Cumulative NAV: Long-Short vs Long-Only vs Benchmark (base=100)\n"
                 "Net of transaction costs + 0.5% p.a. stock borrow cost on short leg",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "09_long_short_cumulative.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Saved {path.name}")


# ── Chart 10 — Long-Short return per period (bar) ────────────────────────────
def chart_ls_per_period():
    labels = [r["start_date"].strftime("%b'%y") for _, r in ls_df.iterrows()]
    colors = ["#6a3d9a" if v > 0 else "#d73027" for v in ls_df["ls_return"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(ls_df)), ls_df["ls_return"] * 100,
           color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(ls_df)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axhline(0, color="black", linewidth=0.8)

    wins = (ls_df["ls_return"] > 0).sum()
    ax.text(0.98, 0.97,
            f"Works: {wins}/{len(ls_df)} quarters\nAnn. Return: {ann_ls*100:.2f}%\nSharpe: {sharpe_ls:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))

    ax.set_title("Long-Short Return per Quarter\n"
                 "Purple = factor worked (Q1 > Q5), Red = factor failed",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Long-Short Net Return (%)")
    fig.tight_layout()
    path = CHARTS / "10_long_short_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Chart 11 — Q1 vs Q5 gross returns per period (grouped bar) ───────────────
def chart_q1_q5_grouped():
    x = np.arange(len(ls_df))
    width = 0.35
    labels = [r["start_date"].strftime("%b'%y") for _, r in ls_df.iterrows()]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width/2, ls_df["q1_gross"] * 100, width,
           label="Q1 (Long)", color="#2166ac", edgecolor="white")
    ax.bar(x + width/2, ls_df["q5_gross"] * 100, width,
           label="Q5 (Short target)", color="#d73027", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Q1 vs Q5 Gross Returns per Quarter\n"
                 "Long-Short works when Q1 bar > Q5 bar",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Gross Return (%)")
    ax.legend()
    fig.tight_layout()
    path = CHARTS / "11_long_short_per_period.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


chart_ls_cumulative()
chart_ls_per_period()
chart_q1_q5_grouped()
print(f"\nAll long-short results saved to {RESULTS}")
