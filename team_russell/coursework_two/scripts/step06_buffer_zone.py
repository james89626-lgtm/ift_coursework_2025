"""Step 10 — Turnover-Constrained Portfolio using Buffer Zone.

Problem: the base model has 29.7% quarterly turnover (~76%/year), which is high
and imposes significant transaction costs in practice.

Solution: Buffer zone (industry standard technique used by MSCI, FTSE Russell, AQR).

How it works:
  - Entry threshold:  top 15% by composite score (stricter than Q1's top 20%)
  - Exit threshold:   bottom of top 25% by composite score (looser than Q1's top 20%)
  - A stock only ENTERS the buffered Q1 if it is in the TOP 15%
  - A stock only EXITS the buffered Q1 if it FALLS BELOW the TOP 25%
  - In the buffer zone (15%-25%): existing members stay, new stocks don't enter

This creates "stickiness" — stocks aren't churned just because they drifted
slightly across the quintile boundary.

Compares:
  - Original Q1 (hard 20% threshold, no buffer)
  - Buffered Q1 (15% entry / 25% exit thresholds)

Key metrics compared:
  - Quarterly turnover rate
  - Portfolio returns (gross and net)
  - Sharpe ratio

Outputs:
  results/buffer_comparison.csv
  results/charts/17_buffer_turnover.png
  results/charts/18_buffer_returns.png

Usage:
    cd team_russell/coursework_one
    poetry run python ../coursework_two/scripts/step10_buffer_portfolio.py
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

# Buffer thresholds
ENTRY_PCT = 0.15   # must be in top 15% to enter buffered Q1
EXIT_PCT  = 0.25   # must fall below top 25% to exit buffered Q1

TC_RT = 0.004      # 0.4% round-trip transaction cost

HOLDING_PERIODS = [
    ("2022-12-31", "2023-03-31"),
    ("2023-03-31", "2023-06-30"),
    ("2023-06-30", "2023-09-30"),
    ("2023-09-30", "2023-12-31"),
    ("2023-12-31", "2024-03-31"),
    ("2024-03-31", "2024-06-30"),
    ("2024-06-30", "2024-09-30"),
    ("2024-09-30", "2024-12-31"),
    ("2024-12-31", "2025-03-31"),
    ("2025-03-31", "2025-06-30"),
    ("2025-06-30", "2025-09-30"),
    ("2025-09-30", "2025-12-31"),
]

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


# ── Load data ─────────────────────────────────────────────────────────────────
def load_scores(engine) -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT TRIM(symbol) AS symbol,
                   period_date,
                   composite_score,
                   quintile
            FROM systematic_equity.factor_values
            WHERE quintile IS NOT NULL
            ORDER BY period_date, composite_score DESC
        """), conn)
    df["period_date"] = pd.to_datetime(df["period_date"])
    return df


def load_stock_returns() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "stock_returns.csv")
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"]   = pd.to_datetime(df["end_date"])
    return df


# ── Build buffered Q1 membership ──────────────────────────────────────────────
def build_buffered_memberships(scores_df: pd.DataFrame) -> dict:
    """
    Returns {period_date: set(symbols)} for the buffered Q1 portfolio.

    First period: use same top 20% as original (no prior membership to buffer from).
    Subsequent periods: apply entry/exit buffer.
    """
    dates = sorted(scores_df["period_date"].unique())
    memberships = {}

    for i, d in enumerate(dates):
        sub = scores_df[scores_df["period_date"] == d].copy()
        n   = len(sub)

        # Rank by score descending (rank 1 = best)
        sub = sub.sort_values("composite_score", ascending=False).reset_index(drop=True)
        sub["rank_pct"] = (sub.index) / n   # 0 = top, 1 = bottom

        if i == 0:
            # First date: use hard 20% threshold (same as original Q1)
            buffered = set(sub[sub["rank_pct"] < 0.20]["symbol"])
        else:
            prev_members = memberships[dates[i - 1]]

            entry_pool = set(sub[sub["rank_pct"] < ENTRY_PCT]["symbol"])
            stay_pool  = set(sub[sub["rank_pct"] < EXIT_PCT]["symbol"])

            # Existing members stay if still in stay_pool
            continuing = prev_members & stay_pool
            # New entries only from entry_pool (not previously in portfolio)
            new_entries = entry_pool - prev_members

            # Cap size: aim for roughly the same size as original Q1
            target_size = round(n * 0.20)
            buffered = continuing | new_entries

            # If too large, trim by removing lowest-scoring members
            if len(buffered) > target_size * 1.3:
                ranked = sub[sub["symbol"].isin(buffered)].sort_values("composite_score", ascending=False)
                buffered = set(ranked.head(target_size)["symbol"])

        memberships[d] = buffered

    return memberships


# ── Compute portfolio returns ─────────────────────────────────────────────────
def compute_portfolio_returns(memberships: dict, stock_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start_str, end_str in HOLDING_PERIODS:
        s = pd.Timestamp(start_str)
        e = pd.Timestamp(end_str)

        members = memberships.get(s, set())
        if not members:
            continue

        period_stocks = stock_returns[
            (stock_returns["start_date"] == s) & (stock_returns["end_date"] == e)
        ]
        q1_stocks = period_stocks[period_stocks["symbol"].isin(members)]

        if q1_stocks.empty:
            continue

        gross = q1_stocks["gross_return"].mean()
        net   = gross - TC_RT
        bm    = period_stocks["gross_return"].mean() - TC_RT

        rows.append({
            "start_date":    s,
            "end_date":      e,
            "n_stocks":      len(q1_stocks),
            "gross_return":  gross,
            "net_return":    net,
            "benchmark_net": bm,
        })

    return pd.DataFrame(rows)


# ── Compute turnover ──────────────────────────────────────────────────────────
def compute_turnover(memberships: dict) -> pd.DataFrame:
    dates = sorted(memberships.keys())
    rows = []
    for i in range(len(dates) - 1):
        d_from = dates[i]
        d_to   = dates[i + 1]
        s_from = memberships[d_from]
        s_to   = memberships[d_to]

        exits   = s_from - s_to
        entries = s_to   - s_from
        avg     = (len(s_from) + len(s_to)) / 2
        to_rate = (len(exits) + len(entries)) / (2 * avg) * 100 if avg > 0 else 0

        rows.append({
            "from_date":     d_from,
            "to_date":       d_to,
            "exits":         len(exits),
            "entries":       len(entries),
            "turnover_rate": round(to_rate, 1),
        })
    return pd.DataFrame(rows)


# ── Summary stats ─────────────────────────────────────────────────────────────
def summary_stats(ret_df: pd.DataFrame, label: str) -> dict:
    avg_q  = ret_df["net_return"].mean()
    std_q  = ret_df["net_return"].std(ddof=1)
    ann    = (1 + avg_q) ** 4 - 1
    vol    = std_q * np.sqrt(4)
    sharpe = ann / vol if vol > 0 else np.nan
    cum    = (1 + ret_df["net_return"]).prod() - 1
    return {"label": label, "ann_return": ann, "ann_vol": vol,
            "sharpe": sharpe, "cumulative": cum}


# ── Charts ────────────────────────────────────────────────────────────────────
def chart_turnover_comparison(orig_to: pd.DataFrame, buf_to: pd.DataFrame):
    x = np.arange(len(orig_to))
    width = 0.38
    labels = [r["from_date"].strftime("%b'%y") for _, r in orig_to.iterrows()]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, orig_to["turnover_rate"], width,
           label=f"Original (avg {orig_to['turnover_rate'].mean():.1f}%)",
           color="#d73027", edgecolor="white", alpha=0.85)
    ax.bar(x + width / 2, buf_to["turnover_rate"], width,
           label=f"Buffered (avg {buf_to['turnover_rate'].mean():.1f}%)",
           color="#2166ac", edgecolor="white", alpha=0.85)

    ax.axhline(orig_to["turnover_rate"].mean(), color="#d73027",
               linewidth=1.2, linestyle="--", alpha=0.6)
    ax.axhline(buf_to["turnover_rate"].mean(), color="#2166ac",
               linewidth=1.2, linestyle="--", alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Turnover Rate (%)")
    ax.set_title("Q1 Portfolio Turnover: Original vs Buffered\n"
                 f"Buffer zone: entry < top 15%, exit only if below top 25%",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    fig.tight_layout()
    path = CHARTS / "17_buffer_turnover.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


def chart_returns_comparison(orig_df: pd.DataFrame, buf_df: pd.DataFrame):
    nav_orig = np.insert((1 + orig_df["net_return"]).cumprod().values, 0, 1.0)
    nav_buf  = np.insert((1 + buf_df["net_return"]).cumprod().values, 0, 1.0)
    nav_bm   = np.insert((1 + orig_df["benchmark_net"]).cumprod().values, 0, 1.0)

    dates = [orig_df["start_date"].iloc[0]] + list(orig_df["end_date"])

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, nav_orig * 100, label="Original Q1 (hard 20%)",
            color="#d73027", linewidth=2.0, linestyle="--")
    ax.plot(dates, nav_buf * 100, label="Buffered Q1 (15%/25% zone)",
            color="#2166ac", linewidth=2.5)
    ax.plot(dates, nav_bm * 100, label="Benchmark (EW Universe)",
            color="black", linewidth=1.5, linestyle=":")

    ax.axhline(100, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title("Cumulative NAV: Original vs Buffered Q1 (base=100)\n"
                 "Net of 0.4% round-trip transaction cost",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("NAV (base 100)")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    fig.tight_layout()
    path = CHARTS / "18_buffer_returns.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    engine = create_engine(
        f"postgresql+psycopg2://{PG['user']}:{PG['password']}"
        f"@{PG['host']}:{PG['port']}/{PG['database']}"
    )

    print("Loading composite scores...")
    scores_df = load_scores(engine)
    print(f"  {len(scores_df)} rows across {scores_df['period_date'].nunique()} dates")

    print("Loading stock returns...")
    stock_ret = load_stock_returns()

    # ── Build buffered memberships ────────────────────────────────────────────
    print("Building buffered Q1 memberships...")
    buf_memberships = build_buffered_memberships(scores_df)

    # Original memberships (hard quintile 1)
    orig_memberships = {}
    for d in sorted(scores_df["period_date"].unique()):
        orig_memberships[d] = set(
            scores_df[(scores_df["period_date"] == d) & (scores_df["quintile"] == 1)]["symbol"]
        )

    # ── Turnover comparison ───────────────────────────────────────────────────
    orig_to = compute_turnover(orig_memberships)
    buf_to  = compute_turnover(buf_memberships)

    print(f"\n{'='*65}")
    print("TURNOVER COMPARISON: ORIGINAL vs BUFFERED")
    print(f"{'='*65}")
    print(f"\n{'Transition':<30} {'Original':>10} {'Buffered':>10} {'Reduction':>10}")
    print("-"*62)
    for (_, oi), (_, bi) in zip(orig_to.iterrows(), buf_to.iterrows()):
        label = f"{oi['from_date'].strftime('%Y-%m-%d')} → {oi['to_date'].strftime('%Y-%m-%d')}"
        reduction = oi["turnover_rate"] - bi["turnover_rate"]
        print(f"  {label:<28} {oi['turnover_rate']:>8.1f}%  {bi['turnover_rate']:>8.1f}%  {reduction:>+8.1f}%")

    avg_orig = orig_to["turnover_rate"].mean()
    avg_buf  = buf_to["turnover_rate"].mean()
    ann_orig = (1 - (1 - avg_orig / 100) ** 4) * 100
    ann_buf  = (1 - (1 - avg_buf  / 100) ** 4) * 100

    print(f"\n  Avg quarterly: {avg_orig:.1f}% → {avg_buf:.1f}%  (reduction: {avg_orig-avg_buf:+.1f}pp)")
    print(f"  Implied annual: ~{ann_orig:.0f}% → ~{ann_buf:.0f}%")

    # ── Return comparison ─────────────────────────────────────────────────────
    print("\nComputing portfolio returns...")
    orig_ret = compute_portfolio_returns(orig_memberships, stock_ret)
    buf_ret  = compute_portfolio_returns(buf_memberships, stock_ret)

    s_orig = summary_stats(orig_ret, "Original Q1")
    s_buf  = summary_stats(buf_ret,  "Buffered Q1")

    print(f"\n{'='*65}")
    print("RETURN COMPARISON: ORIGINAL vs BUFFERED Q1")
    print(f"{'='*65}")
    print(f"\n{'Strategy':<22} {'Ann.Return':>12} {'Ann.Vol':>10} {'Sharpe':>8} {'3yr Cum':>10}")
    print("-"*65)
    for s in [s_orig, s_buf]:
        print(f"  {s['label']:<20} {s['ann_return']*100:>10.2f}%  "
              f"{s['ann_vol']*100:>8.2f}%  {s['sharpe']:>8.3f}  "
              f"{s['cumulative']*100:>8.2f}%")

    print(f"\n  Return difference: {(s_buf['ann_return']-s_orig['ann_return'])*100:+.2f}% p.a.")
    print(f"  Sharpe difference: {s_buf['sharpe']-s_orig['sharpe']:+.3f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    comparison_rows = []
    for (_, oi), (_, bi) in zip(orig_to.iterrows(), buf_to.iterrows()):
        comparison_rows.append({
            "from_date":        oi["from_date"],
            "to_date":          oi["to_date"],
            "orig_turnover":    oi["turnover_rate"],
            "buf_turnover":     bi["turnover_rate"],
            "orig_net_return":  orig_ret[orig_ret["start_date"] == oi["from_date"]]["net_return"].values[0]
                                if len(orig_ret[orig_ret["start_date"] == oi["from_date"]]) else np.nan,
            "buf_net_return":   buf_ret[buf_ret["start_date"] == bi["from_date"]]["net_return"].values[0]
                                if len(buf_ret[buf_ret["start_date"] == bi["from_date"]]) else np.nan,
        })
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(RESULTS / "buffer_comparison.csv", index=False)
    print(f"\n  Saved buffer_comparison.csv")

    print("\nGenerating charts...")
    chart_turnover_comparison(orig_to, buf_to)
    chart_returns_comparison(orig_ret, buf_ret)

    print(f"\nDone. All outputs saved to {RESULTS}")


if __name__ == "__main__":
    main()
