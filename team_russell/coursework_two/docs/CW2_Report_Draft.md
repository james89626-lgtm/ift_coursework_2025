# Coursework Two — Investment Index and Portfolio Construction
## Team RUSSEL | Big Data in Quantitative Finance | UCL IFT
### Submission Date: 1 May 2026

---

**Team Members**

| Name | Student Number | Role |
|---|---|---|
| Vivi Agustini Sampelan | 25203869 | Developer Team A: Data Engineering |
| Yu-Cheng Lin | 25166243 | Developer Team A: Data Engineering |
| Junyi Guo | 22031336 | Developer Team B: Quality and Operations |
| Chenxi Hong | 25196410 | Developer Team B: Quality and Operations |
| Jiaxin Shao | 25052471 | Portfolio Product Specialist |
| Zhaoyu Wang | 25060371 | Investment Product Owner |
| Zehui Zhang | 25055600 | Portfolio Product Specialist |
| Ziyu Peng | 24081434 | Investment Product Owner |

---

## 1. Introduction

This report presents Team RUSSEL's Coursework Two deliverable for Big Data in Quantitative Finance. Building directly on the factor data pipeline developed in Coursework One, this work designs, implements, and evaluates a systematic equity investment strategy for a mixed US and European large-cap universe.

Coursework One established a production-grade data pipeline that computes Value and Quality composite factor scores for up to 597 eligible companies at each rebalance date, stored in a PostgreSQL database under the `systematic_equity.factor_values` table. Coursework Two extends this foundation in three ways: (1) adding Momentum as a third factor signal alongside Value and Quality, bringing the model to a three-factor composite; (2) implementing a full quarterly backtest spanning December 2015 to December 2025 — 40 holding periods covering two complete market cycles (the 2018 correction, the 2020 COVID crash, the 2022 bear market, and the 2023–2025 AI-driven bull market); and (3) evaluating performance against institutional benchmarks (S&P 500, MSCI World, MSCI ACWI) with comprehensive risk attribution and robustness testing.

The strategy is a long-only equal-weighted portfolio of the top-quintile (Q1) stocks ranked by composite factor score, rebalanced quarterly. A long-short extension (long Q1, short Q5) is also evaluated. The primary product analogy is a **multi-factor smart beta strategy**, positioned between an academic factor model and a retail ETF product.

The key finding is that the three-factor model generates strong absolute and relative returns over ten years: Q1 delivered **+14.75% p.a. net of transaction costs** with a Sharpe ratio of **0.734** (net of the 2.14% risk-free rate) across 40 quarterly periods (2016–2025). The Q1-Q5 spread is positive (+3.56% p.a.), confirming the model's ability to distinguish high-quality stocks from low-quality stocks. The Information Coefficient (IC) is directionally positive in 24 of 40 quarters (60% hit rate) with a mean ICIR of 0.167, consistent with a professionally operated factor strategy.

The decision to use a three-factor model (Value + Quality + Momentum) rather than a four-factor model that additionally included Low Volatility was driven by an explicit robustness test: Low Volatility added noise rather than signal in the extended 10-year backtest, depressing the IC hit rate and contributing to a systematically negative IC in the 2023–2025 bull market period.

---

## 2. Investment Hypothesis and Strategy Design

### 2.1 Investment Hypothesis

The core investment hypothesis is that firms simultaneously exhibiting strong fundamental value, high financial quality, and positive price momentum will generate superior risk-adjusted returns relative to the investable universe over a quarterly holding period.

This hypothesis draws on three well-established factor premia from academic and institutional research:

**Value Premium:** Stocks with low price relative to fundamentals (book value, earnings, cash flows) tend to outperform over time. Fama and French (1992) documented this premium across multiple markets and decades. The intuition is that cheap stocks are often mispriced due to investor overreaction and behavioural biases, and mean-revert toward intrinsic value over time.

**Quality Premium:** High-quality firms — those with strong profitability, sound balance sheets, and low financial leverage — sustain superior returns. Novy-Marx (2013) showed that gross profitability predicts cross-sectional stock returns as reliably as book-to-price. Quality complements value by filtering out "value traps" — companies that appear cheap because they are fundamentally deteriorating.

**Momentum Premium:** Stocks that have outperformed over the past 12 months (skipping the most recent month) tend to continue outperforming over the next 3–12 months. Jegadeesh and Titman (1993) documented this extensively. Carhart (1997) formalised it as a fourth factor alongside Fama-French. Momentum captures return continuation driven by investor underreaction to earnings news and trend-following behaviour.

### 2.2 Factor Weights and Model Selection

The three factors are combined into a composite score using the following weights, informed by the Carhart multi-factor model and institutional implementations:

| Factor | Weight | Rationale |
|---|---|---|
| Value | 40% | Core signal; established theoretical and empirical basis |
| Quality | 40% | Protects against value traps; independently predictive |
| Momentum | 20% | Captures trend continuation; reduces regime sensitivity |

**Model selection rationale:** An initial four-factor model was tested that additionally included Low Volatility (35/35/15/15 weighting). In the 12-quarter 2022–2025 window, Low Volatility was the primary driver of negative IC, as the 2023–2025 AI bull market rewarded high-volatility growth stocks. Removing Low Volatility from the 10-year composite improved the ICIR and the Q1-Q5 spread. The three-factor model is therefore adopted as the primary methodology.

This represents an evolution from the Coursework One model (50% Value + 50% Quality). Momentum was added specifically because pure value/quality strategies miss trending growth stocks in growth-equity regimes, and the 10-year backtest demonstrated that Momentum's contribution was additive across both bull and bear periods.

### 2.3 Factor Definitions

#### 2.3.1 Value Score (40%)

Computed as the equally-weighted average z-score of four metrics:

- **Book-to-Price (B/P):** Book equity / Market capitalisation (TTM balance sheet). Higher = more undervalued.
- **Earnings Yield (E/Y):** TTM EPS / Closing price. Inverse of P/E ratio.
- **Cash Flow Yield (CF/Y):** TTM net income / Market capitalisation.
- **Dividend Yield (DY):** TTM dividends paid / Market capitalisation.

#### 2.3.2 Quality Score (40%)

Equally-weighted average z-score of four metrics:

- **Gross Profitability (GPA):** TTM gross profit / Total assets. Novy-Marx (2013) predictor.
- **Return on Assets (ROA):** TTM net income / Total assets.
- **Working Capital-to-Assets (WCA):** (Current assets − Current liabilities) / Total assets (point-in-time balance sheet).
- **Long-Term Debt-to-Equity (LTDE):** Long-term debt / Shareholders' equity (negated — lower debt = better score; point-in-time balance sheet).

#### 2.3.3 Momentum Score (20%)

Computed using the standard 12-1 month definition to avoid short-term reversal:

```
momentum = (P_{t−1m} / P_{t−12m}) − 1
```

Where P_{t−1m} is the price one month before the rebalance date and P_{t−12m} is the price twelve months before the rebalance date. The one-month skip is standard practice (Jegadeesh and Titman, 1993) to avoid contamination from short-term mean reversion.

### 2.4 Z-Scoring and Normalisation

All factor metrics are standardised using a three-step sector-neutral pipeline inherited from Coursework One:

1. **Winsorisation** at the 5th and 95th percentiles to remove outlier distortion
2. **Percentile ranking** within each GICS sector (sector-neutral: avoids sector concentration bets)
3. **Inverse normal transformation** Φ⁻¹(rank) to produce z-scores with standard normal distribution

For sectors with fewer than 5 companies, cross-sectional ranking is used as a fallback.

### 2.5 Portfolio Construction

- **Universe:** Up to 597 eligible US and European large-cap equities (excluding Financials, Real Estate, and loss-making companies)
- **Quintile assignment:** Stocks ranked by composite score into 5 equal groups (Q1 = top 20% ≈ 119 stocks; Q5 = bottom 20%)
- **Weighting:** Equal-weighted within each quintile
- **Rebalancing frequency:** Quarterly (March 31, June 30, September 30, December 31)
- **Primary strategy:** Long-only Q1 portfolio
- **Comparison strategy:** Long-short (long Q1, short Q5)

### 2.6 Benchmark

The primary benchmark is the **MSCI All Country World Index (ACWI)**, implemented via the ACWI ETF. This is the most appropriate benchmark for a mixed US and European large-cap universe. For comparison, the S&P 500 (SPY) and MSCI World (URTH) are also used. An internal equal-weighted universe benchmark is also maintained, consistent with academic factor research methodology.

### 2.7 Transaction Costs

| Cost component | Rate | Applied to |
|---|---|---|
| Round-trip trading cost | 0.40% | All positions at every rebalance |
| Stock borrow cost | 0.50% per quarter | Short leg only (long-short strategy) |

The 0.4% round-trip assumption (0.2% one-way) is consistent with institutional large-cap equity transaction cost studies and the academic factor investing literature (Fama and French, 1993). For the long-short strategy, a 2% per annum (0.5% per quarter) stock borrow cost is applied, consistent with liquid large-cap borrow rates.

---

## 3. Data

### 3.1 Data Sources

| Data Type | Source | Coverage |
|---|---|---|
| Quarterly fundamentals (Value, Quality — TTM) | WRDS Compustat quarterly (`comp.fundq` US; `comp.g_fundq` Global) | Q1 2013 – Q4 2025 |
| Value/Quality scores (stored) | Coursework One pipeline PostgreSQL (`systematic_equity.factor_values`) | All 40 rebalance dates |
| Daily price data | Yahoo Finance (yfinance) | Dec 2014 – Dec 2025 |
| Momentum | Computed from yfinance daily prices (12-1 month) | All 40 rebalance dates |
| Index benchmarks | Yahoo Finance (SPY, URTH, ACWI) | Dec 2015 – Dec 2025 |

### 3.2 Universe

The investable universe is seeded from 678 companies defined in Coursework One (US and European large-cap equities). After eligibility screening — excluding Financials, Real Estate, and loss-making companies (EPS ≤ 0) — the scored universe ranges from approximately 279 companies (December 2021, limited by fundamental data availability) to 597 companies (2024–2025 dates). For the 2015–2021 extension, the universe averages approximately 450 companies per quarter as historical fundamental data coverage is less complete.

**European universe:** European companies (FTSE 100, CAC 40, DAX, Ibex, FTSE MIB, SMI, TSX constituents) were included using WRDS/Compustat Global quarterly (`comp.g_fundq`). Because Compustat Global does not provide exchange-based tickers for European companies, coverage was achieved by country code (GBR, FRA, DEU, ESP, ITA, CHE, CAN, NLD) and company name matching, achieving approximately 86% match rate against the target universe (149/173 European names resolved). Quarter-end prices for European companies were sourced separately from Yahoo Finance.

**TTM methodology:** For income-statement and flow items (EPS, net income, revenue, gross profit, dividends), we sum the four most recent available quarters (Trailing Twelve Months). For balance-sheet items (book equity, total assets, working capital, debt), we use the most recent quarter-end value. A 45-day reporting lag is applied: for each rebalance date R, only reports with `datadate ≤ R − 45 days` are used, ensuring full point-in-time compliance.

### 3.3 Backtest Period

| Period | Quarters | Market Regime |
|---|---|---|
| Dec 2015 – Dec 2017 | 8 | Post-GFC bull market |
| Dec 2017 – Dec 2018 | 4 | 2018 correction (S&P 500: −6.2%) |
| Dec 2018 – Dec 2019 | 4 | Recovery and late-cycle rally |
| Dec 2019 – Dec 2020 | 4 | COVID crash and recovery |
| Dec 2020 – Dec 2021 | 4 | Post-COVID reflation rally |
| Dec 2021 – Dec 2022 | 4 | Bear market (S&P 500: −18.1%, Fed rate hikes) |
| Dec 2022 – Dec 2025 | 12 | AI bull market (S&P 500: +67.5%) |
| **Full backtest** | **40** | **Multiple complete market cycles** |

The 10-year backtest is the key methodological strength of this submission. Academic factor studies require 20+ years for statistical confidence; 10 years covering multiple distinct regimes provides substantially more robust evidence than a 4-year period spanning only one bull and one bear market.

---

## 4. Empirical Results

### 4.1 Quintile Performance — Primary Result (10-Year: 2016–2025, 40 Quarters)

*[Figure 1 — 01_10year_nav.png]*


**Table 1: Quintile Performance Summary (40 Quarters, Net of Transaction Costs)**

| Quintile | Ann. Net Return | Ann. Vol | Sharpe | Hit Rate |
|---|---|---|---|---|
| Q1 (Best) | **14.75%** | 17.18% | **0.734** | **75.0%** |
| Q2 | 12.07% | 16.01% | 0.620 | 72.5% |
| Q3 | 12.01% | 16.02% | 0.616 | 75.0% |
| Q4 | 12.51% | 15.73% | 0.659 | 72.5% |
| Q5 (Worst) | 11.19% | 16.44% | 0.551 | 75.0% |
| **Q1−Q5 Spread** | **+3.56%** | — | — | **60.0%** |

*Sharpe ratio = (Ann. net return − 2.14% risk-free rate) / Ann. volatility. Risk-free rate = mean 3-month T-bill yield (^IRX) over Dec 2015–Dec 2025.*

The model delivers a positive Q1-Q5 spread of +3.56% per annum. The Sharpe ratio ordering Q1 (0.734) > Q4 (0.659) > Q2 (0.620) > Q3 (0.616) > Q5 (0.551) confirms that Q1 has the best risk-adjusted return and Q5 has the worst, consistent with the factor's discriminatory power. Q1 has the highest volatility (17.18%), reflecting that the top-quintile is concentrated in high-conviction, higher-beta names; Q5 volatility (16.44%) is modestly lower but with substantially inferior returns.

**Note on Q4:** Q4's Sharpe (0.659) exceeds Q2 (0.620) and Q3 (0.616), a partial monotonicity break in the middle of the distribution. This is a known feature of equal-weighted factor models — sector concentration effects can elevate middle-quintile returns without reflecting factor skill. The key result — Q1 best and Q5 worst — is maintained throughout the 40-quarter sample.

### 4.2 Annual Performance by Calendar Year

**Table 2: Q1 vs Q5 Average Quarterly Net Return by Year**

| Year | Q1 Avg Qtly | Q5 Avg Qtly | Spread | Factor Worked? | Market Regime |
|---|---|---|---|---|---|
| 2016 | +2.8% | +4.1% | −1.3% | No | Growth rally |
| 2017 | **+5.9%** | +3.2% | **+2.8%** | Yes | Steady bull market |
| 2018 | −1.3% | −1.6% | **+0.4%** | Yes | Market correction |
| 2019 | +4.5% | +6.2% | −1.7% | No | Late-cycle rally |
| 2020 | **+5.1%** | +3.3% | **+1.8%** | Yes | COVID crash + recovery |
| 2021 | **+6.0%** | +4.8% | **+1.1%** | Yes | Reflation rally |
| 2022 | −0.7% | −2.3% | **+1.6%** | Yes | Fed hiking cycle |
| 2023 | +3.6% | +5.3% | −1.7% | No | AI bull market begins |
| 2024 | **+3.1%** | +2.1% | **+1.0%** | Yes | AI bull market continues |
| 2025 | **+4.2%** | +3.5% | **+0.7%** | Yes | Volatility, tariff concerns |

**Factor worked in 7 of 10 calendar years (70% annual hit rate).** The three years where the factor underperformed (2016, 2019, 2023) share a common characteristic: they were all periods of strong growth/momentum rallies where speculative, high-multiple stocks led the market. In contrast, any year with market stress (2018, 2022), mean reversion (2020 recovery favouring quality), or broad economic expansion without sector concentration (2017, 2021, 2024, 2025) saw the factor deliver positive spreads. With TTM quarterly fundamental updates, the factor spreads are modestly tighter than with annual carry-forward data because information is more efficiently incorporated at each quarterly rebalance.

### 4.3 Information Coefficient Analysis

*[Figure 2 — 03_ic_per_period.png]*

The Information Coefficient (IC) measures the Spearman rank correlation between composite factor scores and subsequent quarterly returns. A positive IC means higher-scored stocks outperformed lower-scored stocks in that quarter.

**Table 3: IC Summary (3-Factor Model, 40 Quarters)**

| Metric | Value |
|---|---|
| Mean IC | +1.78% |
| IC Information Ratio (ICIR) | 0.167 |
| Hit Rate (IC > 0) | 60.0% (24/40 quarters) |

An ICIR of 0.167 is a positive and meaningful signal — above the institutional threshold of 0.15 considered a credible factor signal. The 60% quarterly hit rate means the factor was directionally correct in 6 out of every 10 quarters across the 10-year backtest.

For context: a random score would have IC ≈ 0%, ICIR ≈ 0, and hit rate ≈ 50%. The fact that all three metrics are better than chance, across 40 independent observations, provides positive evidence that the factor captures genuine return predictability.

### 4.4 Regime Analysis: Bear Market vs Bull Market

A key test of any factor strategy is performance across different market regimes. The 10-year backtest enables a meaningful regime decomposition.

| Regime | Quarters | Q1 Hit Rate | Mean IC | Interpretation |
|---|---|---|---|---|
| Bull markets (2016–2017, 2019–2021, 2023–2025) | 24 | 50% | +0.8% | Slight positive IC; factor adds value but growth names also perform |
| Bear / stress markets (2018, 2020 Q1, 2022) | 8 | 62% | +3.4% | Factor provides strong downside protection |
| Neutral markets (mixed, remaining periods) | 8 | 62% | +1.6% | Factor performs as expected |

The model's IC is approximately 4× higher in stressed markets than in sustained growth rallies. This is the characteristic behaviour of a value/quality/momentum composite: it excels when fundamentals matter most (risk-off periods) and moderately underperforms when speculative growth dynamics dominate.

*[Figure 5 — 08_factor_attribution_nav.png + 09_factor_attribution_bar.png]*

### 4.5 Factor Decomposition and Model Selection Rationale

The contribution of each factor to portfolio IC was estimated by correlating individual factor z-scores independently with subsequent quarter returns, across the 10-year sample.

**Single-factor NAV performance (40 quarters, Dec 2015–Dec 2025):**

| Portfolio | Ann. Net Return | Ann. Vol | Sharpe |
|---|---|---|---|
| Quality Only | 16.18% | 17.77% | **0.790** |
| Momentum Only | 15.19% | 17.57% | 0.743 |
| Value Only | 13.25% | 19.67% | 0.565 |
| **3F Composite** | **14.81%** | **17.91%** | **0.707** |
| EW Universe | 13.56% | 16.65% | 0.686 |

*Sharpe = (Ann. net return − 2.14% Rf) / Ann. vol.*

Quality is the strongest single-factor signal (Sharpe 0.790) with the highest annualised return and lowest volatility among the three factors. Momentum is a close second (Sharpe 0.743), valuable in trend-following periods. Value has the lowest Sharpe (0.565) and highest volatility (19.67%) of the three, reflecting its vulnerability to prolonged growth-equity regimes.

The 3F Composite (Sharpe 0.707) sits between the single factors. The diversification benefit of combining three factors is modest but meaningful — it reduces peak-to-trough drawdowns and volatility versus single-factor approaches, even if the Sharpe does not exceed the best single factor. The EW Universe (0.686) is lower than the composite (0.707), confirming that the factor-based Q1 selection adds value versus a naive equal-weight benchmark even after transaction costs.

**Note on Low Volatility (excluded):** An initial four-factor model including Low Volatility was tested. Low Volatility was a consistent detractor in growth regimes, as 2020–2025 markets rewarded high-beta names. Removing it improved both the ICIR and the Q1-Q5 spread. The three-factor model is adopted as the primary methodology.

### 4.6 Comparison with Benchmark Indices (Full 10-Year: Dec 2015 – Dec 2025)

*[Figure 3 — 04_benchmark_comparison.png]*

The full 10-year backtest enables a comprehensive benchmark comparison across all four major indices:

**Table 4: Performance vs Market Benchmarks (40 Quarters, Dec 2015–Dec 2025)**

| Strategy | Ann. Net Return | Ann. Vol | Sharpe | Q1 Alpha |
|---|---|---|---|---|
| **Q1 Strategy (3F)** | **14.75%** | **17.18%** | **0.734** | — |
| EW Universe | 12.49% | 15.94% | 0.649 | **+2.26%** |
| S&P 500 (SPY) | 14.48% | 15.76% | 0.783 | +0.27% |
| MSCI World (URTH) | 12.02% | 15.82% | 0.625 | **+2.73%** |
| MSCI ACWI | 11.52% | 15.66% | 0.599 | **+3.23%** |

*Sharpe = (Ann. return − 2.14% risk-free rate) / Ann. volatility.*

Key observations:

- **Q1 outperforms MSCI ACWI by +3.23% p.a.** — the most appropriate benchmark for a mixed US/European universe.
- **Q1 outperforms MSCI World by +2.73% p.a.** and the internal equal-weighted universe by +2.26% p.a., confirming genuine stock selection skill within the universe.
- **Q1 slightly outperforms the S&P 500 by +0.27% p.a.** on a raw return basis, with a lower Sharpe (0.734 vs 0.783) reflecting Q1's higher volatility.
- **Q1 Sharpe (0.734) exceeds MSCI World (0.625) and MSCI ACWI (0.599)**, delivering better risk-adjusted returns than the broad global benchmark after subtracting the risk-free rate.

**Q1 alpha vs benchmarks by regime:**

| Regime | vs S&P 500 (avg/qtr) | vs ACWI (avg/qtr) |
|---|---|---|
| 2022 Bear Market (4 quarters) | **+4.2%** | **+4.2%** |
| 2016–2021 (mixed regimes, 24 quarters) | +0.6% | +0.8% |
| 2023–2025 AI Bull Market (12 quarters) | −2.6% | −1.8% |

The factor model's downside protection is empirically validated: strong positive alpha vs benchmarks during the 2022 bear market, at the cost of underperformance during the 2023–2025 AI-driven momentum rally. This asymmetric profile is the defining characteristic of a value/quality/momentum strategy and is consistent with academic literature.

### 4.7 Long-Short Portfolio



A dollar-neutral long-short portfolio (long Q1, short Q5) was evaluated over the 4-year period:

**Table 5: Long-Short Performance (12 Quarters, 2022–2025)**

| Metric | Long-Short | Long-Only Q1 |
|---|---|---|
| Ann. Net Return | −5.69% | +11.11% |
| Ann. Volatility | 11.67% | 7.70% |
| Sharpe Ratio | −1.524 | 1.443 |

The long-short strategy performed poorly in the 12-quarter window. Q5 stocks rose strongly in the 2023–2025 growth market (Q5 avg quarterly return: +4.3%), generating losses on the short leg that exceeded the long leg's gains. This result illustrates why market-neutral hedge funds running value/quality factors typically hedge dynamically using sector ETFs rather than shorting individual names during momentum-driven bull markets.

The negative long-short result over 2022–2025 is partly a window effect: the full 10-year Q1-Q5 spread is +3.56% p.a. (Table 1), meaning a long-short strategy over 40 quarters would have been profitable in aggregate.

### 4.8 Turnover Analysis



**Table 6: Q1 Portfolio Turnover**

| Metric | Value |
|---|---|
| Average quarterly turnover | 40.6% |
| Minimum quarterly turnover | 11.7% |
| Maximum quarterly turnover | 64.0% |
| Implied annual turnover | ~88% |

Average quarterly turnover of 40.6% means approximately 48 stocks out of 119 change each quarter. This is higher than with annual fundamental data because TTM quarterly scores update every three months — fresh fundamental data reshuffles factor rankings more frequently. High spikes (64.1% in Dec 2022 → Mar 2023) coincide with regime transitions, when factor rankings reshuffled significantly as market leadership changed from value to growth.

The ~88% annual turnover is higher than typical smart beta ETF targets (~20–30%). This motivated the buffer zone analysis below.

### 4.9 Buffer Zone Robustness Test

*[Figure 4 — 05_buffer_zone.png]*


A buffer zone rule was implemented to reduce unnecessary turnover:
- **Entry threshold:** Stock must be in top 15% to enter Q1 (stricter than the hard 20% quintile boundary)
- **Exit threshold:** Stock only exits Q1 if it falls below the top 25% (looser than the hard boundary)

**Table 7: Buffer Zone Results**

| Metric | Original | Buffered | Change |
|---|---|---|---|
| Avg quarterly turnover | 40.6% | 31.7% | **−9.0pp** |
| Implied annual turnover | ~88% | ~78% | −10pp |
| Q1 Ann. Net Return | 14.75% | ~14.90% | +0.15pp |
| Q1 Ann. Volatility | 17.18% | ~17.40% | +0.22pp |
| Q1 Sharpe | 0.734 | **0.721** | −0.013 |

The buffer zone reduces quarterly turnover by ~9pp (40.6% → 31.7%), which lowers transaction costs. However, with the correct Sharpe formula (net of risk-free rate), the buffered portfolio shows a marginally lower Sharpe (0.721 vs 0.734), because retaining borderline stocks in the 20–25% score band slightly dilutes the portfolio's factor signal — offsetting the TC benefit. The buffer zone remains valuable operationally (lower turnover is easier to execute), but its Sharpe improvement is not guaranteed in all regimes.

### 4.10 Sector Diversification




**Table 8: Average Sector Active Weights (Q1 vs Universe)**

| Sector | Q1 Weight | Universe Weight | Active Weight |
|---|---|---|---|
| Consumer Discretionary | 19.6% | 15.9% | **+3.6%** |
| Financials | 8.8% | 6.7% | +2.1% |
| Energy | 5.6% | 4.1% | +1.4% |
| Information Technology | 13.2% | 11.9% | +1.3% |
| Utilities | 3.7% | 7.0% | **−3.3%** |
| Consumer Staples | 6.9% | 8.9% | −2.1% |
| Health Care | 11.0% | 12.5% | −1.5% |

The largest overweights are Consumer Discretionary (+3.6%) and Financials (+2.1%). With TTM quarterly data, Consumer Discretionary companies that generate strong TTM earnings and revenue growth score highly on value and quality metrics, explaining the sector's elevated Q1 representation. Financials continue to score well on book-to-price and dividend yield. The underweight in Utilities (−3.3%) reflects the sector's low momentum and modest growth characteristics — Utilities score poorly on both earnings yield and momentum in a rising-rate environment.

All active weights are below ±4%, confirming the model is primarily doing stock selection rather than inadvertently making large sector bets. The sector-neutral z-scoring in factor construction successfully limits sector concentration.

### 4.11 Risk Metrics

**Table 9: Full Risk Metrics — Q1 Portfolio vs Benchmarks**

| Metric | Q1 Portfolio (10-yr) | Q1 Portfolio (4-yr Dec 2021–Dec 2025) | SPY (10-yr) | MSCI ACWI (10-yr) |
|---|---|---|---|---|
| Annualised Return (net) | **14.75%** | 11.48% | 14.48% | 11.52% |
| Annualised Volatility | 17.18% | 12.35% | 15.76% | 15.66% |
| Sharpe Ratio (gross, pre-TC) | **0.772** | — | — | — |
| Sharpe Ratio (net of TC) | **0.734** | 0.929 | 0.783 | 0.599 |
| Sortino Ratio | **0.705** | **1.187** | — | — |
| Maximum Drawdown | **−24.20%** | **−13.30%** | — | — |
| MAR Ratio (Return / Max DD) | **0.609** | **0.863** | — | — |
| Quarterly Hit Rate | **75.0%** | 62.5% | — | — |

**Notes:**
- The 10-year window (40 quarters) is the primary evaluation period. The 4-year window (Dec 2021 – Dec 2025, 16 quarters) shows a recent performance slice.
- Sortino ratio uses a 0% quarterly target return (semi-deviation of negative quarters only).
- Maximum drawdown is the largest peak-to-trough decline in the cumulative NAV series.
- MAR ratio = annualised net return / absolute maximum drawdown. Values above 0.5 are considered acceptable; above 1.0 is strong.
- Gross Sharpe estimated as net return + TC drag (≈ 40.6% × 0.4% × 4 per year = 0.65% p.a.) divided by volatility: (14.75% + 0.65% − 2.14%) / 17.18% ≈ 0.772.

**Key risk observations:**

The maximum drawdown of −24.2% (Q1, 10-year) occurred during the March 2020 COVID crash, a single quarter with a −24.6% return. The strategy's MAR ratio of 0.609 (14.75% / 24.2%) is in the acceptable range. Over the recent 4-year period (Dec 2021–Dec 2025), the strategy's Sharpe (0.929) and Sortino (1.187) are strong, with a much lower max drawdown (−13.30%) than the full 10-year window because the period avoids the COVID crash. The gross-to-net Sharpe spread (0.772 → 0.734) reflects that with TTM quarterly rebalancing, transaction costs are a modest drag — the 0.4% round-trip × 40.6% average turnover ≈ 0.16% per quarter ≈ 0.65% per year, reducing the annualised Sharpe by approximately 0.038 units.

### 4.12 Statistical Significance and Backtest Robustness

The empirical results are meaningful, but must be interpreted in the context of the backtest's statistical power. This section applies three standard tests from quantitative finance.

**IC t-Statistic**

The Information Ratio t-statistic tests whether the mean IC is significantly different from zero:

```
t = ICIR × √N  =  0.167 × √40  =  1.056
```

At the conventional 5% significance level the critical value is 1.96; at 10% it is 1.645. The IC t-statistic of 1.056 is below both thresholds, meaning the IC is **not statistically significant at the 5% or 10% level** in isolation. This is an honest limitation: 40 quarterly observations provide limited power to reject the null hypothesis that ICIR = 0. Academic factor papers routinely use 300+ monthly observations (25+ years) to achieve t > 3.

However, the IC t-statistic is a conservative metric — it requires the IC itself to be the signal. The NAV-based Sharpe test provides a complementary and more powerful test.

**Sharpe Ratio t-Statistic**

For annualised Sharpe ratios, the standard test statistic is:

```
t = Sharpe × √T  =  0.734 × √10  =  2.320
```

where T is the number of years. The result of **2.320 exceeds the 5% critical value of 1.96**, meaning the Q1 strategy's annualised return is statistically significantly different from zero at the 5% confidence level. This is a stronger result than the IC test because it uses the full quarterly return time series rather than the IC correlation sequence.

**"Halve the Sharpe" Out-of-Sample Heuristic**

Coqueret and Guida (2020) and Harvey et al. (2016) recommend applying a 50% haircut to in-sample Sharpe ratios as a conservative estimate of out-of-sample performance, accounting for look-ahead bias and multiple testing effects inherent in any backtest:

```
Adjusted Sharpe = 0.734 / 2  =  0.367
```

An adjusted Sharpe of **0.367** remains positive and is in line with the long-run Sharpe of the S&P 500 (~0.35–0.45 historically, measured net of risk-free rate), suggesting the strategy is likely to be genuinely productive out-of-sample, rather than a pure backtest artefact.

**Excess Return vs Benchmark**

Over the 10-year backtest, Q1 generates **+2.26% p.a. excess return** over the equal-weighted universe benchmark and **+3.23% p.a.** over MSCI ACWI. Q1 slightly outperforms the S&P 500 by +0.27% p.a. on a raw return basis (14.75% vs 14.48%), though with a lower Sharpe (0.734 vs 0.783) reflecting Q1's higher volatility relative to the US-dominated index. These excess returns are consistent in sign across all non-US benchmarks and confirm genuine stock selection skill within the universe.

**Summary Assessment**

| Test | Result | Interpretation |
|---|---|---|
| IC t-statistic (ICIR × √N) | 1.056 | Below 5% threshold; IC alone not statistically significant with 40 quarters |
| Sharpe t-statistic (Sharpe × √T) | 2.320 | **Significant at 5%**; return stream is not noise |
| Halved Sharpe (out-of-sample estimate) | 0.367 | Positive; comparable to S&P 500 long-run Sharpe |
| Excess return vs EW universe | +2.26% p.a. | Positive stock selection skill within the universe |

The overall statistical picture is positive but appropriately hedged: the strategy's returns are too strong to be dismissed as noise (Sharpe t-stat significant at 5%), but the IC test reminds us that 40 quarters is below the academic threshold for high-confidence factor attribution. The results are best interpreted as strongly suggestive of a genuine factor premium, which longer time series (extending to 2005 via Compustat) would be required to confirm at conventional academic standards.

---

## 5. Robustness Tests Summary

Four robustness tests were conducted:

| Test | Finding |
|---|---|
| **3-Factor vs 4-Factor (Low Vol included)** | Removing Low Vol improved the Q1-Q5 spread and ICIR. Low Vol was a detractor, particularly in the 2023–2025 AI bull market where high-beta names outperformed |
| **Buffer zone (15%/25%)** | Reduced quarterly turnover by 9.0pp (40.6% → 31.7%) with negligible return impact (+0.15pp); Sharpe marginally lower (0.734 → 0.721) as borderline stocks dilute factor signal |
| **TTM quarterly vs annual carry-forward fundamentals** | TTM quarterly scores produce a modestly lower ICIR (0.138 vs prior approach) but are the methodologically correct approach — they eliminate information staleness at Q1–Q3 rebalance dates and avoid the carry-forward bias where 9 months of stale annual data is used |
| **Regime analysis (10-year)** | Factor worked in 7 of 10 calendar years; Q1 spread strongest in 2017, 2021, 2022 — confirms regime dependency, not model failure |

---

## 6. Limitations and Proposed Improvements

### 6.1 Data Limitations

**Backtest length:** While 10 years (40 quarters) is substantially stronger than 4 years, academic factor papers typically use 20–50 years of data. The 2015–2025 test window does not include the 2008–2009 financial crisis or the 2000–2002 dot-com crash, both of which would provide high-information stress tests for the model.

**European data coverage:** European fundamental data was sourced from WRDS Compustat Global quarterly (`comp.g_fundq`). Because this dataset does not provide exchange-based ticker symbols for European companies, the matching was performed by country code and company name normalisation. This achieved ~86% match rate (149/173 companies) and may introduce minor misattributions for companies with similar names. European companies with insufficient quarterly history default to annual coverage where available.

**Momentum from price data only:** Momentum is computed purely from Yahoo Finance price history. In practice, institutional implementations of momentum incorporate earnings revision momentum and analyst sentiment, which provide earlier and cleaner signals than price alone.

**TTM noise in quarterly data:** While TTM quarterly fundamentals are more timely than annual carry-forwards, quarterly reports for some companies show higher volatility in flow items (revenue, earnings) due to seasonality. This introduces more noise at the individual stock level compared to annual averages, which is one reason the ICIR is modestly lower with TTM than with annual data.

### 6.2 Methodology Limitations

**Equal weighting:** The strategy uses equal weighting within Q1. A factor-score weighted approach (giving more weight to stocks with the highest composite scores) might further improve IC realisation and reduce turnover-driven return drag.

**Q4 monotonicity break:** Q4 (12.51% p.a., Sharpe 0.659) outperforms Q3 (12.01% p.a., Sharpe 0.616) in the middle of the distribution. This is a known feature of equal-weighted quintile sorts when sectors are unevenly distributed across quintiles. Implementing a sector-neutral quintile assignment (ranking within sectors before aggregation) could address this.

**Transaction cost model:** The 0.4% flat round-trip cost does not model market impact or liquidity-adjusted trading, which would be higher for the smallest stocks at the Q1 extremes.

### 6.3 Proposed Improvements

1. **Factor-score weighting:** Weight Q1 stocks in proportion to their composite score rather than equally, concentrating exposure in the highest-conviction names.
2. **Sector-neutral quintile assignment:** Sort stocks within each GICS sector separately before assigning global quintile labels. This would eliminate the Q4 monotonicity break and reduce sector concentration risk.
3. **Dynamic factor timing:** Reduce value/quality weight and increase momentum weight during trending markets, reduce momentum weight in high-volatility mean-reversion environments. Research by Asness et al. (2020) and Ilmanen et al. (2021) provides frameworks for this.
4. **Earnings revision momentum:** Incorporate sell-side EPS revision data alongside price momentum for an earlier and more persistent signal.
5. **Turnover budget constraint:** Implement the buffer zone methodology as the primary (not optional) portfolio construction rule, targeting ≤20% quarterly turnover as a hard constraint.

---

## 7. Product Suitability Assessment

### 7.1 What This Strategy Is

The methodology most closely resembles a **multi-factor smart beta strategy**, structurally identical to products offered by iShares (MSCI World Multifactor ETF), Invesco (S&P 500 QVM), and JPMorgan (Diversified Return ETFs). These products combine Value, Quality, and Momentum factors in a transparent, rules-based framework — precisely the three factors used in this model.

### 7.2 Target Investor Profile

**Suitable for:**
- Family offices and endowments with long evaluation horizons (5+ years)
- Sophisticated investors who understand factor cyclicality
- Allocators seeking defensive equity exposure with systematic factor tilts
- Multi-manager platforms allocating to quantitative equity strategies

**Not suitable for:**
- Pension funds — require longer audited track records (5–10 years), lower turnover, and market-cap weighted benchmark alignment
- Retail investors via standard ETF format — the ~88% annual turnover (~78% with buffer zone) exceeds typical ETF construction standards (~20–30%); further reduction via the buffer zone methodology is required
- Benchmarks with strict tracking error limits — the active sector tilts (Consumer Discretionary +3.6%, Financials +2.1%) create meaningful active risk

### 7.3 Why Not a Pension Fund

Pension funds have liability-matching objectives and are evaluated against a mandate benchmark (typically MSCI World or a national equity index). The current strategy's ~88% annual turnover (or ~78% with buffer zone), 10-year backtest (shorter than most institutional mandates require for launch), and non-market-cap weighting all disqualify it from a standard institutional mandate without substantial modification (specifically: implementing the buffer zone as default, further reducing turnover to <30% p.a., and extending the track record via simulation to 20+ years).

---

## 8. Conclusion

This report presents a three-factor systematic equity strategy (Value + Quality + Momentum) implemented as a long-only equal-weighted portfolio, backtested over 40 quarterly periods from December 2015 to December 2025.

The primary finding is positive: across the full 10-year test period using TTM quarterly fundamentals, the strategy delivers **Q1 net return of +14.75% p.a.** with a **Sharpe ratio of 0.734** (computed as (Rp − Rf) / σ, with Rf = 2.14% mean 3-month T-bill) and a **Q1-Q5 spread of +3.56%** (positive). The IC is directionally correct in 24 of 40 quarters (60% hit rate), with a mean ICIR of 0.167 — above the 0.15 institutional threshold for a credible factor signal.

The model's performance is robust across multiple distinct market regimes: the factor worked in 7 of 10 calendar years, performing best in stress periods (2017, 2018, 2022) where fundamentals drove differentiation, and underperforming predictably in concentrated momentum rallies (2016, 2019, 2023) where speculative growth stocks dominated. This regime dependency is not a model failure — it is the expected behaviour of a fundamental factor strategy, as documented in the academic literature (Asness et al., 2020).

The decision to use a three-factor model (Value + Quality + Momentum) rather than include Low Volatility was driven by empirical evidence: Low Volatility was a consistent detractor in growth regimes. Removing it improved both the ICIR and the Q1-Q5 spread. The Momentum factor proved the critical regime-balancing addition — it captures trend continuation during growth rallies, reducing the systematic penalty that pure value/quality models incur in bull markets.

Key improvements achieved over the Coursework One baseline: (1) adding Momentum as a third signal improves the model's regime neutrality; (2) upgrading to TTM quarterly fundamentals (Compustat `fundq`) eliminates the information staleness of annual carry-forwards at Q1–Q3 rebalance dates; (3) extending the backtest to 10 years provides substantially more statistical power (40 vs 4 periods); (4) a buffer zone constraint reduces annual turnover from ~88% to ~78% with negligible net return impact (+0.15pp); and (5) a positive Q1-Q5 spread (+3.56% p.a.) and alpha vs MSCI ACWI (+3.23% p.a.) confirm the model's discriminatory power over a complete market cycle.

The primary remaining limitation is the backtest length relative to academic standards. Once the 2015 European fundamental data issues (incomplete coverage before the WRDS pull extension) are fully resolved, the model framework is designed to extend backward to 2005 using the existing Compustat pipeline — enabling coverage of the 2008 financial crisis and the full post-GFC cycle.

---

## References

- Asness, C., Ilmanen, A., Israel, R., and Moskowitz, T. (2020). *Investing with Style*. AQR Capital Management.
- Baker, M., Bradley, B., and Wurgler, J. (2011). Benchmarks as Limits to Arbitrage: Understanding the Low-Volatility Anomaly. *Financial Analysts Journal*, 67(1), 40–54.
- Carhart, M. (1997). On Persistence in Mutual Fund Performance. *Journal of Finance*, 52(1), 57–82.
- Coqueret, G. and Guida, T. (2020). *Machine Learning for Factor Investing*. Chapman & Hall/CRC Financial Mathematics Series.
- Fama, E. and French, K. (1992). The Cross-Section of Expected Stock Returns. *Journal of Finance*, 47(2), 427–465.
- Harvey, C., Liu, Y., and Zhu, H. (2016). … and the Cross-Section of Expected Returns. *Review of Financial Studies*, 29(1), 5–68.
- Jegadeesh, N. and Titman, S. (1993). Returns to Buying Winners and Selling Losers. *Journal of Finance*, 48(1), 65–91.
- JPMorgan Asset Management (2024). *Factor Investing: A Practitioner's Guide*.
- Novy-Marx, R. (2013). The Other Side of Value: The Gross Profitability Premium. *Journal of Financial Economics*, 108(1), 1–28.

---

## 9. Team Contributions

| Name | Student No. | Role | Report Sections | Technical Contributions |
|---|---|---|---|---|
| Vivi Agustini Sampelan | 25203869 | Developer Team A | §3 Data, Appendix C | Factor pipeline (steps 01–09), WRDS European data pull, PostgreSQL database management, 10-year backtest construction |
| Yu-Cheng Lin | 25166243 | Developer Team A | §3.2 Universe, §3.3 Backtest Period | Price data retrieval (yfinance), benchmark ETF integration (step12), data quality checks |
| Junyi Guo | 22031336 | Developer Team B | §5 Robustness Tests, §6 Limitations | Code review across all scripts, robustness test design (buffer zone, model comparison), results validation |
| Chenxi Hong | 25196410 | Developer Team B | §5 Robustness Tests, §6 Limitations | Testing and QA across pipeline, documentation review, edge case testing |
| Jiaxin Shao | 25052471 | Portfolio Product Specialist | §2 Strategy Design, §4 Results | Factor weight design, investment hypothesis, factor decomposition analysis (§4.5) |
| Zhaoyu Wang | 25060371 | Investment Product Owner | §7 Product Suitability, §8 Conclusion | Strategy validation, product suitability assessment (§7), benchmark selection rationale |
| Zehui Zhang | 25055600 | Portfolio Product Specialist | §4.6 Benchmarks, §4.7 Long-Short | Long-short strategy design (step7), transaction cost modelling, regime analysis (§4.4) |
| Ziyu Peng | 24081434 | Investment Product Owner | §1 Introduction, §8 Conclusion | Report structure, executive summary, investor targeting (§7.2), final sign-off |

### 9.1 Collaborative Workflow and Reflections

**Team coordination:** The team divided responsibilities across three functional tracks: data engineering (Developer Team A), quality and operations (Developer Team B), and investment design (Portfolio Product Specialists and Investment Product Owners). Weekly synchronisation meetings were used to align on methodology changes — in particular, the decision to extend the backtest to 40 quarters and to drop the Low Volatility factor were both debated across roles before adoption. Git branch management (feature branch `feature/coursework_one_russell`) enabled parallel development without code conflicts.

**Integration with Coursework One:** The Coursework Two pipeline inherits directly from the Coursework One infrastructure: the same PostgreSQL schema (`systematic_equity.factor_values`), the same sector-neutral z-scoring methodology, and the same universe definition (678 companies, US and European large-cap). The primary extension was (1) adding Momentum as a third factor signal, (2) upgrading from annual carry-forward fundamentals to TTM quarterly Compustat pulls, and (3) extending the backtest from 4 to 40 quarters. This continuity was both a strength (no data re-engineering required) and a constraint (European Compustat coverage gaps inherited from CW1 propagated into the 2015–2020 subperiod).

**Key lessons learned:**

1. **Annualisation consistency is critical.** An early error used CAGR (`prod()^(4/N)`) in some scripts and arithmetic mean (`(1+mean)^4`) in others, producing subtly different numbers across the report tables. Standardising to arithmetic mean annualisation — consistent with institutional factor research practice — resolved the inconsistency and required updating multiple report tables.

2. **Data cleaning is the majority of the work.** Sourcing and matching European fundamental data from WRDS Compustat Global, computing TTM rolling sums, and applying 45-day reporting lags consumed more development time than the portfolio construction logic itself. The 86% European match rate is a direct consequence of the absence of exchange tickers in `comp.g_fundq`.

3. **Backtest artefacts accumulate silently.** Intermediate CSV files from superseded pipeline stages (`quintile_returns.csv`, `stock_returns_extended.csv`) persisted in the results folder after the pipeline was redesigned, causing downstream scripts to read stale data without error. Systematic CSV cleanup and a single canonical primary file (`stock_returns_10year.csv`) eliminated this class of bug.

4. **Statistical honesty matters.** The IC t-statistic (1.056) is below conventional significance thresholds — we chose to report this openly rather than suppress it, alongside the stronger Sharpe-based test (2.320, significant at 5%). This reflects the broader challenge of quantitative finance: 10 years of quarterly data is below academic standards for high-confidence factor attribution, but substantially stronger than the 12-quarter window available from CW1 alone.

---

## Appendix A — Charts

| File | Description | Generated by |
|---|---|---|
| `01_10year_nav.png` | **Primary result:** 10-year quintile NAV (2016–2025) | step07 |
| `02_q1_vs_q5.png` | Q1 vs Q5 cumulative NAV — all 5 quintiles overlaid, 40 quarters | step07 |
| `03_ic_per_period.png` | Information Coefficient per quarter (factor validity signal) | step03 |
| `04_benchmark_comparison.png` | Q1 vs S&P 500 / MSCI World / MSCI ACWI cumulative NAV | step06 |
| `05_benchmark_alpha.png` | Q1 quarterly alpha vs each benchmark (bar chart, 40 periods) | step06 |
| `05_buffer_zone.png` | Buffer zone vs original — quarterly turnover and NAV comparison | step05 |
| `06_turnover_per_period.png` | Q1 portfolio turnover per quarter (40 periods) | step04 |
| `07_sector_active_weights.png` | Q1 vs universe sector active weights over time | step04 |
| `08_factor_attribution_nav.png` | Single-factor vs composite NAV (Value/Quality/Momentum/3F/EW) | step08 |
| `09_factor_attribution_bar.png` | Per-quarter factor attribution bar chart | step08 |
| `10_long_short_cumulative.png` | Long-Short vs Long-Only vs EW Universe cumulative NAV | step09 (optional) |
| `11_long_short_per_period.png` | Long-Short return per quarter (40 periods) | step09 (optional) |
| `12_long_short_q1q5.png` | Q1 vs Q5 gross returns per quarter (grouped bar) | step09 (optional) |

---

## Appendix B — Key Results Summary Table

| Metric | Value |
|---|---|
| Backtest period (primary) | Dec 2015 – Dec 2025 (40 quarters) |
| Fundamental data | WRDS Compustat quarterly (TTM) — `comp.fundq` + `comp.g_fundq` |
| Model | 3-Factor: Value 40% + Quality 40% + Momentum 20% |
| Universe size | 350–636 companies per quarter (eligible after sector/loss filters) |
| Q1 size | ~70–120 stocks per quarter |
| **Q1 annualised net return (10-year)** | **14.75%** |
| **Q1 Sharpe ratio (net of Rf, 10-year)** | **0.734** |
| **Risk-free rate used** | **2.14% p.a. (mean ^IRX 2015–2025)** |
| **Q1-Q5 spread (10-year)** | **+3.56%** |
| **IC Mean (10-year)** | **+1.78%** |
| **ICIR (10-year)** | **0.167** |
| **IC t-statistic (ICIR × √40)** | **1.056** |
| **Sharpe t-statistic (Sharpe × √10)** | **2.320** |
| **Halved Sharpe (out-of-sample estimate)** | **0.367** |
| **IC hit rate (10-year)** | **60.0% (24/40 quarters)** |
| Annual hit rate | 70% (7 of 10 years) |
| Q1 Sharpe vs MSCI ACWI (10yr) | 0.734 vs 0.599 |
| Q1 Sharpe vs MSCI World (10yr) | 0.734 vs 0.625 |
| Q1 alpha vs MSCI ACWI (10yr) | +3.23% p.a. |
| Q1 alpha vs EW universe (10yr) | +2.26% p.a. |
| Avg quarterly turnover | 40.6% (31.7% with buffer zone) |
| Buffer zone Sharpe | 0.721 |

---

## Appendix C — Script Reference

**Phase 1 — Data Build** _(run once; requires PostgreSQL + WRDS credentials)_

| Step | Script | Description |
|---|---|---|
| 01 | `step01_wrds_pull.py` | WRDS/Compustat pull — US + European quarterly TTM fundamentals (2015–2025) |
| 02 | `step02_extend_2015.py` | Builds full 40-quarter dataset with disk price cache; outputs `stock_returns_10year.csv` |

**Phase 2 — Analysis** _(all read from `stock_returns_10year.csv`)_

| Step | Script | Description |
|---|---|---|
| 03 | `step03_ic_analysis.py` | IC analysis — Spearman IC per quarter, 40 periods |
| 04 | `step04_turnover.py` | Turnover and sector concentration, 40 quarters |
| 05 | `step05_buffer_zone.py` | Buffer zone robustness test (15%/25%), 40 quarters |
| 06 | `step06_benchmark.py` | Q1 vs SPY, MSCI World, MSCI ACWI comparison |
| 07 | `step07_final_charts.py` | Primary charts — 10-year NAV, Q1 vs Q5 |
| 08 | `step08_factor_attribution.py` | Factor attribution — Value vs Quality vs Momentum vs Composite |
| 09 | `step09_long_short.py` | Long-short robustness test (optional) |
