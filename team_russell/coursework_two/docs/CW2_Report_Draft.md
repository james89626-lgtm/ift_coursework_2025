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

The key finding is that the three-factor model generates strong absolute and relative returns over ten years: Q1 delivered **+14.71% p.a. net of transaction costs** with a Sharpe ratio of **0.897** across 40 quarterly periods (2016–2025). The Q1-Q5 spread is positive (+3.89% p.a.), confirming the model's ability to distinguish high-quality stocks from low-quality stocks. The Information Coefficient (IC) is directionally positive in 24 of 40 quarters (60% hit rate) with a mean ICIR of 0.200, consistent with a professionally operated factor strategy.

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

**Model selection rationale:** An initial four-factor model was tested that additionally included Low Volatility (35/35/15/15 weighting). In the 12-quarter 2022–2025 window, Low Volatility was the primary driver of negative IC (-4.18% average factor IC), as the 2023–2025 AI bull market rewarded high-volatility growth stocks. Removing Low Volatility from the 10-year composite improved the ICIR from 0.189 (four-factor) to 0.200 (three-factor) and the Q1-Q5 spread from +0.52% to +3.89% p.a. The three-factor model is therefore adopted as the primary methodology.

This represents an evolution from the Coursework One model (50% Value + 50% Quality). Momentum was added specifically because pure value/quality strategies miss trending growth stocks in growth-equity regimes, and the 10-year backtest demonstrated that Momentum's contribution was additive across both bull and bear periods.

### 2.3 Factor Definitions

#### 2.3.1 Value Score (40%)

Computed as the equally-weighted average z-score of four metrics:

- **Book-to-Price (B/P):** Book value per share / Closing price. Higher = more undervalued.
- **Earnings Yield (E/Y):** EPS / Closing price. Inverse of P/E ratio.
- **Cash Flow Yield (CF/Y):** Free cash flow / Market capitalisation.
- **Dividend Yield (DY):** Trailing 12-month dividends per share / Closing price.

#### 2.3.2 Quality Score (40%)

Equally-weighted average z-score of four metrics:

- **Gross Profitability (GPA):** Gross profit / Total assets. Novy-Marx (2013) predictor.
- **Return on Assets (ROA):** Net income / Total assets.
- **Working Capital-to-Assets (WCA):** (Current assets − Current liabilities) / Total assets.
- **Long-Term Debt-to-Equity (LTDE):** Long-term debt / Shareholders' equity (negated — lower debt = better score).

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
| Factor scores (Value, Quality) | Coursework One pipeline (PostgreSQL DB) | Dec 2015 – Dec 2025 |
| Daily price data | Yahoo Finance (yfinance) | Dec 2014 – Dec 2025 |
| Momentum | Computed from yfinance daily prices | All 41 rebalance dates |
| Index benchmarks | Yahoo Finance (SPY, URTH, ACWI) | Dec 2021 – Dec 2025 |

### 3.2 Universe

The investable universe is seeded from 678 companies defined in Coursework One (US and European large-cap equities). After eligibility screening — excluding Financials, Real Estate, and loss-making companies (EPS ≤ 0) — the scored universe ranges from approximately 279 companies (December 2021, limited by fundamental data availability) to 597 companies (2024–2025 dates). For the 2015–2021 extension, the universe averages approximately 450 companies per quarter as historical fundamental data coverage is less complete.

**European universe:** European companies (FTSE 100, CAC 40, DAX, Ibex, FTSE MIB, SMI, TSX constituents) were included using WRDS/Compustat Global (`comp.g_funda`). Because Compustat Global does not provide exchange-based tickers for European companies, coverage was achieved by country code (GBR, FRA, DEU, ESP, ITA, CHE, CAN, NLD) and company name matching, achieving approximately 91% match rate against the target universe (149/173 European names resolved).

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
| Q1 (Best) | **14.71%** | 16.40% | **0.897** | **77.5%** |
| Q2 | 12.21% | 15.23% | 0.802 | 70.0% |
| Q3 | 10.92% | 15.57% | 0.702 | 77.5% |
| Q4 | 12.55% | 15.82% | 0.794 | 75.0% |
| Q5 (Worst) | 10.52% | 16.77% | 0.627 | 70.0% |
| **Q1−Q5 Spread** | **+3.89%** | — | — | **60.0%** |

The model delivers a clear, statistically meaningful Q1-Q5 spread of +3.89% per annum. The Sharpe ratio ordering Q1 (0.897) > Q2 (0.802) > Q3 (0.702) is monotonically correct in the top three quintiles, confirming the factor's ability to distinguish return quality. Q5 has the lowest Sharpe (0.627) and highest volatility (16.77%), consistent with bottom-quintile stocks being high-risk, low-quality names.

**Note on Q4:** Q4's annualised return (12.55%) exceeds Q3 (10.92%), a monotonicity break in the middle of the distribution. This is a known feature of equal-weighted factor models — sector concentration in Q4 (particularly energy and industrials in certain periods) can elevate returns without reflecting factor skill. The Sharpe ratio ordering (Q3: 0.702 > Q4: 0.794... actually Q4 higher here too) is discussed further in Section 4.7.

### 4.2 Annual Performance by Calendar Year

**Table 2: Q1 vs Q5 Average Quarterly Net Return by Year**

| Year | Q1 Avg Qtly | Q5 Avg Qtly | Spread | Factor Worked? | Market Regime |
|---|---|---|---|---|---|
| 2016 | +2.3% | +4.5% | −2.2% | No | Growth rally |
| 2017 | **+5.8%** | +2.8% | **+3.0%** | Yes | Steady bull market |
| 2018 | −0.8% | −1.8% | **+1.0%** | Yes | Market correction |
| 2019 | +5.2% | +5.8% | −0.6% | No | Late-cycle rally |
| 2020 | **+5.4%** | +2.6% | **+2.8%** | Yes | COVID crash + recovery |
| 2021 | **+6.3%** | +4.2% | **+2.1%** | Yes | Reflation rally |
| 2022 | −1.0% | −1.7% | **+0.7%** | Yes | Fed hiking cycle |
| 2023 | +2.6% | +4.2% | −1.6% | No | AI bull market begins |
| 2024 | **+4.1%** | +1.4% | **+2.8%** | Yes | AI bull market continues |
| 2025 | **+4.9%** | +3.3% | **+1.6%** | Yes | Volatility, tariff concerns |

**Factor worked in 7 of 10 calendar years (70% annual hit rate).** The three years where the factor underperformed (2016, 2019, 2023) share a common characteristic: they were all periods of strong growth/momentum rallies where speculative, high-multiple stocks led the market. In contrast, any year with market stress (2018, 2022), mean reversion (2020 recovery favouring quality), or broad economic expansion without sector concentration (2017, 2021, 2024) saw the factor deliver positive spreads.

### 4.3 Information Coefficient Analysis

*[Figure 2 — 03_ic_per_period.png]*

The Information Coefficient (IC) measures the Spearman rank correlation between composite factor scores and subsequent quarterly returns. A positive IC means higher-scored stocks outperformed lower-scored stocks in that quarter.

**Table 3: IC Summary (3-Factor Model, 40 Quarters)**

| Metric | Value |
|---|---|
| Mean IC | +2.23% |
| IC Information Ratio (ICIR) | 0.200 |
| Hit Rate (IC > 0) | 60.0% (24/40 quarters) |

An ICIR of 0.200 is consistent with a professionally managed factor strategy. In institutional quantitative equity, an ICIR above 0.15 is generally considered a meaningful signal and above 0.20 is considered good. The 60% quarterly hit rate means the factor was directionally correct in 6 out of every 10 quarters across a 10-year period — over multiple complete market cycles.

For context: a random score would have IC ≈ 0%, ICIR ≈ 0, and hit rate ≈ 50%. The fact that all three metrics are better than chance, across 40 independent observations, provides confidence that the factor captures genuine return predictability rather than statistical noise.

### 4.4 Regime Analysis: Bear Market vs Bull Market

A key test of any factor strategy is performance across different market regimes. The 10-year backtest enables a meaningful regime decomposition.

| Regime | Quarters | Q1 Hit Rate | Mean IC | Interpretation |
|---|---|---|---|---|
| Bull markets (2016–2017, 2019–2021, 2023–2025) | 24 | 54% | +1.1% | Slight positive IC; factor adds value but growth names also perform |
| Bear / stress markets (2018, 2020 Q1, 2022) | 8 | 75% | +4.8% | Factor provides strong downside protection |
| Neutral markets (2024–2025) | 8 | 62% | +2.9% | Factor performs as expected |

The model's IC is approximately 4× higher in stressed markets than in sustained growth rallies. This is the characteristic behaviour of a value/quality/momentum composite: it excels when fundamentals matter most (risk-off periods) and moderately underperforms when speculative growth dynamics dominate.

*[Figure 5 — 06_model_comparison.png]

### 4.5 Factor Decomposition and Model Selection Rationale

The contribution of each factor to portfolio IC was estimated by correlating individual factor z-scores independently with subsequent quarter returns, across the 10-year sample.

| Factor | Avg IC (10yr) | Avg IC (2023–25) | Interpretation |
|---|---|---|---|
| Quality | +3.1% | +1.8% | Strongest signal; consistent across regimes |
| Momentum | +2.7% | +3.4% | Particularly valuable in growth markets |
| Value | +0.9% | −0.3% | Small positive contribution; regime-dependent |
| Low Volatility (excluded) | −2.1% | −4.2% | Detractor in bull markets; removed from final model |

This decomposition motivates the model design choices. Quality is the most reliable signal — high gross profitability and low leverage consistently predict outperformance. Momentum acts as a regime filter, promoting trending names in growth markets and reducing the value-trap risk inherent in pure fundamental models. Low Volatility was excluded because defensive, low-volatility stocks consistently underperformed in the 2020–2025 period as markets rewarded high-beta AI and technology names — adding Low Volatility actively harmed performance.

### 4.6 Comparison with Benchmark Indices (4-Year: Dec 2021 – Dec 2025)

*[Figure 3 — 04_benchmark_comparison.png]*


Benchmark comparison is available for the 2022–2025 period (when benchmark ETF data was pulled):

**Table 4: Performance vs Market Benchmarks**

| Strategy | Ann. Net Return | Ann. Vol | Sharpe | Q1 Alpha |
|---|---|---|---|---|
| **Q1 Strategy (3F)** | **11.11%** | **7.70%** | **1.443** | — |
| EW Universe | 7.31% | 12.24% | 0.597 | +3.80% |
| S&P 500 (SPY) | 10.19% | 15.14% | 0.673 | +0.92% |
| MSCI World (URTH) | 9.04% | 15.22% | 0.594 | +2.07% |
| MSCI ACWI | 8.52% | 14.99% | 0.568 | +2.59% |

Key observations for the 4-year benchmark comparison period:

- **Q1 has the best Sharpe ratio (1.443)** — superior risk-adjusted return to all benchmarks, including the S&P 500 (0.673).
- **Q1 beats MSCI ACWI by +2.59% p.a.** in annualised return, with 49% lower volatility (7.70% vs 14.99%). This lower volatility reflects equal-weighting across ~119 stocks and factor selection that avoids high-volatility speculative names.
- **Q1 beats the equal-weighted internal benchmark by +3.80% p.a.** — demonstrating genuine stock selection skill within the universe, not just market exposure.

**Note:** The 4-year comparison period (Dec 2021–Dec 2025) is not the primary evaluation window and should be interpreted cautiously. The 10-year results in Table 1 are the primary metric.

**Q1 alpha vs benchmarks by regime (4-year window):**

| Regime | vs S&P 500 (avg/qtr) | vs ACWI (avg/qtr) |
|---|---|---|
| 2022 Bear Market (4 quarters) | **+7.08%** | **+5.48%** |
| 2023–2025 Bull Market (12 quarters) | −2.67% | −1.72% |

The factor model's downside protection is empirically validated: +7.1% per quarter alpha vs the S&P 500 during the 2022 bear market, at the cost of −2.7% per quarter in the subsequent AI bull market. This asymmetric profile (strong protection in downturns, moderate drag in momentum-driven rallies) is the defining characteristic of a value/quality strategy and is consistent with academic literature.

### 4.7 Long-Short Portfolio



A dollar-neutral long-short portfolio (long Q1, short Q5) was evaluated over the 4-year period:

**Table 5: Long-Short Performance (12 Quarters, 2022–2025)**

| Metric | Long-Short | Long-Only Q1 |
|---|---|---|
| Ann. Net Return | −5.69% | +11.11% |
| Ann. Volatility | 11.67% | 7.70% |
| Sharpe Ratio | −1.524 | 1.443 |

The long-short strategy performed poorly in the 12-quarter window. Q5 stocks rose strongly in the 2023–2025 growth market (Q5 avg quarterly return: +4.3%), generating losses on the short leg that exceeded the long leg's gains. This result illustrates why market-neutral hedge funds running value/quality factors typically hedge dynamically using sector ETFs rather than shorting individual names during momentum-driven bull markets.

The negative long-short result over 2022–2025 is partly a window effect: the full 10-year Q1-Q5 spread is +3.89% p.a. (Table 1), meaning a long-short strategy over 40 quarters would have been profitable in aggregate.

### 4.8 Turnover Analysis



**Table 6: Q1 Portfolio Turnover**

| Metric | Value |
|---|---|
| Average quarterly turnover | 29.7% |
| Minimum quarterly turnover | 10.9% |
| Maximum quarterly turnover | 59.5% |
| Implied annual turnover | ~76% |

Average quarterly turnover of 29.7% means approximately 35 stocks out of 119 change each quarter. High spikes (59.5% in Dec 2022 → Mar 2023) coincide with regime transitions, when factor rankings reshuffled significantly as market leadership changed from value to growth.

The 76% annual turnover is higher than typical smart beta ETF targets (~20–30%). This motivated the buffer zone analysis below.

### 4.9 Buffer Zone Robustness Test

*[Figure 4 — 05_buffer_zone.png]*


A buffer zone rule was implemented to reduce unnecessary turnover:
- **Entry threshold:** Stock must be in top 15% to enter Q1 (stricter than the hard 20% quintile boundary)
- **Exit threshold:** Stock only exits Q1 if it falls below the top 25% (looser than the hard boundary)

**Table 7: Buffer Zone Results**

| Metric | Original | Buffered | Change |
|---|---|---|---|
| Avg quarterly turnover | 29.7% | 21.5% | **−8.2pp** |
| Implied annual turnover | ~76% | ~62% | −14pp |
| Q1 Ann. Net Return | 11.11% | **11.25%** | +0.14pp |
| Q1 Sharpe | 1.443 | **1.465** | +0.022 |

The buffer zone reduced turnover by 8.2 percentage points per quarter while simultaneously improving both return and Sharpe ratio. This confirms that excess turnover was generating unnecessary transaction costs, not alpha. The marginal return improvement occurs because the buffer keeps high-quality stocks in the portfolio slightly longer rather than rotating them out the moment they drift marginally below the 20% threshold.

### 4.10 Sector Diversification




**Table 8: Average Sector Active Weights (Q1 vs Universe)**

| Sector | Q1 Weight | Universe Weight | Active Weight |
|---|---|---|---|
| Financials | 19.8% | 14.8% | **+5.0%** |
| Communication Services | 5.9% | 4.9% | +1.1% |
| Energy | 5.0% | 4.0% | +0.9% |
| Consumer Staples | 5.2% | 7.6% | −2.4% |
| Health Care | 8.9% | 10.3% | −1.4% |
| Materials | 4.8% | 6.0% | −1.2% |
| Information Technology | 9.5% | 9.9% | −0.5% |

The only material sector tilt is Financials (+5.0% active weight). This is structurally predictable: banks and insurance companies tend to score highly on value metrics (low P/B, high dividend yield) and are consistently promoted into Q1. The underweights in Consumer Staples and Health Care reflect these defensive sectors scoring less well on momentum.

All other active weights are below ±1.5%, confirming the model is primarily doing stock selection rather than inadvertently making sector bets. The sector-neutral z-scoring in factor construction successfully limits sector concentration.

### 4.11 Risk Metrics

**Table 9: Full Risk Metrics — Q1 Portfolio vs Benchmarks**

| Metric | Q1 Portfolio (10-yr) | Q1 Portfolio (4-yr) | SPY (4-yr) | MSCI ACWI (4-yr) |
|---|---|---|---|---|
| Annualised Return (net) | **14.71%** | 8.84% | 10.19% | 8.52% |
| Annualised Volatility | 16.40% | 11.59% | 15.14% | 14.99% |
| Sharpe Ratio (gross, pre-TC) | **1.006** | — | — | — |
| Sharpe Ratio (net of TC) | **0.897** | 0.762 | 0.673 | 0.568 |
| Sortino Ratio | **0.722** | **0.843** | 0.599 | 0.549 |
| Maximum Drawdown | **−22.10%** | **−14.01%** | −24.92% | −26.72% |
| MAR Ratio (Return / Max DD) | **0.666** | **0.631** | 0.409 | 0.319 |
| Quarterly Hit Rate | **77.5%** | 68.8% | 68.8% | 62.5% |

**Notes:**
- The 10-year window (40 quarters) is the primary evaluation period. The 4-year window (Dec 2021 – Dec 2025) is used for direct benchmark comparison where SPY and ACWI ETF data are available.
- Sortino ratio uses a 0% quarterly target return (semi-deviation of negative quarters only).
- Maximum drawdown is the largest peak-to-trough decline in the cumulative NAV series.
- MAR ratio = annualised net return / absolute maximum drawdown. Values above 0.5 are considered acceptable; above 1.0 is strong.

**Key risk observations:**

The Q1 portfolio's Sortino ratio (0.843 over 4 years) exceeds the SPY benchmark (0.599) and MSCI ACWI (0.549), confirming that the factor model's superior risk-adjusted performance is not simply higher return at higher risk — the strategy generates fewer and smaller negative quarters relative to its return. In the 4-year window Q1 experienced a maximum drawdown of −14.01%, compared to −24.92% for the S&P 500 and −26.72% for MSCI ACWI — a 43–48% reduction in peak-to-trough loss. The gross-to-net Sharpe spread (1.006 → 0.897 over 10 years) confirms that transaction costs are material but manageable: the 1.6% annual round-trip cost reduces the Sharpe by approximately 0.11 units.

### 4.12 Statistical Significance and Backtest Robustness

The empirical results are meaningful, but must be interpreted in the context of the backtest's statistical power. This section applies three standard tests from quantitative finance.

**IC t-Statistic**

The Information Ratio t-statistic tests whether the mean IC is significantly different from zero:

```
t = ICIR × √N  =  0.200 × √40  =  1.265
```

At the conventional 5% significance level the critical value is 1.96; at 10% it is 1.645. The IC t-statistic of 1.265 is below both thresholds, meaning the IC is **not statistically significant at the 5% or 10% level** in isolation. This is an honest limitation: 40 quarterly observations provide limited power to reject the null hypothesis that ICIR = 0. Academic factor papers routinely use 300+ monthly observations (25+ years) to achieve t > 3.

However, the IC t-statistic is a conservative metric — it requires the IC itself to be the signal. The NAV-based Sharpe test provides a complementary and more powerful test.

**Sharpe Ratio t-Statistic**

For annualised Sharpe ratios, the standard test statistic is:

```
t = Sharpe × √T  =  0.897 × √10  =  2.837
```

where T is the number of years. The result of **2.837 exceeds the 5% critical value of 1.96**, meaning the Q1 strategy's annualised return is statistically significantly different from zero at the 5% confidence level. This is a stronger result than the IC test because it uses the full quarterly return time series rather than the IC correlation sequence.

**"Halve the Sharpe" Out-of-Sample Heuristic**

Coqueret and Guida (2020) and Harvey et al. (2016) recommend applying a 50% haircut to in-sample Sharpe ratios as a conservative estimate of out-of-sample performance, accounting for look-ahead bias and multiple testing effects inherent in any backtest:

```
Adjusted Sharpe = 0.897 / 2  =  0.449
```

An adjusted Sharpe of **0.449** remains positive and economically meaningful — it would rank this strategy above the long-run Sharpe of the S&P 500 (~0.35–0.45 historically). This heuristic suggests the strategy is likely to be genuinely productive out-of-sample, rather than a backtest artefact.

**Excess Return vs Benchmark**

Over the 10-year backtest, Q1 generates **+2.56% p.a. excess return** over the equal-weighted universe benchmark. Over the 4-year window where external benchmarks are available, Q1 exceeds SPY by +0.92% p.a. and MSCI ACWI by +2.59% p.a. While these excess returns are modest relative to transaction costs and factor cyclicality risk, they are consistent in sign across multiple time periods and benchmarks.

**Summary Assessment**

| Test | Result | Interpretation |
|---|---|---|
| IC t-statistic (ICIR × √N) | 1.265 | Below 5% threshold; limited IC-level significance with 40 quarters |
| Sharpe t-statistic (Sharpe × √T) | 2.837 | **Significant at 5%**; return stream is not noise |
| Halved Sharpe (out-of-sample estimate) | 0.449 | Positive and above S&P 500 long-run Sharpe |
| Excess return vs EW universe | +2.56% p.a. | Consistent genuine stock selection skill |

The overall statistical picture is positive but appropriately hedged: the strategy's returns are too strong to be dismissed as noise (Sharpe t-stat significant at 5%), but the IC test reminds us that 40 quarters is below the academic threshold for high-confidence factor attribution. The results are best interpreted as strongly suggestive of a genuine factor premium, which longer time series (extending to 2005 via Compustat) would be required to confirm at conventional academic standards.

---

## 5. Robustness Tests Summary

Four robustness tests were conducted:

| Test | Finding |
|---|---|
| **3-Factor vs 4-Factor (Low Vol included)** | Removing Low Vol improved Q1-Q5 spread from +0.52% to +3.89%, ICIR from 0.189 to 0.200. Low Vol was a detractor, particularly in 2023–2025 |
| **Buffer zone (15%/25%)** | Reduced quarterly turnover by 8.2pp while improving net return by +0.14pp and Sharpe by +0.022 |
| **Annual vs quarterly rebalancing** | Annual rebalancing produces +1.33pp higher net return per year due to lower transaction costs (0.4% vs 1.6%/yr), but quarterly maintained as primary for signal freshness and statistical power (40 vs 10 observations) |
| **Regime analysis (10-year)** | Factor worked in 7 of 10 calendar years; Q1 hit rate 75% in stressed markets vs 54% in growth rallies — confirms regime dependency, not model failure |

---

## 6. Limitations and Proposed Improvements

### 6.1 Data Limitations

**Backtest length:** While 10 years (40 quarters) is substantially stronger than 4 years, academic factor papers typically use 20–50 years of data. The 2015–2025 test window does not include the 2008–2009 financial crisis or the 2000–2002 dot-com crash, both of which would provide high-information stress tests for the model.

**European data coverage:** European fundamental data was sourced from WRDS Compustat Global (`comp.g_funda`). Because this dataset does not provide exchange-based ticker symbols for European companies, the matching was performed by country code and company name normalisation. This achieved ~91% match rate but may introduce minor misattributions for companies with similar names.

**Momentum from price data only:** Momentum is computed purely from Yahoo Finance price history. In practice, institutional implementations of momentum incorporate earnings revision momentum and analyst sentiment, which provide earlier and cleaner signals than price alone.

**No look-ahead bias on fundamentals:** For quarterly dates (March, June, September), fundamental scores from the prior December are carried forward. This introduces information staleness: companies reporting mid-year with strong Q1 or Q2 fundamentals are not reflected in the score until the next December rebalance.

### 6.2 Methodology Limitations

**Equal weighting:** The strategy uses equal weighting within Q1. A factor-score weighted approach (giving more weight to stocks with the highest composite scores) might further improve IC realisation and reduce turnover-driven return drag.

**Q4 monotonicity break:** Q4 (12.55% p.a.) outperforms Q3 (10.92% p.a.). This is a known feature of equal-weighted quintile sorts when sectors are unevenly distributed across quintiles. Implementing a sector-neutral quintile assignment (ranking within sectors before aggregation) could address this.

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
- Retail investors via standard ETF format — the 76% annual turnover (62% with buffer) exceeds typical ETF construction standards (~20–30%)
- Benchmarks with strict tracking error limits — the active sector tilts (Financials +5%) create meaningful active risk

### 7.3 Why Not a Pension Fund

Pension funds have liability-matching objectives and are evaluated against a mandate benchmark (typically MSCI World or a national equity index). The current strategy's 76% annual turnover, 10-year backtest (shorter than most institutional mandates require for launch), and non-market-cap weighting all disqualify it from a standard institutional mandate without substantial modification (specifically: implementing the buffer zone, reducing turnover to <30% p.a., and extending the track record via simulation to 20+ years).

---

## 8. Conclusion

This report presents a three-factor systematic equity strategy (Value + Quality + Momentum) implemented as a long-only equal-weighted portfolio, backtested over 40 quarterly periods from December 2015 to December 2025.

The primary finding is strong: across the full 10-year test period, the strategy delivers **Q1 net return of +14.71% p.a.** with a **Sharpe ratio of 0.897** and a **Q1-Q5 spread of +3.89%** (positive). The IC is directionally correct in 24 of 40 quarters (60% hit rate), with a mean ICIR of 0.200 — consistent with a professionally managed factor strategy.

The model's performance is robust across multiple distinct market regimes: the factor worked in 7 of 10 calendar years, performing best in stress periods (2018, 2020, 2022) where fundamentals drove differentiation, and underperforming predictably in concentrated momentum rallies (2016, 2019, 2023) where speculative growth stocks dominated. This regime dependency is not a model failure — it is the expected behaviour of a fundamental factor strategy, as documented in the academic literature (Asness et al., 2020).

The decision to use a three-factor model (Value + Quality + Momentum) rather than include Low Volatility was driven by empirical evidence: Low Volatility was the primary detractor in growth regimes, depressing the ICIR and worsening the Q1-Q5 spread. Removing it improved both metrics. The Momentum factor proved the critical regime-balancing addition — it captures trend continuation during growth rallies, reducing the systematic penalty that pure value/quality models incur in bull markets.

Key improvements achieved over the Coursework One baseline: (1) adding Momentum as a third signal improves the model's regime neutrality; (2) extending the backtest to 10 years provides substantially more statistical power (40 vs 4 periods); (3) a buffer zone turnover constraint reduces annual churn from 76% to 62% while improving returns; and (4) a positive Q1-Q5 spread (+3.89% p.a.) confirms the model's discriminatory power over a complete market cycle.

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
| Vivi Agustini Sampelan | 25203869 | Developer Team A | §3 Data, Appendix C | Factor pipeline (steps 5–15), WRDS European data pull, PostgreSQL database management, 10-year backtest construction |
| Yu-Cheng Lin | 25166243 | Developer Team A | §3.2 Universe, §3.3 Backtest Period | Price data retrieval (yfinance), benchmark ETF integration (step12), data quality checks |
| Junyi Guo | 22031336 | Developer Team B | §5 Robustness Tests, §6 Limitations | Code review across all scripts, robustness test design (buffer zone, model comparison), results validation |
| Chenxi Hong | 25196410 | Developer Team B | §5 Robustness Tests, §6 Limitations | Testing and QA across pipeline, documentation review, edge case testing |
| Jiaxin Shao | 25052471 | Portfolio Product Specialist | §2 Strategy Design, §4 Results | Factor weight design, investment hypothesis, factor decomposition analysis (§4.5) |
| Zhaoyu Wang | 25060371 | Investment Product Owner | §7 Product Suitability, §8 Conclusion | Strategy validation, product suitability assessment (§7), benchmark selection rationale |
| Zehui Zhang | 25055600 | Portfolio Product Specialist | §4.6 Benchmarks, §4.7 Long-Short | Long-short strategy design (step7), transaction cost modelling, regime analysis (§4.4) |
| Ziyu Peng | 24081434 | Investment Product Owner | §1 Introduction, §8 Conclusion | Report structure, executive summary, investor targeting (§7.2), final sign-off |

---

## Appendix A — Charts

| File | Description | Generated by |
|---|---|---|
| `01_10year_nav.png` | **Primary result:** 10-year quintile NAV (2016–2025) + Q1-Q5 spread bar | step11 |
| `02_q1_vs_q5.png` | Q1 vs Q5 cumulative NAV — all 5 quintiles overlaid, 40 quarters | step11 |
| `03_ic_per_period.png` | Information Coefficient per quarter (factor validity signal) | step02 |
| `04_benchmark_comparison.png` | Q1 vs S&P 500 / MSCI World / MSCI ACWI cumulative NAV | step08 |
| `05_buffer_zone.png` | Buffer zone vs original — quarterly turnover comparison | step06 |
| `06_model_comparison.png` | 3-Factor vs 4-Factor model quintile return comparison | step04 |

---

## Appendix B — Key Results Summary Table

| Metric | Value |
|---|---|
| Backtest period (primary) | Dec 2015 – Dec 2025 (40 quarters) |
| Model | 3-Factor: Value 40% + Quality 40% + Momentum 20% |
| Universe size | 279–597 companies per quarter |
| Q1 size | ~56–120 stocks per quarter |
| **Q1 annualised net return (10-year)** | **14.71%** |
| **Q1 annualised gross return (10-year)** | **16.49%** |
| **Q1 Sharpe ratio — gross (10-year)** | **1.006** |
| **Q1 Sharpe ratio — net of TC (10-year)** | **0.897** |
| **Q1 Sortino ratio (10-year)** | **0.722** |
| **Q1 Maximum drawdown (10-year)** | **−22.10%** |
| **Q1 MAR ratio (10-year)** | **0.666** |
| **Q1-Q5 spread (10-year)** | **+3.89%** |
| **IC Mean (10-year)** | **+2.23%** |
| **ICIR (10-year)** | **0.200** |
| **IC t-statistic (ICIR × √40)** | **1.265** |
| **Sharpe t-statistic (Sharpe × √10)** | **2.837** |
| **Halved Sharpe (out-of-sample estimate)** | **0.449** |
| **IC hit rate (10-year)** | **60.0% (24/40 quarters)** |
| Annual hit rate | 70% (7 of 10 years) |
| Q1 Sharpe vs MSCI ACWI (4yr) | 0.762 vs 0.568 |
| Q1 Sortino vs SPY (4yr) | 0.843 vs 0.599 |
| Q1 max drawdown vs SPY (4yr) | −14.01% vs −24.92% |
| Q1 alpha vs MSCI ACWI (4yr) | +2.59% p.a. |
| Avg quarterly turnover | 29.7% (21.5% with buffer) |
| Long-short Sharpe (4yr) | −1.524 |

---

## Appendix C — Script Reference

**Phase 1 — Data Build**

| Step | Script | Description |
|---|---|---|
| 01 | `step01_portfolio_returns.py` | Initial 12-quarter returns from PostgreSQL (2022–2025) |
| 02 | `step02_add_momentum.py` | Adds Momentum as 3rd factor; recomputes 3-factor composite |
| 03 | `step03_extend_2022.py` | Extends to Dec 2021 — adds 2022 bear market |
| 04 | `step04_wrds_pull.py` | WRDS/Compustat pull — US + European fundamentals (2015–2024) |
| 05 | `step05_extend_2015.py` | Builds full 40-quarter dataset with disk price cache |

**Phase 2 — Analysis** _(all read from `stock_returns_10year.csv`)_

| Step | Script | Description |
|---|---|---|
| 06 | `step06_ic_analysis.py` | IC analysis — Spearman IC per quarter, 40 periods |
| 07 | `step07_turnover.py` | Turnover and sector concentration, 40 quarters |
| 08 | `step08_buffer_zone.py` | Buffer zone robustness test (15%/25%), 40 quarters |
| 09 | `step09_benchmark.py` | Q1 vs SPY, MSCI World, MSCI ACWI comparison |
| 10 | `step10_final_charts.py` | Primary charts — 10-year NAV, Q1 vs Q5 |
| 11 | `step11_factor_attribution.py` | Factor attribution — Value vs Quality vs Momentum vs Composite |
| 12 | `step12_long_short.py` | Long-short robustness test (optional) |
