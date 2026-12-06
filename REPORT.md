# Model test report

_Generated 2026-12-06 22:15 UTC. Data through 2026-12-04._

## Verdict

**No reliable edge. The model is not distinguishable from a coin flip / simple baselines once you account for noise.**

- Out-of-sample accuracy 54.0% vs 55.9% for simply guessing 'up' every time (difference -2.0%, 90% range -2.9% to -1.0%).
- ROC AUC 0.509 (0.5 = no skill; 90% range 0.495-0.527); best simple baseline AUC 0.505.
- The 10-90% range caught the actual move 79% of the time after calibration (target 80%).
- Backtest after costs: 52.6%/yr (Sharpe 1.48) vs 40.9%/yr (Sharpe 1.27) for just holding all the stocks. The rule beat that on risk-adjusted terms.

## Direction (out-of-sample)

| model | accuracy | auc | brier |
|---|---|---|---|
| Baseline: always up | 55.9% | 0.500 | 0.2469 |
| Baseline: last week repeats | 50.0% | 0.493 | 0.5001 |
| Baseline: historical average | 55.9% | 0.505 | 0.2469 |
| Logistic regression | 54.0% | 0.509 | 0.2494 |
| LightGBM | 54.3% | 0.498 | 0.2509 |

## Ranges (target coverage 80%)

| model | coverage | median_width | pinball |
|---|---|---|---|
| Baseline (volatility only) | 79.7% | 13.1% | 0.01547 |
| LightGBM (raw) | 76.0% | 11.5% | 0.01529 |
| LightGBM (calibrated) | 79.2% | 12.5% |  |

## Tomorrow's range (target coverage 80%)

| model | coverage | median_width |
|---|---|---|
| Baseline (volatility only) | 79.7% | 5.6% |
| LightGBM (raw) | 78.2% | 5.1% |
| LightGBM (calibrated) | 79.2% | 5.3% |

## Experiments: easier questions

Developed on data before 2025-01-01; graded once on the final exam (2025-01-01 onward).

- **Up or down, 1 week (the original question)**: No edge. Dev AUC 0.508 (0.490-0.523), ranking IC +0.016 (t=1.9), top-5 edge -6.5%/yr. Final exam: AUC 0.509, IC -0.005, top-5 edge -13.4%/yr.
- **Beats its peers, 1 week**: Small edge: passed development AND the final exam. Dev AUC 0.519 (0.511-0.526), ranking IC +0.048 (t=5.6), top-5 edge 16.5%/yr. Final exam: AUC 0.510, IC +0.023, top-5 edge 12.8%/yr.
- **Up or down, 1 month**: No edge. Dev AUC 0.506 (0.469-0.539), ranking IC +0.010 (t=0.6), top-5 edge -5.6%/yr. Final exam: AUC 0.503, IC -0.015, top-5 edge 10.9%/yr.
- **Beats its peers, 1 month**: Looked good in development, FAILED the final exam. Dev AUC 0.523 (0.511-0.534), ranking IC +0.059 (t=3.9), top-5 edge -0.7%/yr. Final exam: AUC 0.484, IC -0.028, top-5 edge 49.1%/yr.

## Backtest

![backtest](docs/backtest.png)

|  | CAGR | Volatility | Sharpe | Max drawdown | Total return | % weeks invested |
|---|---|---|---|---|---|---|
| Model rule (after costs) | 52.6% | 32.0% | 1.48 | -33.0% | 8579.2% | 86.3% |
| Hold all stocks (equal weight) | 40.9% | 30.8% | 1.27 | -40.4% | 3623.9% |  |
| Buy & hold SPY | 15.0% | 16.5% | 0.93 | -31.7% | 337.3% |  |
| Buy & hold SMH | 32.5% | 30.6% | 1.08 | -42.8% | 1853.8% |  |

Full report with charts: see `docs/report.html` / your GitHub Pages link.
