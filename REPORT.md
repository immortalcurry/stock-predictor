# Model test report

_Generated 2026-11-29 22:10 UTC. Data through 2026-11-27._

## Verdict

**No reliable edge. The model is not distinguishable from a coin flip / simple baselines once you account for noise.**

- Out-of-sample accuracy 53.9% vs 55.9% for simply guessing 'up' every time (difference -2.0%, 90% range -2.9% to -0.9%).
- ROC AUC 0.508 (0.5 = no skill; 90% range 0.493-0.523); best simple baseline AUC 0.505.
- The 10-90% range caught the actual move 79% of the time after calibration (target 80%).
- Backtest after costs: 46.8%/yr (Sharpe 1.36) vs 39.2%/yr (Sharpe 1.24) for just holding all the stocks. The rule beat that on risk-adjusted terms.

## Direction (out-of-sample)

| model | accuracy | auc | brier |
|---|---|---|---|
| Baseline: always up | 55.9% | 0.500 | 0.2469 |
| Baseline: last week repeats | 50.1% | 0.494 | 0.4995 |
| Baseline: historical average | 55.8% | 0.505 | 0.2469 |
| Logistic regression | 53.9% | 0.508 | 0.2495 |
| LightGBM | 54.1% | 0.497 | 0.2512 |

## Ranges (target coverage 80%)

| model | coverage | median_width | pinball |
|---|---|---|---|
| Baseline (volatility only) | 79.7% | 13.1% | 0.01544 |
| LightGBM (raw) | 76.1% | 11.5% | 0.01528 |
| LightGBM (calibrated) | 79.1% | 12.4% |  |

## Tomorrow's range (target coverage 80%)

| model | coverage | median_width |
|---|---|---|
| Baseline (volatility only) | 79.7% | 5.6% |
| LightGBM (raw) | 78.2% | 5.1% |
| LightGBM (calibrated) | 79.2% | 5.3% |

## Experiments: easier questions

Developed on data before 2025-01-01; graded once on the final exam (2025-01-01 onward).

- **Up or down, 1 week (the original question)**: No edge. Dev AUC 0.507 (0.490-0.521), ranking IC +0.018 (t=2.1), top-5 edge -4.1%/yr. Final exam: AUC 0.507, IC -0.002, top-5 edge -11.5%/yr.
- **Beats its peers, 1 week**: Small edge: passed development AND the final exam. Dev AUC 0.519 (0.512-0.527), ranking IC +0.048 (t=5.5), top-5 edge 15.5%/yr. Final exam: AUC 0.508, IC +0.020, top-5 edge 7.0%/yr.
- **Up or down, 1 month**: No edge. Dev AUC 0.506 (0.466-0.537), ranking IC +0.012 (t=0.8), top-5 edge -5.9%/yr. Final exam: AUC 0.510, IC -0.014, top-5 edge 7.9%/yr.
- **Beats its peers, 1 month**: Looked good in development, FAILED the final exam. Dev AUC 0.524 (0.512-0.534), ranking IC +0.061 (t=3.9), top-5 edge -1.3%/yr. Final exam: AUC 0.487, IC -0.020, top-5 edge 65.7%/yr.

## Backtest

![backtest](docs/backtest.png)

|  | CAGR | Volatility | Sharpe | Max drawdown | Total return | % weeks invested |
|---|---|---|---|---|---|---|
| Model rule (after costs) | 46.8% | 32.0% | 1.36 | -33.1% | 5607.6% | 86.5% |
| Hold all stocks (equal weight) | 39.2% | 30.5% | 1.24 | -40.4% | 3165.4% |  |
| Buy & hold SPY | 14.7% | 16.5% | 0.92 | -31.7% | 324.0% |  |
| Buy & hold SMH | 31.3% | 30.4% | 1.05 | -42.8% | 1659.3% |  |

Full report with charts: see `docs/report.html` / your GitHub Pages link.
