# Model results (Q1-Q5)

Script: `scripts/train_models.py`. All numbers: `results/metrics.csv`. Train 970 days (Apr 2021-Feb 2025), test 267 days (Mar 2025-Mar 2026).
All settings and every "best" choice were picked by 5-fold time-series CV **inside train**. Test was used once.

**How sure are we?** The targets overlap (5-day changes), so 267 test days are about **55 independent weeks**. An accuracy has about ±6.5 points standard error (±13 points for a 95% range). Differences of 1-3 points between feature sets are noise.

## Q1: BDI in 5 days (test)
Naive = "BDI stays the same". For direction, naive = "always up" (54.3% of test days were up).

| Model | Features | RMSE % change | R² % change | Direction right | RMSE BDI level | MAE BDI level |
|---|---|---|---|---|---|---|
| **naive** | - | 0.0970 | -0.01 | 54.3% | 178 | 138 |
| OLS | base | 0.0888 | 0.15 | 66.3% | 168 | 125 |
| OLS | news_old | 0.1019 | -0.12 | 50.6% | 191 | 157 |
| OLS | news_all | 0.1108 | -0.32 | 49.8% | 210 | 172 |
| **Ridge** | **base** | **0.0883** | **0.16** | **67.0%** | **167** | **125** |
| Ridge | market | 0.0895 | 0.14 | 63.3% | 168 | 130 |
| Ridge | news_old | 0.0884 | 0.16 | 58.1% | 167 | 130 |
| Ridge | news_new | 0.0888 | 0.15 | 57.7% | 167 | 131 |
| Ridge | news_all | 0.0890 | 0.15 | 57.7% | 167 | 132 |
| Ridge | news_new_extra | 0.0915 | 0.10 | 52.1% | 171 | 137 |
| Ridge | gui | 0.0893 | 0.14 | 56.9% | 168 | 132 |
| XGBoost | base | 0.0902 | 0.12 | 59.2% | 168 | 131 |
| XGBoost | news_old | 0.0909 | 0.11 | 61.4% | 169 | 132 |
| XGBoost | news_new | 0.0908 | 0.11 | 58.8% | 169 | 131 |
| XGBoost | news_new_extra | 0.0945 | 0.04 | 54.7% | 176 | 139 |
| XGBoost | gui | 0.0901 | 0.13 | 58.8% | 168 | 130 |

Rows not shown are in `results/q1_table.csv`.

**Ridge rule (declared before testing): Ridge with news must beat naive RMSE AND get >55% direction right.**
Result: **PASS.** news_old (picked by CV): RMSE 0.0884 vs naive 0.0970, direction 58.1%. 4 of 5 news sets pass.
But Ridge **without** news (base) does better still. XGBoost does not beat Ridge.

## Q2: what moves the BDI
OLS with HAC (Newey-West) errors, standardised. Fitted on news_new_extra, the news set CV liked best. Train R² 0.35.
- Significant (p<0.05): **yesterday's BDI change (+)**, Supramax 5-day change (+), Capesize 5-day change (+), last week's BDI change (−), last 20 days' change (−), BDI level (−).
- News: only topic_0 (coal/energy exports) and two embedding components reach p<0.05, out of ~34 news columns. With that many tests, a few of these are expected by chance. ft_effect p=0.66.
- Permutation importance on test (Ridge base): bdi_ret1 >> bdi_ret5 > smx_ret5 > bdi_ret20.
- Chart: `results/q2_std_coefficients.png`

## Q3: up or down in 5 days (test)
| Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **majority (always up)** | - | 54.3% | 0.54 | 1.00 | 0.70 | 0.50 |
| Logistic | base | 65.2% | 0.67 | 0.72 | 0.69 | 0.68 |
| **Logistic** | **market** | **68.2%** | 0.67 | 0.83 | **0.74** | **0.71** |
| Logistic | news_old | 55.4% | 0.68 | 0.34 | 0.46 | 0.65 |
| Logistic | news_new | 56.9% | 0.64 | 0.47 | 0.54 | 0.63 |
| XGBoost | base | 59.2% | 0.63 | 0.59 | 0.61 | 0.61 |
| XGBoost | news_old | 58.4% | 0.60 | 0.69 | 0.64 | 0.64 |
| XGBoost | news_new | 59.2% | 0.61 | 0.67 | 0.64 | 0.62 |

Saved model (picked by CV): logistic / base.

## Q4: spike >15% within 20 days (test, 39.7% of days)
| Model | Features | Accuracy | Spike precision | Spike recall | Spike F1 |
|---|---|---|---|---|---|
| majority (never spike) | - | 60.3% | 0 | 0 | 0 |
| always spike | - | 39.7% | 0.40 | 1.00 | **0.57** |
| **Tree** | **base** | **62.2%** | 0.52 | 0.53 | 0.53 |
| Tree | news_new / news_all / gui | 32.6% | 0.26 | 0.38 | 0.31 |
| XGBoost | base | 61.8% | 0.53 | 0.38 | 0.44 |
| XGBoost | market (CV best) | 52.8% | 0.41 | 0.45 | 0.43 |

Tree rules: `results/q4_tree_rules.txt`. Tree plot: `results/q4_tree.png`. The main split is BDI level ≤ 1754 (spikes are more likely from a low base).
Spikes come in multi-week runs, so the test has only about 13 independent 20-day windows. These numbers are very uncertain.

## Q5: what-if (latest test day 2026-03-31, BDI 1995)
Model: XGBoost / news_new_extra, the news model with the best train CV. News features go to the train 10th/90th percentile; oil changes as listed (`results/q5_scenario_inputs.csv`).

| Scenario | Predicted 5-day change | Predicted BDI |
|---|---|---|
| Best: calm news, oil flat | −1.2% | 1972 |
| Base: actual latest data | −1.1% | 1973 |
| Worst: heavy disruption, Brent and VLSFO +10% | −0.5% | 1986 |
| (actual BDI 5 days later) | (+8.3%) | (2161) |

The GUI model (XGBoost / gui) gives −0.8% / +0.7% / +0.5%. **The scenarios barely move the forecast** (about ±1%). The model has learned almost nothing from news or oil.

## Takeaways
1. **Simple models beat naive, but only a little.** Ridge on BDI history alone: RMSE 0.088 vs 0.097 for "no change" (~9% lower), direction right 67% vs 54%. The block-bootstrap 95% range for the RMSE gain still includes zero (−0.021 to +0.003).
2. **News does not add predictive power on test.** Every news set is as good as or worse than BDI history alone (Ridge direction 58% with news vs 67% without). Plain OLS with news overfits badly.
3. **The NLP upgrade (fine-tuned FinBERT) does not beat the old FinBERT/keyword features.** Both are within noise. Embeddings and topics make things worse.
4. **Momentum is what moves the BDI.** Yesterday's change, Supramax and Capesize momentum, and mean-reversion over 1-4 weeks. News coefficients are not significant (HAC errors).
5. XGBoost does not beat Ridge: the signal is weak and nearly linear.
6. Q3: logistic on BDI and market data gets 68% vs 54%. Q4: no model beats "always predict spike" on spike F1. Only the BDI-history models (tree 62%, XGBoost 62%) beat the majority on accuracy (60%), and only barely.
7. Uncertainty: ~55 independent test weeks, so about ±13 points on any accuracy (95%). Treat this as one year of evidence, not proof.
