# GUI news sensitivity: is the Replace-mode swing real?

Script: `scripts/gui_sensitivity.py` (reproduces everything). Chart: `results/gui_news_sensitivity.png`. Scenarios: `results/gui_three_scenarios.csv`.

## Verdict
The swing is the model doing exactly what its formula says, but **far outside the data it was trained on**. It is an extrapolation artifact, not evidence that news matters. Back-tests (RMSE 0.0876 vs 0.0883, direction 67.8% vs 67.0%) say news adds nothing measurable.

## 1. The news term in plain language
| | value |
|---|---|
| ft_up_share mean / std (scaler) | 0.3155 / 0.0969 |
| Ridge coefficient, standardised | +0.0040 (per 1 std) |
| Raw coefficient | **+0.41 pp of 5-day return per +10 points of share** (4.13 pp per 100 points) |
| Intercept | +0.58 pp |

Each 10 points of "up" share, the forecast moves 0.41 pp. A straight line, so going from 0% to 100% share is a 4.1 pp swing.

## 2. Where real data lives (daily.csv, share of relevant headlines read "up")
| set | min | 5th | median | 95th | max |
|---|---|---|---|---|---|
| train | 0.040 | 0.167 | 0.310 | 0.483 | 0.643 |
| test | 0.102 | 0.186 | 0.299 | 0.497 | 0.671 |
| all | 0.040 | 0.174 | 0.308 | 0.490 | 0.671 |

- Real weeks never reached 0% or 100% (zero days at either end), each real week has dozens of relevant headlines (latest: 113 of 132).
- Latest real week: 51.3%, z = +2.04 (already above the 95th percentile).
- Replace mode with 1 headline: 100% is z = +7.07 (3.4 std above the data max); 0% is z = -3.26 (0.4 std below the min, 3 times the typical distance).

## 3. Decomposition (pp of 5-day return)
| part | today 51.3% | bullish 100% | bearish 0% |
|---|---|---|---|
| intercept | +0.576 | +0.576 | +0.576 |
| BDI history (fixed) | -1.066 | -1.066 | -1.066 |
| news | +0.817 | **+2.826** | **-1.303** |
| total | **+0.33%** (BDI 2002) | **+2.34%** (2042) | **-1.79%** (1959) |

News contribution on the grid: -1.30 (0%), -0.27 (25%), +0.76 (50%), +1.79 (75%), +2.83 (100%) pp. Inside the 5-95% band (17-49%) it ranges only -0.58 to +0.72 pp; over [min,max] -1.14 to +1.47 pp.

## 4. Realistic news effect
- Std of the 5-day change in share: 0.124 (train 0.128, test 0.107). A move of that size changes the forecast by **about 0.5 pp** (0.44 on test).
- The whole 5-95% band is worth 1.3 pp. Replace mode's +2.0 / -2.1 pp is 4x a typical week's move.
- For scale, the test RMSE of the 5-day change is 8.8 pp, so even 0.5 pp is inside the noise.
- Add mode, one headline: share moves ~0.4 pts, forecast ~0.02 pp (113 real headlines dilute it).

## 5. Sign, monotone, granularity
- Monotone increasing and sign-correct everywhere (checked on a 0..1 grid). Not the problem.
- Problem: granularity. Share = ups / relevant typed headlines, so one headline is 0% or 100% (step 4.1 pp); 3 headlines step 1.4 pp; 10 step 0.41 pp; 30 step 0.14 pp.
- All up / all down give +2.34 / -1.79 for 1, 3, 10 and 30 headlines (identical). Half up: 3 headlines 33% (-0.42), 10 and 30 headlines 50% (+0.27). One neutral "none" headline that is relevant also counts as a "not up" and pushes toward 0%.

## 6. Three scenarios (fine-tuned scores, 6 headlines each; baseline +0.33%, share 51.3%, BDI 1995 now, 2002 forecast)
| scenario | mode | share after | forecast | BDI in 5d |
|---|---|---|---|---|
| bullish (6/6 "up") | add | 53.8% | +0.43% | 2004 |
| bullish | replace | 100% | +2.34% | 2042 |
| bearish (6 relevant, 0 "up") | add | 48.7% | +0.22% | 1999 |
| bearish | replace | 0% | -1.79% | 1959 |
| neutral (2 relevant "none", 4 irrelevant) | add | 50.4% | +0.29% | 2001 |
| neutral | replace | **0%** | **-1.79%** | 1959 |

Neutral headlines in Replace mode give the same result as a bearish week, because "none" counts as "not up" and only 2 headlines are relevant. This is the clearest sign of the artifact.

Fixes on the same scenarios (replace mode; forecast %, BDI):
| fix | bullish | bearish | neutral |
|---|---|---|---|
| none (as is) | +2.34 (2042) | -1.79 (1959) | -1.79 (1959) |
| (a1) clip to 5-95% [17.4%, 49.0%] | +0.23 (2000) | -1.08 (1974) | -1.08 (1974) |
| (a2) clip to min-max [4.0%, 67.1%] | +0.98 (2014) | -1.63 (1963) | -1.63 (1963) |
| (b) shrink: typed headlines + 20 pseudo-headlines at this week's real share | +0.79 (2011) | -0.16 (1992) | +0.13 (1998) |
| (b-alt) require >=20 typed headlines | blocked (6) | blocked | blocked |
| (c) label only | unchanged | unchanged | unchanged |

Notes: (a1) makes bullish fall below baseline (+0.23 < +0.33) because today's 51.3% is itself above the 95th percentile; (a2) leaves neutral at -1.63, still wrong. (b) is the only fix that handles the neutral case sensibly, but is just Add mode with a heavier weight on typed headlines.

## 8. Reviewer claim: "Replace mode shows the model responds sensibly to news, so news matters"
**Not supported.** Replace mode only shows that a linear model with a positive coefficient moves in the direction of its input (a mechanical property, true of any fitted coefficient, including noise). Whether the coefficient predicts anything is a test question, and the test says no: RMSE 0.0876 vs 0.0883 and direction 67.8% vs 67.0%, differences well inside noise (~55 independent test weeks, +-13 pts). In earlier results every other news set was no better than BDI history alone, and XGBoost/Ridge showed no significant news effect. The honest claim is "news is wired in and behaves sensibly; it does not improve the forecast".

## Takeaways
1. News term = 0.41 pp per +10 pts of share, linear, positive, sign-correct.
2. Real weeks sit at 4-67% (5-95%: 17-49%). Replace mode with a few headlines gives 0% or 100%, up to 7 std from the mean.
3. Most of the 2.0 pp swing (versus about 0.5 pp for a normal week) is out-of-range extrapolation.
4. A realistic weekly news move is about 0.5 pp; Add mode (about 0.02 pp per headline) is the realistic, honest view.
5. With 1 headline, share is 0 or 100. Neutral relevant headlines ("none") count as "not up" and produce a bearish -1.79%.
6. Back-tests: news adds nothing measurable, so large swings must not be read as predictive.
7. Recommended: label Replace mode as a stress test, and shrink the typed share toward the real week (fix b) or hide Replace.

## Recommendation (classroom demo: honest and simple)
Choose **(c) plus (b)**: keep Replace but call it "Stress test: what if this week's news were only these headlines (not a forecast)", and compute the share with pseudo-counts so a few headlines cannot reach 0% or 100%. Add a warning when the share is outside the real 5-95% band. If the team wants zero explaining, simply default to Add mode and remove Replace. Clipping alone (a) is easy but hides the problem and leaves neutral headlines at -1.1 to -1.6 pp.

Sketch (in `news_share`, replace branch):
```python
M = 20                                    # typed headlines count as a small sample
share, n_rel = up_share(typed)
if n_rel == 0: ...keep real value...
else:
    base, _ = up_share(real)
    share = (n_rel * share + M * base) / (n_rel + M)    # shrink toward this week's real share
```
and in `main()`:
```python
if not (p5 <= new_share <= p95):         # p5, p95 = 0.174, 0.490 from daily.csv
    st.warning("Share is outside the 5-95% range of real weeks; the model has little evidence here.")
```
