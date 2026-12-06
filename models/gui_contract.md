# GUI contract: how typed headlines become the model's input

## Model used by the app
Bundle: `models/gui_ridge.joblib`, written by `scripts/train_gui_model.py`
(keys: model, features, latest_row, latest_date, test_metrics, compare, alpha, std_coefs).
Model: StandardScaler + Ridge, same setup as `scripts/train_models.py` (alpha grid
[0.1, 1, 10, 100, 1000, 10000], GridSearchCV on RMSE with TimeSeriesSplit(5, gap=5) inside
train only); chosen alpha = 100.

Features in order:
`bdi, bdi_ret1, bdi_ret5, bdi_ret20, bdi_vol20, cape_ret5, pmx_ret5, smx_ret5, ft_up_share`

Call `bundle["model"].predict(X)` with a one-row DataFrame whose columns are exactly
`bundle["features"]` in that order. Output = predicted `ret_t5`;
predicted BDI in 5 trading days = `bdi * (1 + ret_t5)`.

Only **one** feature comes from headlines: `ft_up_share` (standardised coefficient +0.0040, so
more "up" headlines -> higher forecast). The 8 BDI-history features stay at `latest_row`
(the last test day, 2026-03-31).

## Step 1: per-headline scores
| Score | How | Source |
|---|---|---|
| `ft_effect` label | argmax of the fine-tuned effect model `~/freight_models/effect`, softmax over [up, down, none] | scripts/finetune_headlines.py |
| `ft_p_relevant` | fine-tuned relevance model `~/freight_models/relevance`, softmax[:, 1] | same |
| `rel` | 1 if `ft_p_relevant > 0.5` else 0 | scripts/build_daily.py |

FinBERT tone and the disruption keyword flag are shown in the app for information only;
they do not feed the forecast.

## Step 2: the news feature (7 calendar days up to and including day t)
`ft_up_share = sum((ft_effect == "up") * rel) / sum(rel)`, 0 if no headline is relevant
(as `news_features()` in scripts/build_daily.py).

- **Add mode:** typed headlines join the real headlines of the latest window
  (data/headlines_scored.csv + data/headlines_finetuned.csv, 2026-03-25..2026-03-31).
  With no typed headlines this reproduces `latest_row["ft_up_share"]` (checked to 1e-6 in
  app/test_app_logic.py).
- **Stress test (was "Replace"):** share over the typed relevant headlines only, shrunk toward the
  real latest-week share: `(n_rel * typed_share + 20 * base_share) / (n_rel + 20)` so a few headlines
  cannot reach 0% or 100%. If none is relevant, the real value is kept. The app warns when the result
  is outside the 5th-95th percentile of real weeks (data/daily.csv, about 17%-49%). Not a forecast.
- Live-demo limits: 30 headlines, 300 characters each; blank lines ignored.

## Test metrics (Mar 2025 - Mar 2026, 267 days)
| Model | RMSE % change | RMSE BDI level | Direction right |
|---|---|---|---|
| naive (no change) | 0.0970 | 178 | 54.3% (always up) |
| Ridge base (BDI history only) | 0.0883 | 167 | 67.0% |
| **Ridge base + ft_up_share (this app)** | **0.0876** | **167** | **67.8%** |
| Ridge old gui (30 features) | 0.0893 | 168 | 56.9% |
| XGBoost old gui (30 features) | 0.0901 | 168 | 58.8% |

Honest caveat for the GUI: news adds little in back-tests (0.0876 vs 0.0883 RMSE without it,
inside the noise). Expect small changes.

## Earlier comparison model (not used by the app)
`models/gui_bundle.joblib`: XGBoost on the 30-feature "gui" set (BDI history, market,
calendar, FinBERT/keyword/fine-tuned news features and their 5-day lags), written by
`scripts/train_models.py`. Kept only as a comparison (numbers above). Note: re-running
`scripts/train_models.py` regenerates this file in its old form; re-apply this version afterwards.

## Transparency display (stress test)
Display only; no calculation changed. In stress-test mode the result area shows: typed headlines total and relevant (n), typed-only UP share, the weight n/(n+SHRINK_M=20) with the real week keeping 1 - weight, the formula and a worked line with the actual numbers, a small-sample warning when 0 < n < 5, and a note that NONE counts as not-UP, identical to DOWN, in `ft_up_share` (as trained). Labels say "hypothetical"; the heading stays "stress test, not a forecast". Numbers come from `stress_blend()`, which reuses `up_share()`.
