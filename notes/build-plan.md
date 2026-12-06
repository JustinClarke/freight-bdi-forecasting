# Build plan: shared spec for every script, model, notebook and the GUI

Every agent follows this file. If something here is wrong, say so in your report and don't silently do something else.

Python: `~/.venvs/freight/bin/python`. Style: short docstring with Input/Output/Usage and plain-language comments, like `scripts/score_headlines.py`. The user wants **simple logic and numbers that speak for themselves**, nothing that needs a long defence in a presentation.

## Forecast setup
- **One row per BDI trading day**, from the first day news exists (2021-04-01) to the last day news exists (2026-03 end); drop rows whose target is missing.
- **Horizon: 5 trading days ahead** (about one week).
  - `bdi_t5` = BDI 5 trading days later (Q1 target, a number)
  - `ret_t5` = `bdi_t5 / bdi - 1` (the % change, a fairer regression target)
  - `up_t5` = 1 if `bdi_t5 > bdi` (Q3)
  - `spike_20d` = 1 if BDI is > 15% above today at any point in the next 20 trading days (Q4)
- **Split by time:** train = rows dated up to 2025-02-28, test = rows from 2025-03-07 onward (a 5-day gap so train targets never overlap test days). Same calendar split as `data/weekly.csv`.
- **Tuning only inside train** with `TimeSeriesSplit` (with a gap of 5 rows). The test set is touched once, for the final numbers.

## Features (all known on day t, never later)
- **BDI history:** `bdi`, returns over the last 1, 5 and 20 trading days, 20-day volatility. Capesize, Panamax and Supramax 5-day returns, using yesterday's values (same-day sub-indices are part of the BDI).
- **Market:** VLSFO Singapore level and 5-day change, Brent (`BZ=F`) and iron ore 62% (`TIO=F`) 5-day changes, from `data/market_daily.csv`. Forward-fill gaps to BDI trading days, using past values only.
- **Calendar:** month, and a flag for the weeks around Chinese New Year.
- **News, trailing 7 calendar days up to and including day t** (built by `scripts/build_daily.py`):
  - `n_news`, `n_relevant` (fine-tuned relevance p > 0.5)
  - `finbert_sent` (plain FinBERT, the old feature), `finbert_sent_rel` (relevant headlines only)
  - `ft_effect` = mean fine-tuned `p_up - p_down` over relevant headlines; `ft_up_share`, `ft_down_share`
  - `zs_disrupt_share` (zero-shot topic in disruption or port_congestion), `kw_disrupt_count` (old keyword flag)
  - Embedding PCA (10 components) and BERTopic shares as optional extras. Fit PCA on train only.
- Also keep each news feature lagged by 5 trading days (the "news 1 and 2 weeks ago" from the slides).

## Feature sets: the key test from the slides
1. `base`: BDI history only
2. `market`: base + market + calendar
3. `news_old`: market + FinBERT and keyword features (what we had before)
4. `news_new`: market + fine-tuned, zero-shot and relevance features (the NLP upgrade)

## Models (Q numbers from the slides)
- **Naive baselines, always shown first:** tomorrow = today (`bdi_t5 = bdi`); always predict the majority class.
- **Q1 (BDI in 5 days):** OLS linear regression on `ret_t5`, converted back to a BDI level. Report RMSE, MAE and R² on the level and on the % change, against naive.
- **Q2 (what moves the BDI):** multiple regression with standardised coefficients and p-values (statsmodels, HAC errors), plus permutation importance.
- **Ridge regression** on the same target (alpha from `TimeSeriesSplit` in train). If Ridge does not clearly beat naive, document that and try **XGBoost regressor** (small trees, early stopping on a train-only validation slice). Compare all three in one table.
- **Q3 (up or down):** logistic regression; also XGBoost classifier for comparison. Accuracy, precision, recall, F1 and confusion matrix.
- **Q4 (spike within 20 days):** decision tree (max_depth ≤ 4, so it reads as rules; class_weight balanced); also XGBoost. Report recall and precision for spikes, and print the tree's rules.
- **Q5 (what-if):** use the Q1 model. Best case = calm news, stable oil; base = latest conditions; worst = heavy disruption/negative news, higher oil. Show the predicted BDI and % change for each.

## Output files
- `data/daily.csv`: the modelling table (`scripts/build_daily.py`)
- `scripts/train_models.py` writes `results/metrics.csv`, `results/*.png` and `models/*.joblib`. The `models/` files are small sklearn/xgboost models and are fine to keep in the project. The fine-tuned transformers live in `~/freight_models/`.
- `notebooks/freight_nlp_bdi.ipynb`: the documented story, executed with outputs
- `app/app.py`: the Streamlit GUI (type headlines, see the predicted BDI change)

## Machine limits (the user asked to keep RAM and temperature in check)
- **Only one heavy job at a time.** A transformer model on MPS, or applying a model to all 16k headlines, never runs alongside another. If another script is already using the GPU, wait for it to finish.
- **Limit CPU threads:** run scripts with `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`; sklearn `n_jobs` ≤ 4; XGBoost `n_jobs=4`, `tree_method="hist"`.
- **Transformer inference batch size** ≤ 32. Free models when done (`del model; torch.mps.empty_cache()`).
- **No big hyperparameter grids.** Keep searches small (≤ 20 combos for XGBoost).
- **Reuse saved outputs** (embeddings, scored CSVs) instead of recomputing.
- **The GUI loads each model once** (`st.cache_resource`) and scores only the typed headlines.
