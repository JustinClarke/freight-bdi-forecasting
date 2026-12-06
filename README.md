# From Headlines to Freight Rates

Predicting the **Baltic Dry Index (BDI)** five trading days ahead from its own price history plus one
news signal, built from scraped shipping headlines. BITS MPBA G513 group project (NLP).

The BDI is a daily price index for shipping dry bulk cargo (iron ore, coal, grain). The question: does
shipping news carry information beyond what the price history already tells us?

## Headline results (test period Mar 2025 - Mar 2026, 267 trading days)

| Model | Direction right | RMSE of 5-day % change |
|---|---|---|
| Naive: no change / always "up" | 54.3% | 0.0970 |
| Ridge, BDI history only | 67.0% | 0.0883 |
| **Ridge + news feature (the app's model)** | **67.8%** | **0.0876** |

- **History does the work.** Ridge on BDI history beats the naive baseline clearly.
- **News adds little.** The gain from the news feature (0.0876 vs 0.0883) is inside the noise. In 2021-24
  the news-BDI link is near zero; it only appears in 2025-26, so a model trained earlier cannot learn it.
  Details: [notes/model-results.md](notes/model-results.md).
- **XGBoost and larger feature sets did not beat Ridge.**

## Quick start

```bash
make setup      # once: creates ~/.venvs/freight and installs requirements.txt (large download)
make app        # opens the Streamlit app on http://localhost:8501
make stop       # stops it
make test       # checks the app logic
make help       # everything else
```

Built on Python 3.14 (macOS), CPU only. The two fine-tuned models must exist in
`~/freight_models/{effect,relevance}` (kept outside the project folder to keep iCloud light).
Recreate them with `make finetune`.

## Explore the project

For a quick walkthrough, follow this order:

1. Read this overview and the headline results above.
2. Open the executed [notebook](notebooks/freight_nlp_bdi.html) for the analysis narrative, or
   [the notebook source](notebooks/freight_nlp_bdi.ipynb) to inspect and rerun the work.
3. Read [model results](notes/model-results.md), then [NLP evaluation](notes/nlp-evaluation.md) and
   [topic findings](notes/topic-findings.md) for the supporting evidence.
4. Trace the processing steps in `scripts/`, using each script's Input/Output/Usage header and the
   [build plan](notes/build-plan.md) as a map.
5. Run the app with `make app`; its input and feature contract is in
   [gui_contract.md](models/gui_contract.md).

The folders follow the data flow: `scripts/` creates and analyzes `data/`; model scripts write
`models/` and `results/`; the app and notebook consume those outputs. Files in `data/`, `models/`,
and `results/` are checked-in reference inputs and outputs so the analysis and app can be explored
without rerunning slow model downloads or network collection.

## The app

A Streamlit app with a left menu: **Overview**, **Try your headlines**, **How it works**, **Model accuracy**.
Type headlines, press **Run analysis**, and see the forecast shift. Two modes:

- **Add to this week's news:** your headlines join the real week's headlines and the news feature is
  recomputed. Closest to a real forecast.
- **Stress test:** only your headlines are scored, then blended with the real week:
  `blended = w x typed share + (1 - w) x real-week share`, `w = n / (n + 20)`, n = relevant typed
  headlines. This is a **hypothetical scenario, not a forecast**, and it is labelled that way.

What to know when reading results:
- With one relevant headline the weight is only ~4.8%, so results take just a few values.
  The app warns below 5 relevant headlines.
- The news feature, `ft_up_share`, counts only headlines labelled **up**. A neutral (*none*) headline
  counts as not-up, so *none* and *down* have the same effect. This is how the model was trained.
- The relevance filter is imperfect: some corporate-results headlines pass as "shipping".
- The BDI-history inputs are fixed at the latest real day (2026-03-31), so only the news part moves.

How typed headlines become model input: [models/gui_contract.md](models/gui_contract.md).

## How the pipeline fits together

```
scrape_headlines -> score_headlines (FinBERT, keywords) -> zeroshot_headlines
        -> embed_topics (BERTopic)       fetch_market (Brent, iron ore)
        -> finetune_headlines (effect + relevance models, on 600 LLM-labelled headlines)
              |
   build_weekly + build_daily  ->  data/daily.csv   (one row per trading day, 7-day news window)
              |
   train_models (Q1-Q5, all tuning inside train only) -> train_gui_model -> models/gui_ridge.joblib
              |
   app/app.py   +   notebooks/freight_nlp_bdi.ipynb   +   results/ and notes/
```

| Folder | Contents |
|---|---|
| `app/` | Streamlit interface and app logic checks |
| `scripts/` | Scraping, NLP scoring, feature building, training, and evaluation pipeline |
| `data/` | Source/reference CSVs, labeled examples, and derived modeling tables; embeddings are the large `.npy` input |
| `models/` | Saved models required by the app and the app's feature contract |
| `results/` | Generated metrics, plots, tables, and scenario outputs used by the write-ups |
| `notebooks/` | Executed analysis in editable `.ipynb` and browseable `.html` forms |
| `notes/` | Project log, [build plan](notes/build-plan.md), [model results](notes/model-results.md), [finetuning](notes/finetune-results.md), [NLP evaluation](notes/nlp-evaluation.md), [GUI sensitivity](notes/gui-sensitivity.md), and [demo rehearsal](notes/demo-rehearsal.md) |
| `_archive/` | Historical Databricks-era exports; retained for provenance, not part of the current run path |

## Rebuilding

- `make reproduce` rebuilds the tables from saved headline scores, retrains the models and runs the
  tests. Fast, no downloads.
- The slow steps (`make scrape fetch-market score zeroshot embed finetune`) load large models or use
  the network. Run **one at a time**, then `make reproduce`. `make data-heavy` prints the order.
- `data/prices.csv` (BDI and sub-index history) is a provided input, not produced by a script.
- `make reproduce` regenerates `models/gui_bundle.joblib` in its old form; `train_gui_model.py` then
  rebuilds `gui_ridge.joblib` from it, which is why the order matters.
- Scraped headlines change over time, so a full re-scrape will not reproduce today's numbers exactly.
  The saved data files are the reference.

## Method safeguards

- **Time-based split:** train up to 2025-02-28, test from 2025-03-07 (5-day gap so train targets never
  overlap test days).
- **No leakage:** every setting (Ridge alpha, tree depth, fine-tuning) is chosen with
  `TimeSeriesSplit(gap=5)` inside train only; the test set is used once for final numbers.
- **Baselines always shown** next to every result.
- **Labels are LLM-generated, not human.** A human agreement check is still to do.
- **Honest limits:** the news effect is small and unstable across years; see [notes/](notes/).
