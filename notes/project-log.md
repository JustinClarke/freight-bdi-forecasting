# Project log: Headlines to Freight Rates

## Problem with the first data
- 930 articles, about 3 a week
- Full article text failed, so we had headlines only
- TextBlob scored 58% of headlines as neutral

## Fix: new scrape
- Headlines only, from Google News, Apr 2021 to Mar 2026
- 12 searches focused on dry bulk (iron ore, coal, grain, canals, ports, fuel, ...)
- **16,283 headlines, about 58 a week**

## NLP
- FinBERT (a finance sentiment model) scores each headline from -1 to +1
- Each headline is also flagged if it's about a disruption (canals, attacks, strikes, congestion)

## Weekly dataset
- 256 weeks of BDI, fuel price (VLSFO) and news features
- Train: Apr 2021 to Feb 2025. Test: Mar 2025 to Feb 2026
- Dropped Handymax (it duplicates the BDI)

## First findings
- Last week's BDI move is the strongest predictor
- **Disruption news comes before BDI rises**: the best news signal
- General "good news" doesn't mean a higher BDI, because shipping reads news differently

## NLP upgrade (in progress)
- 600 random headlines labelled by Claude (LLM labels, not human): freight effect up/down/none, tone, disruption, topic
- 400 train / 200 test; rules in `labelling-guide.md`; a review pass fixed 22 inconsistent labels
- **About 1 in 3 headlines isn't about shipping**: noise to filter out
- **Fine-tuned FinBERT** (freight effect up/down/none): test macro-F1 **0.61** vs 0.52 TF-IDF, vs ~0.40 zero-shot
- Zero-shot (DeBERTa): topics OK (F1 0.56), freight effect barely beats always guessing "none"
- BERTopic: 31 clean topics, but no single topic predicts BDI strongly
- Added Brent + iron ore prices (yfinance) and a Chinese New Year flag
- **NLP evaluation** (`nlp-evaluation.md`): FinBERT reads tone fine, but tone ≠ freight effect (FinBERT-as-freight-signal 0.55 acc, below always-"none" 0.66)
- Switched to **daily rows, 5-trading-day horizon** (spec in `build-plan.md`)

## Models (daily rows, 5-trading-day horizon; `model-results.md`)
- 1,242 trading days: 975 train / 267 test
- **Q1 Ridge on BDI history alone: direction right 67% of the time vs 54% naive**; RMSE 0.088 vs 0.097
- Ridge passed the pre-set rule; XGBoost never beat Ridge
- **News adds no power on test**, whether as full sets or as single features
- Why: the news–BDI link was ~0 in 2021–24 but clear in 2025–26 (ft_effect r = +0.17, zero-shot disruption r = +0.28), so the model can't learn it from train
- Q4: no model beats "always spike" on F1

## Deliverables (done 2026-12-06)
- **Notebook** `notebooks/freight_nlp_bdi.ipynb` (+ `.html`): the whole story, runs in ~4 s from saved outputs
- **GUI** `app/app.py`: `~/.venvs/freight/bin/streamlit run app/app.py`
  - Ridge on BDI history + fine-tuned "rates up" share: 67.8% direction vs 67.0% without news, 54.3% naive
  - Plain FinBERT tone was dropped from the GUI: it learned that good-sounding news lowers the BDI

## Next (optional)
- Hand-check ~50 LLM labels to report agreement
- Walk-forward retraining, to test whether news helps in the recent regime

## Live-demo hardening (2026-12-06)
- GUI: "Replace" is now "Stress test (not a forecast)": share shrunk toward the real week (M=20), warning outside 17-49%
- Input limits (30 headlines, 300 chars), irrelevant headlines shown as ignored, "Tone vs freight effect" table
- `scripts/demo_rehearsal.py` + `notes/demo-rehearsal.md`: safe / misfire headline lists and a 60 s script

## Stress-test investigation (2026-12-06)
- Same result for different headlines is **not a bug**: with 1 headline and M=20, the blend only moves ~2.4 points of share, and one headline is only "up" or "down" → two possible outputs (48.9% / 53.7%)
- Pipeline checked: GUI scores reproduce stored labels exactly; no caching of headline scores; Add and Stress are separate branches; Ridge parts sum to `predict()`
- Limits found: "none" counts like "down" in `ft_up_share`; relevance model passes corporate-results headlines (Apple "record sales" p=0.99)
- No code or model changed

## Stress-test transparency (2026-12-06)
- UI only: stress mode now shows typed-only UP share, n relevant / n typed, weight n/(n+20) and worked blend line
- Small-sample warning (n<5) and note that NONE counts like DOWN; labels say "hypothetical"
- No calc/model change: before/after outputs of news_share, predict, forecast_parts identical (==)

## GUI layout redesign (2026-12-06)
- Left nav: Overview / Try your headlines / How it works / Model accuracy
- "Run analysis" button (about 1 s loading screen, then results fade in) replaces Cmd+Enter; Clear button; warning if inputs changed since the last run
- Short plain-English captions and hover tooltips next to the technical terms
- Calculations untouched: 11 snapshot cases identical, test_app_logic passes

## Project packaging (2026-12-06)
- Added `Makefile` (`make help`), `README.md`, `requirements.txt`
- `make app` / `make stop` / `make test`; `make reproduce` rebuilds from saved data (not run, to keep saved results untouched)
