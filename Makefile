# Freight news -> BDI forecast. Run `make help` for the list of commands.
# Everything runs locally with the venv below (kept outside the iCloud folder on purpose).

VENV   ?= $(HOME)/.venvs/freight
PY     := $(VENV)/bin/python
THREADS = OMP_NUM_THREADS=4 MKL_NUM_THREADS=4     # keeps RAM and heat in check
PORT   ?= 8501

.PHONY: help setup app start stop test reproduce notebook evaluate sensitivity rehearsal \
        data-light data-heavy fetch-market scrape score zeroshot embed finetune clean-cache

help:  ## Show this list
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup:  ## Create the venv and install requirements.txt (big download: torch, transformers)
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.txt

# ---------------------------------------------------------------- the app
app:  ## Start the Streamlit app (default http://localhost:8501)
	$(THREADS) $(VENV)/bin/streamlit run app/app.py --server.port $(PORT)

stop:  ## Stop any running Streamlit server
	-pkill -f "streamlit run"
	@sleep 1; pgrep -fl streamlit >/dev/null && echo "still running" || echo "no streamlit running"

test:  ## Check the app logic (no server needed, ~1 min)
	$(THREADS) $(PY) app/test_app_logic.py

# ---------------------------------------------------------------- rebuild from saved data (fast, no downloads)
reproduce: data-light  ## Rebuild tables, retrain models, re-run the app tests
	$(THREADS) $(PY) scripts/train_models.py        # also rewrites the old 30-feature comparison bundle
	$(THREADS) $(PY) scripts/train_gui_model.py     # must run AFTER train_models: it reads that bundle
	$(MAKE) test

data-light:  ## Weekly + daily modelling tables from the saved headline scores
	$(PY) scripts/build_weekly.py
	$(THREADS) $(PY) scripts/build_daily.py

evaluate:  ## NLP method comparison (writes results/nlp_eval*)
	$(THREADS) $(PY) scripts/evaluate_nlp.py

sensitivity:  ## How strongly the news feature moves the forecast
	$(THREADS) $(PY) scripts/gui_sensitivity.py

rehearsal:  ## Score the live-demo headline list (results/demo_rehearsal.csv)
	$(THREADS) $(PY) scripts/demo_rehearsal.py

notebook:  ## Re-run the notebook and refresh its HTML copy (~seconds, uses saved outputs)
	$(VENV)/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/freight_nlp_bdi.ipynb
	$(VENV)/bin/jupyter nbconvert --to html notebooks/freight_nlp_bdi.ipynb

# ---------------------------------------------------------------- full data pipeline (SLOW: run one step at a time)
data-heavy:  ## Print the heavy pipeline order; run the steps yourself
	@echo "Slow steps, in order. Run ONE at a time (each loads big models or hits the network):"
	@echo "  make scrape fetch-market score zeroshot embed finetune"
	@echo "  then: make reproduce"

scrape:  ## [slow, network] Google News headline scrape (resumable)
	$(PY) scripts/scrape_headlines.py

fetch-market:  ## [network] Brent + iron ore prices, calendar table
	$(PY) scripts/fetch_market.py

score:  ## [slow] FinBERT + keyword scores for every headline
	$(PY) scripts/score_headlines.py

zeroshot:  ## [slow] zero-shot topic/effect labels for every headline
	$(THREADS) $(PY) scripts/zeroshot_headlines.py

embed:  ## [slow] sentence embeddings + BERTopic topics
	$(THREADS) $(PY) scripts/embed_topics.py

finetune:  ## [slow] fine-tune the effect + relevance models into ~/freight_models
	$(THREADS) $(PY) scripts/finetune_headlines.py

clean-cache:  ## Remove Python caches
	find . -name __pycache__ -type d -not -path "./.git/*" -prune -exec rm -rf {} +
