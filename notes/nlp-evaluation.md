# NLP evaluation (step 5)

- What: every NLP method scored against the **LLM labels** on the 200 **test** headlines only.
- Script: `scripts/evaluate_nlp.py`. Numbers: `results/nlp_eval.csv`. Chart: `results/nlp_eval_effect.png`. Examples: `results/nlp_eval_examples.csv`.
- Test counts: none 133, up 40, down 27.

## 1. Freight effect (up / down / none)

| method | accuracy | macro-F1 |
|---|---|---|
| Majority baseline (always "none") | 0.66 | 0.27 |
| Keyword rate words | 0.66 | 0.35 |
| Zero-shot (NLI) | 0.68 | 0.40 |
| Plain FinBERT (positive=up, negative=down) | 0.55 | 0.47 |
| TF-IDF + LogReg | 0.66 | 0.52 |
| **Fine-tuned FinBERT** | **0.68** | **0.62** |

- Accuracy hardly separates the methods: always saying "none" already gets 0.66. Macro-F1 (each class counts equally) is the fair score here.
- Fine-tuned FinBERT is the kept seed (seed 0); 3-seed mean is 0.61 ± 0.02 (see `finetune-results.md`).

## 2. FinBERT on its own job (financial tone)

| method | accuracy | macro-F1 |
|---|---|---|
| Always "positive" | 0.36 | – |
| Plain FinBERT | 0.62 | 0.63 |

## 3. Disruption flag (LLM `is_disruption`)

| method | precision | recall | F1 |
|---|---|---|---|
| Keyword list | 0.69 | 0.92 | 0.79 |
| Zero-shot (topic = disruption or port_congestion) | 0.84 | 0.67 | 0.74 |

## 4. Relevance (topic is not "other"; 134 of 200 relevant)

| method | accuracy | F1 (relevant) | macro-F1 |
|---|---|---|---|
| Always relevant | 0.67 | 0.80 | 0.40 |
| Zero-shot (topic != other) | 0.66 | 0.74 | 0.62 |
| **Fine-tuned FinBERT (p > 0.5)** | **0.76** | **0.83** | **0.72** |

## 5. Where FinBERT tone and freight effect disagree

| headline | FinBERT | LLM freight label |
|---|---|---|
| Port congestion. Squeezing the fleet | negative | up |
| Shipping firms respond to Houthi attacks in Red Sea | negative | up |
| Shipping delays, cost increases may be on the horizon | negative | up |
| News Maersk halts local ship movements following attack | negative | up |
| Export bans boost Indonesia's onshoring policy | positive | down |
| As China's Renewable Energy Soars, Coal Peak In Sight | positive | down |

- Of the 61 test headlines FinBERT calls negative: 20 are "down", 16 are "up", 25 "none". Negative tone is close to a coin flip for direction.

## Takeaways

- FinBERT works for what it was built for (tone: 0.62 accuracy vs 0.36 guessing), but tone is the wrong question: used as a freight signal it scores 0.55 accuracy, worse than always saying "none".
- Fine-tuning FinBERT on 400 freight-labelled headlines gives the best freight-effect score (macro-F1 0.62 vs 0.52 TF-IDF, 0.47 plain FinBERT, 0.27 baseline).
- Zero-shot is a weak effect classifier (0.40) but a precise disruption detector (0.84 precision); the simple keyword list finds more disruptions (0.92 recall) at the cost of false alarms.
- For relevance, the fine-tuned model is clearly better than zero-shot (0.76 vs 0.66 accuracy).

## Caveats

- Labels come from an LLM, then reviewed by us: they are "LLM labels", not certain truth.
- Only 200 test headlines: accuracy has roughly ±0.06 uncertainty (95%), so gaps under ~0.06 are not meaningful (e.g. zero-shot vs keyword disruption F1).
- Zero-shot hypothesis wording was tuned on the train labels only; the test set was not used for any choice.
- TF-IDF numbers are reused from `finetune_metrics.json`, not re-run.
