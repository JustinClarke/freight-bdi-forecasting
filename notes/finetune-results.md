# Fine-tuned FinBERT results

- What: FinBERT re-trained on our 400 labelled train headlines (new output layer).
- Settings picked by 5-fold cross-validation inside train only; the 200 test headlines were touched once, for the numbers below.
- FinBERT: 3 seeds, mean ± sd. Baseline: TF-IDF words + logistic regression (no randomness, so one run).
- Models saved outside iCloud: `~/freight_models/effect`, `~/freight_models/relevance`.
- Scores for all headlines: `data/headlines_finetuned.csv`. Raw numbers: `data/finetune_metrics.json`.

## effect (up / down / none; test counts [40, 27, 133])

Chosen: FinBERT lr 2e-05, 6 epochs (CV macro-F1 0.55); TF-IDF C=0.3 (CV 0.50).

| model | accuracy | macro-F1 | F1 up | F1 down | F1 none |
|---|---|---|---|---|---|
| FinBERT fine-tuned | 0.71 ± 0.02 | 0.61 ± 0.02 | 0.43 ± 0.06 | 0.58 ± 0.02 | 0.81 ± 0.02 |
| TF-IDF + LogReg | 0.67 ± 0.00 | 0.52 ± 0.00 | 0.51 ± 0.00 | 0.26 ± 0.00 | 0.79 ± 0.00 |

Confusion (rows = true, cols = predicted, order ['up', 'down', 'none']):
- FinBERT seed 0 (kept): [[23, 6, 11], [4, 18, 5], [27, 10, 96]]
- TF-IDF: [[20, 5, 15], [6, 7, 14], [13, 14, 106]]

## relevance (irrelevant / relevant; test counts [66, 134])

Chosen: FinBERT lr 2e-05, 5 epochs (CV macro-F1 0.73); TF-IDF C=0.3 (CV 0.63).

| model | accuracy | macro-F1 | F1 irrelevant | F1 relevant |
|---|---|---|---|---|
| FinBERT fine-tuned | 0.77 ± 0.01 | 0.73 ± 0.02 | 0.64 ± 0.04 | 0.83 ± 0.01 |
| TF-IDF + LogReg | 0.73 ± 0.00 | 0.67 ± 0.00 | 0.53 ± 0.00 | 0.82 ± 0.00 |

Confusion (rows = true, cols = predicted, order ['irrelevant', 'relevant']):
- FinBERT seed 0 (kept): [[37, 29], [18, 116]]
- TF-IDF: [[30, 36], [17, 117]]

## In plain words

- Macro-F1 averages the score of each class equally, so the rare up/down classes count as much as the common 'none'.
- Runtime: 43.5 min on Apple Silicon (mps).
