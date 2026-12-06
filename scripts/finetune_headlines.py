"""
Fine-tunes FinBERT on our own shipping labels, so it learns that "bad" news like
Red Sea attacks pushes freight rates UP. Trains two models:
  effect    : freight_effect = up / down / none   (what the news does to the BDI)
  relevance : relevant = topic != "other"         (is it shipping news at all?)
A TF-IDF + logistic regression baseline is trained on the same rows for comparison.

Test rows (split=test, 200) are used ONLY for the final report. All settings
(learning rate, epochs, TF-IDF C) are picked by 5-fold cross-validation inside
the 400 train rows.

Input:  data/labels/labels_final.csv   (600 labelled headlines, train/test split)
        data/headlines_scored.csv      (all 16,283 headlines; hid = row position)
Output: data/headlines_finetuned.csv   (hid, ft_effect, ft_p_up, ft_p_down, ft_p_none,
                                        ft_effect_score = p_up - p_down, ft_p_relevant)
        data/finetune_metrics.json     (all raw numbers)
        notes/finetune-results.md      (short plain-language summary)
        ~/freight_models/effect, ~/freight_models/relevance
            (model weights, kept OUTSIDE the iCloud project folder: ~400MB each)
Note: the 600 labelled headlines also get predictions in headlines_finetuned.csv;
for the 400 train rows these are "seen" by the model, so don't score on them.

Usage:
    ~/.venvs/freight/bin/python scripts/finetune_headlines.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT = Path(__file__).resolve().parent.parent
LABELS_CSV = PROJECT / "data" / "labels" / "labels_final.csv"
ALL_CSV = PROJECT / "data" / "headlines_scored.csv"
OUT_CSV = PROJECT / "data" / "headlines_finetuned.csv"
METRICS_JSON = PROJECT / "data" / "finetune_metrics.json"
NOTES_MD = PROJECT / "notes" / "finetune-results.md"
MODEL_DIR = Path.home() / "freight_models"  # outside iCloud on purpose

MODEL = "ProsusAI/finbert"
MAX_LEN = 64          # headlines are short; 64 tokens covers them
BATCH = 16
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.1     # share of the first epoch spent ramping the learning rate up
LR_GRID = [2e-5, 3e-5, 5e-5]
MAX_EPOCHS = 6        # CV scores every epoch 1..6, so epochs are tuned "for free"
N_FOLDS = 5
SEEDS = [0, 1, 2]
C_GRID = [0.1, 0.3, 1, 3, 10, 30]  # TF-IDF logistic regression strength

TASKS = {
    "effect": ["up", "down", "none"],
    "relevance": ["irrelevant", "relevant"],
}

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- helpers

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def task_labels(df, task):
    """Integer labels for a task, in the order given in TASKS."""
    if task == "effect":
        return df["freight_effect"].map({l: i for i, l in enumerate(TASKS["effect"])}).to_numpy()
    return (df["topic"] != "other").astype(int).to_numpy()


def class_weights(y, n_classes):
    """Rare classes count more in the loss: weight = n / (k * count)."""
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float)


def score(y_true, y_pred, names):
    k = len(names)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=range(k), zero_division=0)),
        "per_class_f1": dict(zip(names, map(float, f1_score(
            y_true, y_pred, average=None, labels=range(k), zero_division=0)))),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(k)).tolist(),  # rows=true
    }


# ---------------------------------------------------------------- FinBERT

def new_model(n_classes, names):
    """FinBERT body + a brand-new classification head (old pos/neg/neutral head dropped)."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    hidden = model.config.hidden_size
    model.classifier = torch.nn.Linear(hidden, n_classes)
    torch.nn.init.normal_(model.classifier.weight, std=model.config.initializer_range)
    torch.nn.init.zeros_(model.classifier.bias)
    model.num_labels = n_classes
    model.config.num_labels = n_classes
    model.config.id2label = dict(enumerate(names))
    model.config.label2id = {n: i for i, n in enumerate(names)}
    return model.to(DEVICE)


def predict_proba(model, tok, texts, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            out.append(torch.softmax(model(**enc).logits, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def train(tok, texts, y, names, lr, epochs, seed, eval_texts=None, eval_y=None):
    """
    Fine-tunes a fresh model. Learning rate warms up then stays flat (no decay),
    so the model after epoch k is the same as one trained for exactly k epochs:
    that lets one CV run score every epoch count.
    Returns (model, list of eval macro-F1 per epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = new_model(len(names), names)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = int(np.ceil(len(texts) / BATCH))
    warmup = max(1, int(WARMUP_FRAC * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(y, len(names)).to(DEVICE))
    enc = tok(list(texts), padding="max_length", truncation=True,
              max_length=MAX_LEN, return_tensors="pt")
    y_t = torch.tensor(y)
    rng = np.random.default_rng(seed)

    epoch_f1 = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(texts))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            logits = model(input_ids=enc["input_ids"][idx].to(DEVICE),
                           attention_mask=enc["attention_mask"][idx].to(DEVICE),
                           token_type_ids=enc["token_type_ids"][idx].to(DEVICE)).logits
            loss = loss_fn(logits, y_t[idx].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if eval_texts is not None:
            pred = predict_proba(model, tok, list(eval_texts)).argmax(1)
            epoch_f1.append(f1_score(eval_y, pred, average="macro",
                                     labels=range(len(names)), zero_division=0))
    return model, epoch_f1


def tune_finbert(tok, texts, y, names):
    """5-fold CV inside train: mean macro-F1 for every (learning rate, epochs)."""
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0)
    grid = {lr: np.zeros(MAX_EPOCHS) for lr in LR_GRID}
    for lr in LR_GRID:
        for f, (tr, va) in enumerate(skf.split(texts, y)):
            t0 = time.time()
            model, f1s = train(tok, texts[tr], y[tr], names, lr, MAX_EPOCHS, seed=0,
                               eval_texts=texts[va], eval_y=y[va])
            grid[lr] += np.array(f1s) / N_FOLDS
            del model
            log(f"    lr={lr:g} fold {f + 1}/{N_FOLDS}: F1 by epoch "
                f"{' '.join(f'{v:.2f}' for v in f1s)}  ({time.time() - t0:.0f}s)")
    best_lr, best_ep = max(((lr, int(np.argmax(v)) + 1) for lr, v in grid.items()),
                           key=lambda p: grid[p[0]][p[1] - 1])
    table = {f"{lr:g}": [round(float(v), 4) for v in grid[lr]] for lr in LR_GRID}
    return best_lr, best_ep, float(grid[best_lr][best_ep - 1]), table


# ---------------------------------------------------------------- TF-IDF baseline

def tfidf_model(C):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return vec, clf


def tune_tfidf(texts, y, names):
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0)
    cv = {}
    for C in C_GRID:
        f1s = []
        for tr, va in skf.split(texts, y):
            vec, clf = tfidf_model(C)
            clf.fit(vec.fit_transform(texts[tr]), y[tr])
            f1s.append(f1_score(y[va], clf.predict(vec.transform(texts[va])),
                                average="macro", labels=range(len(names)), zero_division=0))
        cv[C] = float(np.mean(f1s))
    best = max(cv, key=cv.get)
    return best, cv[best], {str(k): round(v, 4) for k, v in cv.items()}


# ---------------------------------------------------------------- main

def summarise(runs):
    """Mean and sd over seeds for accuracy, macro-F1 and per-class F1."""
    out = {}
    for key in ["accuracy", "macro_f1"]:
        v = [r[key] for r in runs]
        out[key] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    out["per_class_f1"] = {
        c: {"mean": float(np.mean([r["per_class_f1"][c] for r in runs])),
            "sd": float(np.std([r["per_class_f1"][c] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
        for c in runs[0]["per_class_f1"]}
    return out


def main():
    t_start = time.time()
    lab = pd.read_csv(LABELS_CSV)
    train_df = lab[lab["split"] == "train"].reset_index(drop=True)
    test_df = lab[lab["split"] == "test"].reset_index(drop=True)
    log(f"{len(train_df)} train / {len(test_df)} test headlines, device={DEVICE}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    X_tr = train_df["headline"].to_numpy()
    X_te = test_df["headline"].tolist()

    metrics = {"settings": {"model": MODEL, "max_len": MAX_LEN, "batch": BATCH,
                            "weight_decay": WEIGHT_DECAY, "lr_grid": LR_GRID,
                            "max_epochs": MAX_EPOCHS, "folds": N_FOLDS, "seeds": SEEDS,
                            "c_grid": C_GRID}, "tasks": {}}
    final_models = {}

    for task, names in TASKS.items():
        y_tr, y_te = task_labels(train_df, task), task_labels(test_df, task)
        log(f"=== {task}: classes {names}, train counts {np.bincount(y_tr).tolist()}")
        res = {"classes": names, "test_counts": np.bincount(y_te, minlength=len(names)).tolist()}

        # --- baseline: TF-IDF + logistic regression (deterministic, so one run)
        C, cv_f1, cv_table = tune_tfidf(X_tr, y_tr, names)
        vec, clf = tfidf_model(C)
        clf.fit(vec.fit_transform(X_tr), y_tr)
        base = score(y_te, clf.predict(vec.transform(X_te)), names)
        res["tfidf"] = {"C": C, "cv_macro_f1": cv_f1, "cv_table": cv_table,
                        "test": base, "summary": summarise([base])}
        log(f"  TF-IDF: C={C} (CV F1 {cv_f1:.3f}) -> test macro-F1 {base['macro_f1']:.3f}")

        # --- FinBERT: pick lr and epochs by CV inside train
        log(f"  FinBERT CV: {len(LR_GRID)} learning rates x {N_FOLDS} folds x {MAX_EPOCHS} epochs")
        lr, ep, cv_f1, cv_table = tune_finbert(tok, X_tr, y_tr, names)
        log(f"  chose lr={lr:g}, epochs={ep} (CV macro-F1 {cv_f1:.3f})")

        # --- retrain on all 400 train rows with 3 seeds; test only at the end
        runs = []
        for seed in SEEDS:
            t0 = time.time()
            model, _ = train(tok, X_tr, y_tr, names, lr, ep, seed)
            p = predict_proba(model, tok, X_te)
            runs.append(score(y_te, p.argmax(1), names))
            train_pred = predict_proba(model, tok, list(X_tr)).argmax(1)
            runs[-1]["train_macro_f1"] = float(f1_score(y_tr, train_pred, average="macro"))
            log(f"  seed {seed}: test macro-F1 {runs[-1]['macro_f1']:.3f} "
                f"(train {runs[-1]['train_macro_f1']:.3f}) ({time.time() - t0:.0f}s)")
            if seed == SEEDS[0]:
                final_models[task] = model  # keep seed 0, fixed in advance (not picked on test)
            else:
                del model
        res["finbert"] = {"lr": lr, "epochs": ep, "cv_macro_f1": cv_f1, "cv_table": cv_table,
                          "runs": runs, "summary": summarise(runs), "kept_seed": SEEDS[0]}
        s = res["finbert"]["summary"]["macro_f1"]
        log(f"  FinBERT test macro-F1 {s['mean']:.3f} +/- {s['sd']:.3f}")
        metrics["tasks"][task] = res

        out_dir = MODEL_DIR / task
        out_dir.mkdir(parents=True, exist_ok=True)
        final_models[task].save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        log(f"  saved model -> {out_dir}")

    # --- score every headline with the kept models
    allh = pd.read_csv(ALL_CSV, usecols=["headline"])["headline"].fillna("").tolist()
    log(f"Scoring all {len(allh)} headlines...")
    pe = predict_proba(final_models["effect"], tok, allh, batch=128)
    pr = predict_proba(final_models["relevance"], tok, allh, batch=128)
    out = pd.DataFrame({"hid": np.arange(len(allh))})
    out["ft_effect"] = np.array(TASKS["effect"])[pe.argmax(1)]
    for i, n in enumerate(TASKS["effect"]):
        out[f"ft_p_{n}"] = pe[:, i]
    out["ft_effect_score"] = out["ft_p_up"] - out["ft_p_down"]
    out["ft_p_relevant"] = pr[:, 1]
    out.to_csv(OUT_CSV, index=False, float_format="%.5f")
    log(f"Saved {len(out)} rows -> {OUT_CSV.name}")
    log("ft_effect shares: " + out["ft_effect"].value_counts(normalize=True).round(3).to_dict().__str__()
        + f", relevant share: {(out['ft_p_relevant'] > 0.5).mean():.3f}")

    metrics["runtime_min"] = round((time.time() - t_start) / 60, 1)
    metrics["all_headlines"] = {
        "effect_share": out["ft_effect"].value_counts(normalize=True).round(4).to_dict(),
        "relevant_share": round(float((out["ft_p_relevant"] > 0.5).mean()), 4)}
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    write_notes(metrics)
    log(f"Done in {metrics['runtime_min']} min. Wrote {METRICS_JSON.name}, {NOTES_MD.name}")


def write_notes(m):
    def ms(d):
        return f"{d['mean']:.2f} ± {d['sd']:.2f}"

    L = ["# Fine-tuned FinBERT results", "",
         "- What: FinBERT re-trained on our 400 labelled train headlines (new output layer).",
         "- Settings picked by 5-fold cross-validation inside train only; the 200 test "
         "headlines were touched once, for the numbers below.",
         f"- FinBERT: 3 seeds, mean ± sd. Baseline: TF-IDF words + logistic regression "
         "(no randomness, so one run).",
         f"- Models saved outside iCloud: `~/freight_models/effect`, `~/freight_models/relevance`.",
         "- Scores for all headlines: `data/headlines_finetuned.csv`. Raw numbers: "
         "`data/finetune_metrics.json`.", ""]
    for task, r in m["tasks"].items():
        fb, tf = r["finbert"], r["tfidf"]
        L += [f"## {task} ({' / '.join(r['classes'])}; test counts {r['test_counts']})", "",
              f"Chosen: FinBERT lr {fb['lr']:g}, {fb['epochs']} epochs "
              f"(CV macro-F1 {fb['cv_macro_f1']:.2f}); TF-IDF C={tf['C']} "
              f"(CV {tf['cv_macro_f1']:.2f}).", "",
              "| model | accuracy | macro-F1 | " + " | ".join(f"F1 {c}" for c in r["classes"]) + " |",
              "|---|---|---|" + "---|" * len(r["classes"])]
        for name, d in [("FinBERT fine-tuned", fb["summary"]), ("TF-IDF + LogReg", tf["summary"])]:
            L.append(f"| {name} | {ms(d['accuracy'])} | {ms(d['macro_f1'])} | "
                     + " | ".join(ms(d["per_class_f1"][c]) for c in r["classes"]) + " |")
        L += ["", f"Confusion (rows = true, cols = predicted, order {r['classes']}):",
              f"- FinBERT seed {fb['kept_seed']} (kept): {fb['runs'][0]['confusion']}",
              f"- TF-IDF: {tf['test']['confusion']}", ""]
    L += ["## In plain words", "",
          "- Macro-F1 averages the score of each class equally, so the rare up/down "
          "classes count as much as the common 'none'.",
          f"- Runtime: {m['runtime_min']} min on Apple Silicon (mps).", ""]
    NOTES_MD.write_text("\n".join(L))


if __name__ == "__main__":
    main()
