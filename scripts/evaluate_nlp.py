"""
Compares every NLP method on the 200 test headlines labelled by the LLM.

Questions answered:
  1. Freight effect (up/down/none): which method gets it right most often?
  2. FinBERT on its own job (financial tone): does FinBERT itself work?
  3. Disruption flag: keyword list vs zero-shot.
  4. Relevance (is the headline about dry bulk at all?): fine-tuned vs zero-shot.
  5. A few examples where plain FinBERT and the freight label disagree.

Input:  data/labels/labels_final.csv   (LLM labels, test split only)
        data/headlines_scored.csv      (FinBERT + keyword flags; hid = row position)
        data/headlines_zeroshot.csv    (zero-shot topic and effect)
        data/headlines_finetuned.csv   (fine-tuned FinBERT effect and relevance)
        data/finetune_metrics.json     (TF-IDF baseline numbers, reused)
Output: results/nlp_eval.csv           (tidy: task, method, metric, value)
        results/nlp_eval_effect.png    (macro-F1 by method, freight effect)
        results/nlp_eval_examples.csv  (disagreement examples for the slides)

Usage:
    OMP_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/evaluate_nlp.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
EFFECTS = ["up", "down", "none"]
SENTS = ["positive", "negative", "neutral"]


def load_test() -> pd.DataFrame:
    """LLM-labelled test rows joined with every method's predictions (on hid)."""
    lab = pd.read_csv(DATA / "labels" / "labels_final.csv")
    lab = lab[lab["split"] == "test"].copy()

    scored = pd.read_csv(DATA / "headlines_scored.csv",
                         usecols=["headline", "label", "sentiment", "is_disruption", "rate_signal"])
    scored = scored.rename(columns={"headline": "headline_scored", "label": "finbert_label",
                                    "is_disruption": "kw_disruption"})
    scored["hid"] = scored.index  # hid = row position in headlines_scored.csv
    zs = pd.read_csv(DATA / "headlines_zeroshot.csv", usecols=["hid", "zs_topic", "zs_effect"])
    ft = pd.read_csv(DATA / "headlines_finetuned.csv", usecols=["hid", "ft_effect", "ft_p_relevant"])

    df = lab.merge(scored, on="hid", how="left").merge(zs, on="hid", how="left").merge(ft, on="hid", how="left")
    # Safety check: the join must line up the same headline text
    assert (df["headline"] == df["headline_scored"]).all(), "hid join mismatch"
    assert len(df) == 200 and df[["finbert_label", "zs_effect", "ft_effect"]].notna().all().all()
    return df


def main():
    RESULTS.mkdir(exist_ok=True)
    df = load_test()
    rows = []  # tidy results: task, method, metric, value

    def add(task, method, metric, value):
        rows.append({"task": task, "method": method, "metric": metric, "value": round(float(value), 4)})

    # ---- 1. Freight effect (up/down/none) --------------------------------
    y = df["freight_effect"]
    preds = {
        "Majority baseline (always 'none')": pd.Series("none", index=df.index),
        "Keyword rate words": df["rate_signal"].map({1: "up", -1: "down", 0: "none"}),
        # Naive use of finance tone: good news = rates up. This is the old feature.
        "Plain FinBERT (tone as effect)": df["finbert_label"].map(
            {"positive": "up", "negative": "down", "neutral": "none"}),
        "Zero-shot (NLI)": df["zs_effect"],
        "Fine-tuned FinBERT": df["ft_effect"],
    }
    for name, p in preds.items():
        add("freight_effect", name, "accuracy", accuracy_score(y, p))
        add("freight_effect", name, "macro_f1", f1_score(y, p, labels=EFFECTS, average="macro", zero_division=0))
    # TF-IDF + LogReg: reuse the test numbers already computed in finetune_effect
    tfidf = json.loads((DATA / "finetune_metrics.json").read_text())["tasks"]["effect"]["tfidf"]["test"]
    add("freight_effect", "TF-IDF + LogReg", "accuracy", tfidf["accuracy"])
    add("freight_effect", "TF-IDF + LogReg", "macro_f1", tfidf["macro_f1"])

    # ---- 2. FinBERT on its own job: financial tone -----------------------
    s = df["general_sentiment"]
    add("finbert_tone", "Plain FinBERT", "accuracy", accuracy_score(s, df["finbert_label"]))
    add("finbert_tone", "Plain FinBERT", "macro_f1",
        f1_score(s, df["finbert_label"], labels=SENTS, average="macro", zero_division=0))
    add("finbert_tone", "Majority baseline", "accuracy", (s == s.mode()[0]).mean())

    # ---- 3. Disruption flag ----------------------------------------------
    d = df["is_disruption"].astype(int)
    disrupt = {
        "Keyword list": df["kw_disruption"].astype(int),
        "Zero-shot topic": df["zs_topic"].isin(["disruption", "port_congestion"]).astype(int),
    }
    for name, p in disrupt.items():
        add("disruption", name, "precision", precision_score(d, p, zero_division=0))
        add("disruption", name, "recall", recall_score(d, p, zero_division=0))
        add("disruption", name, "f1", f1_score(d, p, zero_division=0))

    # ---- 4. Relevance (topic != other) -----------------------------------
    r = (df["topic"] != "other").astype(int)
    relev = {
        "Always relevant": pd.Series(1, index=df.index),
        "Zero-shot topic": (df["zs_topic"] != "other").astype(int),
        "Fine-tuned FinBERT": (df["ft_p_relevant"] > 0.5).astype(int),
    }
    for name, p in relev.items():
        add("relevance", name, "accuracy", accuracy_score(r, p))
        add("relevance", name, "f1", f1_score(r, p, zero_division=0))
        add("relevance", name, "macro_f1", f1_score(r, p, average="macro", zero_division=0))

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "nlp_eval.csv", index=False)

    # ---- 5. Disagreement examples ----------------------------------------
    # Plain FinBERT says one direction, the LLM freight label says the opposite
    # (e.g. "attack in the Red Sea" = negative tone, but rates go up).
    opp = df[((df["finbert_label"] == "negative") & (y == "up"))
             | ((df["finbert_label"] == "positive") & (y == "down"))].copy()
    opp["len"] = opp["headline"].str.len()
    neg_up = opp[opp["finbert_label"] == "negative"].sort_values("len").head(4)
    pos_down = opp[opp["finbert_label"] == "positive"].sort_values("len").head(2)
    ex = pd.concat([neg_up, pos_down])
    if len(ex) < 6:  # top up with negative->none style mismatches if short
        extra = df[(df["finbert_label"] != "neutral") & (y == "none")].copy()
        extra["len"] = extra["headline"].str.len()
        ex = pd.concat([ex, extra.sort_values("len").head(6 - len(ex))])
    ex = ex[["hid", "headline", "finbert_label", "freight_effect", "ft_effect", "zs_effect"]]
    ex.to_csv(RESULTS / "nlp_eval_examples.csv", index=False)

    # ---- Chart: macro-F1 for freight effect ------------------------------
    eff = res[(res["task"] == "freight_effect") & (res["metric"] == "macro_f1")].sort_values("value")
    colors = ["#257de0" if m == "Fine-tuned FinBERT" else "#b4b4b4" for m in eff["method"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.barh(eff["method"], eff["value"], color=colors, height=0.6)
    for b, v in zip(bars, eff["value"]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=10, color="#191919")
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("macro-F1 (higher is better; each class counts equally)", color="#666666")
    ax.set_title("Freight effect (up/down/none) on 200 test headlines, vs LLM labels",
                 fontsize=11, loc="left", color="#191919")
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.tick_params(axis="x", colors="#666666")
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / "nlp_eval_effect.png", dpi=150)
    plt.close(fig)

    # ---- Print summary ---------------------------------------------------
    print(f"Test rows: {len(df)}; freight_effect counts: {y.value_counts().to_dict()}")
    for task, g in res.groupby("task", sort=False):
        print(f"\n== {task}")
        print(g.pivot(index="method", columns="metric", values="value").round(2).to_string())
    print("\n== disagreement examples")
    print(ex.to_string(index=False))
    print(f"\nSaved -> results/nlp_eval.csv, nlp_eval_effect.png, nlp_eval_examples.csv")


if __name__ == "__main__":
    main()
