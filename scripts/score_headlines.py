"""
Scores every headline with FinBERT (finance-tuned BERT) and tags shipping themes.

Input:  data/headlines_raw_dedup.csv   (from scrape_headlines.py)
Output: data/headlines_scored.csv

Usage:
    ~/.venvs/freight/bin/python scripts/score_headlines.py
"""

import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT = Path(__file__).resolve().parent.parent
IN_CSV = PROJECT / "data" / "headlines_raw_dedup.csv"
OUT_CSV = PROJECT / "data" / "headlines_scored.csv"
MODEL = "ProsusAI/finbert"
BATCH = 64

# Disruption = anything that slows ships or closes routes. In shipping this
# usually pushes freight rates UP, even though the headline reads as "bad news".
DISRUPTION_TERMS = [
    "red sea", "suez", "panama canal", "hormuz", "black sea", "houthi", "attack",
    "piracy", "sanctions", "war", "blockade", "closure", "closed", "reroute",
    "rerouting", "cape of good hope", "congestion", "strike", "walkout", "delay",
    "typhoon", "hurricane", "storm", "drought", "low water", "queue", "backlog",
]
# Words that describe freight-rate direction directly.
RATE_UP = ["surge", "soar", "jump", "rally", "spike", "climb", "rise", "rises",
           "gain", "highest", "tight", "boost", "rebound", "strong"]
RATE_DOWN = ["slump", "plunge", "fall", "falls", "drop", "decline", "slide",
             "lowest", "weak", "oversupply", "soften", "ease", "tumble", "sink"]


def count_terms(text: str, terms) -> int:
    return sum(bool(re.search(r"\b" + re.escape(t) + r"\b", text)) for t in terms)


def main():
    df = pd.read_csv(IN_CSV)
    df["published_date"] = pd.to_datetime(df["published_date"])
    headlines = df["headline"].fillna("").tolist()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Scoring {len(headlines)} headlines with {MODEL} on {device}...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]

    probs = []
    with torch.no_grad():
        for i in range(0, len(headlines), BATCH):
            enc = tok(headlines[i:i + BATCH], padding=True, truncation=True,
                      max_length=64, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu())
            if (i // BATCH) % 20 == 0:
                print(f"  {i + len(headlines[i:i + BATCH])}/{len(headlines)}")
    p = pd.DataFrame(torch.cat(probs).numpy(), columns=[f"p_{l}" for l in labels])

    df = pd.concat([df.reset_index(drop=True), p], axis=1)
    # One number per headline: -1 (very negative) to +1 (very positive)
    df["sentiment"] = df["p_positive"] - df["p_negative"]
    df["label"] = p.idxmax(axis=1).str.removeprefix("p_")

    low = df["headline"].str.lower().fillna("")
    df["is_disruption"] = low.apply(lambda t: count_terms(t, DISRUPTION_TERMS) > 0).astype(int)
    df["rate_signal"] = (low.apply(lambda t: count_terms(t, RATE_UP))
                         - low.apply(lambda t: count_terms(t, RATE_DOWN))).clip(-1, 1)

    df.drop(columns=["key"], errors="ignore").to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows -> {OUT_CSV.name}")
    print(df["label"].value_counts(normalize=True).round(2).to_string())
    print(f"disruption share: {df['is_disruption'].mean():.2f}")


if __name__ == "__main__":
    main()
