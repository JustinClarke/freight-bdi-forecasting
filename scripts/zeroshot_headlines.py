"""
Zero-shot classification of every headline with an NLI model (no training).

For each headline we ask the model "does this headline imply <hypothesis>?"
for every label, and pick the label whose hypothesis it believes most.
Two label sets, matching notes/labelling-guide.md exactly:
  topic          : disruption, port_congestion, china_demand, commodity_trade,
                   freight_market, fuel_energy, fleet_supply, other
  freight_effect : up, down, none   (effect on dry bulk freight rates / BDI)

Input:  data/headlines_scored.csv
Output: data/headlines_zeroshot.csv
        (hid, zs_topic, zs_effect, zs_topic_p_<label>, zs_effect_p_<label>,
         zs_effect_score = p_up - p_down)
        hid = row position in headlines_scored.csv (0..n-1), the project-wide id.

Usage:
    ~/.venvs/freight/bin/python scripts/zeroshot_headlines.py              # full run
    ~/.venvs/freight/bin/python scripts/zeroshot_headlines.py --limit 200  # timing test
    ~/.venvs/freight/bin/python scripts/zeroshot_headlines.py --model facebook/bart-large-mnli
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT = Path(__file__).resolve().parent.parent
IN_CSV = PROJECT / "data" / "headlines_scored.csv"
OUT_CSV = PROJECT / "data" / "headlines_zeroshot.csv"
# DeBERTa-v3-large trained for zero-shot classification (Laurer et al. 2024).
# On its model card it clearly beats facebook/bart-large-mnli across 28 zero-shot
# tasks, at a similar size (~435M vs ~407M parameters). bart-large-mnli can
# still be chosen with --model for comparison.
MODEL = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
BATCH = 32  # headlines per forward pass (each headline becomes 11 pairs)

# One plain-English sentence per label, written from the labelling guide.
# The model judges whether the headline "entails" each sentence.
TOPIC_HYP = {
    "disruption": "This headline is about disruption to shipping routes, such as canal or strait "
                  "problems, attacks on ships, war, piracy, sanctions, strikes or severe weather.",
    "port_congestion": "This headline is about port congestion, ships queuing, waiting times or port delays.",
    "china_demand": "This headline is about China's economy, such as Chinese steel output, "
                    "the property sector or economic stimulus.",
    "commodity_trade": "This headline is about trade in iron ore, coal or grain, such as volumes, "
                       "exports, imports, prices or harvests.",
    "freight_market": "This headline is about freight rates, the Baltic Dry Index or the shipping market.",
    "fuel_energy": "This headline is about bunker fuel, oil or energy prices.",
    "fleet_supply": "This headline is about the ship fleet: new ships being built or ordered, "
                    "ships scrapped or sold, or fleet size.",
    "other": "This headline is about politics, companies, technology or general news, "
             "not commodities or shipping markets.",
}
EFFECT_HYP = {
    "up": "Dry bulk shipping freight rates will rise.",
    "down": "Dry bulk shipping freight rates will fall.",
    "none": "This news is unrelated to dry bulk shipping freight rates.",
}
# Wording matters a lot for NLI models. These sentences were picked from a few
# candidates using only the 400 'train' hand labels (data/labels/labels_final.csv);
# the 200 'test' labels were kept aside for an honest score. Negated hypotheses
# ("has no effect") work poorly, so 'none' is phrased as "unrelated".


def entail_index(model) -> int:
    """Find which output column means 'entailment' (differs between models)."""
    for i, name in model.config.id2label.items():
        if name.lower().startswith("entail"):
            return int(i)
    raise ValueError(f"no entailment label in {model.config.id2label}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N headlines (timing test)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()

    df = pd.read_csv(IN_CSV)
    df["hid"] = range(len(df))  # row position = project-wide headline id
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0)
    headlines = df["headline"].fillna("").astype(str).tolist()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Zero-shot on {len(headlines)} headlines with {args.model} on {device}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    ent = entail_index(model)

    topic_labels, effect_labels = list(TOPIC_HYP), list(EFFECT_HYP)
    hyps = list(TOPIC_HYP.values()) + list(EFFECT_HYP.values())
    n_t, n_h = len(topic_labels), len(hyps)

    # Sort by length so each batch has similar-length headlines (less padding = faster).
    order = sorted(range(len(headlines)), key=lambda i: len(headlines[i]))
    ent_logits = torch.empty(len(headlines), n_h)

    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            # every headline paired with every hypothesis
            prem = [headlines[i] for i in idx for _ in range(n_h)]
            hyp = hyps * len(idx)
            enc = tok(prem, hyp, padding=True, truncation="only_first",
                      max_length=128, return_tensors="pt").to(device)
            logits = model(**enc).logits[:, ent].float().cpu()
            ent_logits[idx] = logits.view(len(idx), n_h)
            done = b + len(idx)
            if (b // BATCH) % 25 == 0 or done == len(order):
                el = time.time() - t0
                print(f"  {done}/{len(order)}  {el:.0f}s elapsed, "
                      f"~{el / done * (len(order) - done):.0f}s left", flush=True)

    # Softmax of the entailment scores across the labels of each set:
    # "which of these labels fits best", probabilities sum to 1 per headline.
    p_topic = torch.softmax(ent_logits[:, :n_t], dim=-1).numpy()
    p_eff = torch.softmax(ent_logits[:, n_t:], dim=-1).numpy()

    out = pd.DataFrame({"hid": df["hid"].values})
    out["zs_topic"] = [topic_labels[j] for j in p_topic.argmax(1)]
    out["zs_effect"] = [effect_labels[j] for j in p_eff.argmax(1)]
    for j, l in enumerate(topic_labels):
        out[f"zs_topic_p_{l}"] = p_topic[:, j].round(4)
    for j, l in enumerate(effect_labels):
        out[f"zs_effect_p_{l}"] = p_eff[:, j].round(4)
    # One number per headline: -1 (rates down) to +1 (rates up)
    out["zs_effect_score"] = (out["zs_effect_p_up"] - out["zs_effect_p_down"]).round(4)
    out = out.sort_values("hid")

    el = time.time() - t0
    print(f"\nDone in {el:.0f}s ({el / len(headlines) * 1000:.0f} ms/headline); "
          f"full {16283}-row run would take ~{el / len(headlines) * 16283 / 60:.1f} min")
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out)} rows -> {Path(args.out).name}")
    print(out["zs_topic"].value_counts(normalize=True).round(2).to_string())
    print(out["zs_effect"].value_counts(normalize=True).round(2).to_string())


if __name__ == "__main__":
    main()
