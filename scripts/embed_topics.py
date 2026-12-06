"""
Sentence embeddings + BERTopic topics for every headline, rolled up to weekly features.

Input:   data/headlines_scored.csv, data/weekly.csv
Outputs: data/headline_embeddings.npy   one 768-number vector per headline (row i = hid i)
         data/headlines_topics.csv      hid, topic_id, topic_name
         data/topic_info.csv            topic_id, size, top_words
         data/weekly_topics.csv         week_ending + share of that week's headlines per topic
         data/weekly_embed_pca.csv      week_ending + weekly mean embedding squeezed to 10 numbers
         data/topic_lead_corr.csv       train-week correlation of each feature with next week's BDI
         notes/figures/topic_lead_corr.png

hid = row position in headlines_scored.csv (0..n-1), the id used everywhere in the project.
Weeks use the same W-FRI buckets as build_weekly.py, so everything joins on week_ending.

Usage:
    ~/.venvs/freight/bin/python scripts/embed_topics.py
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
FIGS = PROJECT / "notes" / "figures"
WEEK = "W-FRI"              # same weekly buckets as build_weekly.py (week ends Friday)
# mpnet is the strongest general-purpose sentence-transformers model; 16k short
# headlines take only a minute or two on the Mac GPU, so the speed edge of MiniLM
# is not worth its weaker topic separation.
EMB_MODEL = "all-mpnet-base-v2"
MIN_TOPIC_SIZE = 55         # smallest cluster that counts as a topic (tuned for ~15-40 topics)
SEED = 42
N_PCA = 10
SIG_R = 0.14                # rough |r| needed for p<0.05 with ~200 train weeks


def embed(headlines) -> np.ndarray:
    path = DATA / "headline_embeddings.npy"
    if path.exists():
        emb = np.load(path)
        if len(emb) == len(headlines):
            print(f"Using cached embeddings {path.name} {emb.shape}")
            return emb
        print("Cached embeddings have the wrong row count, re-embedding")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Embedding {len(headlines)} headlines with {EMB_MODEL} on {device}...")
    model = SentenceTransformer(EMB_MODEL, device=device)
    # Unit-length vectors: cosine similarity = dot product, and weekly means stay comparable
    emb = model.encode(headlines, batch_size=128, show_progress_bar=True,
                       normalize_embeddings=True).astype(np.float32)
    np.save(path, emb)
    return emb


def fit_topics(headlines, emb):
    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                random_state=SEED)
    hdb = HDBSCAN(min_cluster_size=MIN_TOPIC_SIZE, metric="euclidean",
                  cluster_selection_method="eom", prediction_data=True)
    # English stop words out, allow two-word phrases like "red sea" / "iron ore"
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3)
    model = BERTopic(umap_model=umap, hdbscan_model=hdb, vectorizer_model=vec,
                     min_topic_size=MIN_TOPIC_SIZE, top_n_words=10)
    topics, _ = model.fit_transform(headlines, emb)
    return model, np.array(topics)


def topic_label(model, t) -> str:
    """Readable name: top 4 words, e.g. 'red sea, houthi, ships, attack'."""
    if t == -1:
        return "outlier (no clear topic)"
    return ", ".join(w for w, _ in model.get_topic(t)[:4])


def main():
    t0 = time.time()
    h = pd.read_csv(DATA / "headlines_scored.csv", parse_dates=["published_date"])
    h["hid"] = np.arange(len(h))
    headlines = h["headline"].fillna("").tolist()

    emb = embed(headlines)
    print(f"  embeddings ready ({time.time() - t0:.0f}s)")

    print(f"Fitting BERTopic (min_topic_size={MIN_TOPIC_SIZE})...")
    model, topics = fit_topics(headlines, emb)
    names = {t: topic_label(model, t) for t in sorted(set(topics))}
    h["topic_id"] = topics
    h["topic_name"] = h["topic_id"].map(names)
    h[["hid", "topic_id", "topic_name"]].to_csv(DATA / "headlines_topics.csv", index=False)

    info = model.get_topic_info()[["Topic", "Count"]].rename(
        columns={"Topic": "topic_id", "Count": "size"})
    info["topic_name"] = info["topic_id"].map(names)
    info["top_words"] = info["topic_id"].apply(
        lambda t: ", ".join(w for w, _ in model.get_topic(t)) if t != -1 else "")
    info.to_csv(DATA / "topic_info.csv", index=False)
    n_topics = int((info["topic_id"] != -1).sum())
    print(f"  {n_topics} topics, outliers {(topics == -1).mean():.0%} ({time.time() - t0:.0f}s)")

    # ---- Weekly topic shares --------------------------------------------------
    # Share = topic headlines / ALL headlines that week. Outliers (-1) are kept as
    # their own column 'topic_outlier', so each row's shares add up to 1.
    h["week_ending"] = h["published_date"].dt.to_period(WEEK).dt.end_time.dt.normalize()
    counts = pd.crosstab(h["week_ending"], h["topic_id"])
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.columns = ["topic_outlier" if c == -1 else f"topic_{c}" for c in shares.columns]
    shares.index.name = "week_ending"
    shares.to_csv(DATA / "weekly_topics.csv", date_format="%Y-%m-%d")

    # ---- Weekly mean embedding -> PCA (fit on train weeks only) ---------------
    wk = pd.read_csv(DATA / "weekly.csv", parse_dates=["week_ending"]).set_index("week_ending")
    mean_emb = pd.DataFrame(emb, index=h["week_ending"]).groupby(level=0).mean()
    train_weeks = wk.index[wk["split"] == "train"].intersection(mean_emb.index)
    pca = PCA(n_components=N_PCA, random_state=SEED).fit(mean_emb.loc[train_weeks])
    pcs = pd.DataFrame(pca.transform(mean_emb), index=mean_emb.index,
                       columns=[f"emb_pc{i + 1}" for i in range(N_PCA)])
    pcs.index.name = "week_ending"
    pcs.to_csv(DATA / "weekly_embed_pca.csv", date_format="%Y-%m-%d")
    print(f"  PCA on {len(train_weeks)} train weeks explains "
          f"{pca.explained_variance_ratio_.sum():.0%} of weekly-embedding variance")

    # ---- Lead analysis: does this week's mix predict next week's BDI? ---------
    tr = wk[wk["split"] == "train"][["bdi_chg_next", "spike_4w"]]
    tr = tr.join(shares, how="left").join(pcs, how="left")
    feats = [c for c in shares.columns] + list(pcs.columns)
    tr[list(shares.columns)] = tr[list(shares.columns)].fillna(0)  # no headlines = 0 share
    rows = []
    for f in feats:
        tid = -1 if f == "topic_outlier" else (int(f.split("_")[1]) if f.startswith("topic_") else None)
        rows.append({
            "feature": f,
            "topic_name": names.get(tid, "") if tid is not None else "",
            "mean_share": tr[f].mean() if tid is not None else np.nan,
            "r_bdi_chg_next": tr[f].corr(tr["bdi_chg_next"]),
            "r_spike_4w": tr[f].corr(tr["spike_4w"]),
        })
    corr = pd.DataFrame(rows)
    corr["max_abs_r"] = corr[["r_bdi_chg_next", "r_spike_4w"]].abs().max(axis=1)
    corr = corr.sort_values("max_abs_r", ascending=False)
    corr.round(4).to_csv(DATA / "topic_lead_corr.csv", index=False)
    print(f"\nTrain weeks: {len(tr)}  (|r| > {SIG_R} ~ significant)")
    print(corr.head(20).round(3).to_string(index=False))

    # ---- Chart: top 15 topics by |r| -----------------------------------------
    top = corr[corr["feature"].str.startswith("topic_")].head(15).iloc[::-1]
    labels = [f"{n[:42]}  (#{f.split('_')[1]})" if f != "topic_outlier" else n
              for f, n in zip(top["feature"], top["topic_name"])]
    y = np.arange(len(top))
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(y + 0.2, top["r_bdi_chg_next"], height=0.36, color="#257de0",
            label="next-week BDI % change")
    ax.barh(y - 0.2, top["r_spike_4w"], height=0.36, color="#f47230",
            label="BDI spike >15% within 4 weeks")
    for x in (-SIG_R, SIG_R):
        ax.axvline(x, color="#666666", ls="--", lw=1)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_yticks(y, labels, fontsize=9, color="#191919")
    ax.set_xlabel(f"Correlation on {len(tr)} train weeks (dashed = |r| {SIG_R}, rough significance line)",
                  color="#666666")
    ax.set_title("Which news topics lead BDI moves? (weekly topic share vs next weeks' BDI)",
                 loc="left", fontsize=12, color="#191919")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "topic_lead_corr.png", dpi=150)
    print(f"\nSaved chart -> notes/figures/topic_lead_corr.png")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
