"""
Builds the daily modelling table: one row per BDI trading day (spec: notes/build-plan.md).

Inputs:  data/prices.csv, data/market_daily.csv, data/calendar_daily.csv,
         data/headlines_scored.csv, data/headlines_finetuned.csv,
         data/headlines_zeroshot.csv, data/headlines_topics.csv,
         data/headline_embeddings.npy
Output:  data/daily.csv  (column meanings: notes/daily-features.md)

Targets (5 trading days ahead)
  bdi_t5     BDI 5 trading days later
  ret_t5     bdi_t5 / bdi - 1
  up_t5      1 if bdi_t5 > bdi
  spike_20d  1 if BDI is > 15% above today on any of the next 20 trading days
split: 'train' (date <= 2025-02-28) or 'test' (date >= 2025-03-07); days in between dropped.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/build_daily.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
START, END = "2021-04-01", "2026-03-31"          # days with news coverage
TRAIN_END, TEST_START = "2025-02-28", "2025-03-07"
WINDOW = "7D"                                     # news window: day t and the 6 days before
N_PCA, N_TOPICS = 10, 10
RELEVANT_P = 0.5
DISRUPT_TOPICS = ["disruption", "port_congestion"]

# Main news features: these also get a 5-trading-day lag (suffix _l5)
NEWS_OLD = ["n_news", "has_news", "finbert_sent", "kw_disrupt_count"]
NEWS_NEW = ["n_relevant", "finbert_sent_rel", "ft_effect", "ft_up_share",
            "ft_down_share", "zs_disrupt_share"]
NEWS_MAIN = NEWS_OLD + NEWS_NEW


# ---------------------------------------------------------------- loading
def load_prices() -> pd.DataFrame:
    """Wide daily prices, one column per series (dates = UTC midnight -> plain date)."""
    p = pd.read_csv(DATA / "prices.csv", parse_dates=["Date"])
    p["Date"] = p["Date"].dt.tz_localize(None)
    w = p.pivot_table(index="Date", columns="Name", values="Price").sort_index()
    # Handymax is dropped: it duplicates the BDI (export error, see notes/)
    return w.drop(columns="Handymax")


def load_headlines() -> pd.DataFrame:
    """One row per headline (index = hid = row position), with all model scores."""
    h = pd.read_csv(DATA / "headlines_scored.csv", parse_dates=["published_date"])
    h["day"] = h["published_date"].dt.normalize()
    ft = pd.read_csv(DATA / "headlines_finetuned.csv").set_index("hid")
    zs = pd.read_csv(DATA / "headlines_zeroshot.csv", usecols=["hid", "zs_topic"]).set_index("hid")
    tp = pd.read_csv(DATA / "headlines_topics.csv").set_index("hid")
    return h.join(ft).join(zs).join(tp)


# ---------------------------------------------------------------- features
def bdi_features(w: pd.DataFrame) -> pd.DataFrame:
    """BDI history + sub-index momentum, on BDI trading days."""
    bdi = w["Baltic dry Index"].dropna()
    df = pd.DataFrame({"bdi": bdi})
    daily_ret = bdi.pct_change()
    df["bdi_ret1"] = daily_ret
    df["bdi_ret5"] = bdi.pct_change(5)
    df["bdi_ret20"] = bdi.pct_change(20)
    df["bdi_vol20"] = daily_ret.rolling(20).std()
    # Sub-indices: yesterday's value vs 5 trading days before that
    # (today's sub-indices are part of today's BDI, so they are not used)
    for name, col in [("Capesize", "cape_ret5"), ("Panamax", "pmx_ret5"), ("Supramax", "smx_ret5")]:
        s = w[name].reindex(df.index).ffill()
        df[col] = s.shift(1) / s.shift(6) - 1
    return df


def market_features(w: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """VLSFO, Brent, iron ore on BDI days; gaps filled with the last earlier value only."""
    m = pd.read_csv(DATA / "market_daily.csv", parse_dates=["date"]).set_index("date")
    m["vlsfo"] = w["VLSFO_Singapore"]
    m = m.reindex(m.index.union(w.index)).sort_index()
    m["vlsfo"] = w["VLSFO_Singapore"].reindex(m.index)
    m = m.ffill().reindex(days)                     # ffill = past values only
    out = pd.DataFrame(index=days)
    out["vlsfo"] = m["vlsfo"]
    out["vlsfo_chg5"] = m["vlsfo"].pct_change(5, fill_method=None)
    out["brent_chg5"] = m["brent"].pct_change(5, fill_method=None)
    out["iron_chg5"] = m["iron_ore"].pct_change(5, fill_method=None)
    cal = pd.read_csv(DATA / "calendar_daily.csv", parse_dates=["date"]).set_index("date")
    out["month"] = cal["month"].reindex(days)
    out["cny_window"] = cal["cny_window"].reindex(days)
    return out


def rolling_sum(daily: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Sum over the trailing 7 calendar days (t-6 .. t), read off on BDI days."""
    full = pd.date_range(min(daily.index.min(), days.min()), days.max(), freq="D")
    return daily.reindex(full, fill_value=0).rolling(WINDOW).sum().reindex(days)


def news_features(h: pd.DataFrame, emb: np.ndarray, days: pd.DatetimeIndex, top_topics):
    """Trailing-7-day news features plus the window's mean embedding."""
    rel = (h["ft_p_relevant"] > RELEVANT_P).astype(float)
    parts = pd.DataFrame({
        "n": 1.0,
        "n_rel": rel,
        "sent": h["sentiment"],
        "sent_rel": h["sentiment"] * rel,
        "ft_eff_rel": (h["ft_p_up"] - h["ft_p_down"]) * rel,
        "ft_up_rel": (h["ft_effect"] == "up") * rel,
        "ft_down_rel": (h["ft_effect"] == "down") * rel,
        "zs_dis": h["zs_topic"].isin(DISRUPT_TOPICS).astype(float),
        "kw_dis": h["is_disruption"].astype(float),
    })
    for t in top_topics:
        parts[f"tp_{t}"] = (h["topic_id"] == t).astype(float)
    parts["day"] = h["day"].values
    s = rolling_sum(parts.groupby("day").sum(), days)

    n, nr = s["n"], s["n_rel"]
    safe = lambda num, den: (num / den.where(den > 0)).fillna(0.0)   # empty window -> 0
    out = pd.DataFrame(index=days)
    out["n_news"] = n
    out["has_news"] = (n > 0).astype(int)
    out["finbert_sent"] = safe(s["sent"], n)
    out["kw_disrupt_count"] = s["kw_dis"]
    out["n_relevant"] = nr
    out["finbert_sent_rel"] = safe(s["sent_rel"], nr)
    out["ft_effect"] = safe(s["ft_eff_rel"], nr)
    out["ft_up_share"] = safe(s["ft_up_rel"], nr)
    out["ft_down_share"] = safe(s["ft_down_rel"], nr)
    out["zs_disrupt_share"] = safe(s["zs_dis"], n)
    for t in top_topics:
        out[f"topic_{t}_share"] = safe(s[f"tp_{t}"], n)

    # Mean embedding of the window's headlines (NaN when the window is empty)
    e = pd.DataFrame(emb, index=h.index).assign(day=h["day"].values).groupby("day").sum()
    e = rolling_sum(e, days)
    mean_emb = e.div(n.where(n > 0), axis=0)
    return out, mean_emb


def build_features(w, h, emb, cut=None):
    """All features (no targets). `cut` truncates every input at that date (leakage test)."""
    if cut is not None:
        w = w.loc[:cut]
        keep = h["day"] <= cut
        h, emb = h[keep], emb[keep.values]
    df = bdi_features(w)
    df = df.join(market_features(w, df.index))
    news, mean_emb = news_features(h, emb, df.index, TOP_TOPICS)
    df = df.join(news)
    return df, mean_emb


# ---------------------------------------------------------------- targets
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    bdi = df["bdi"]
    df["bdi_t5"] = bdi.shift(-5)
    df["ret_t5"] = df["bdi_t5"] / bdi - 1
    df["up_t5"] = (df["bdi_t5"] > bdi).astype(float).where(df["bdi_t5"].notna())
    fwd = pd.concat([bdi.shift(-k) for k in range(1, 21)], axis=1)
    spike = (fwd.max(axis=1) > 1.15 * bdi).astype(float)
    df["spike_20d"] = spike.where(fwd.notna().all(axis=1))   # NaN if < 20 days ahead exist
    return df


def add_pca(df, mean_emb, fit_mask):
    """10 PCA components of the window's mean embedding; fitted on train rows only."""
    ok = mean_emb.notna().all(axis=1)
    pca = PCA(n_components=N_PCA, random_state=0).fit(mean_emb[ok & fit_mask])
    comps = pd.DataFrame(0.0, index=df.index, columns=[f"emb_pc{i+1}" for i in range(N_PCA)])
    comps.loc[ok] = pca.transform(mean_emb[ok])    # empty window -> 0 (= the average)
    print(f"PCA fit on {int((ok & fit_mask).sum())} train rows, "
          f"explained variance {pca.explained_variance_ratio_.sum():.2f}")
    return df.join(comps), pca


# ---------------------------------------------------------------- main
w = load_prices()
h = load_headlines()
emb = np.load(DATA / "headline_embeddings.npy")
assert len(emb) == len(h), "embeddings and headlines out of step"
# Top 10 largest BERTopic topics (outlier topic -1 skipped)
TOP_TOPICS = h.loc[h["topic_id"] != -1, "topic_id"].value_counts().index[:N_TOPICS].tolist()


def main():
    feats, mean_emb = build_features(w, h, emb)
    df = add_targets(feats.copy())
    df = df.loc[START:END]
    mean_emb = mean_emb.loc[df.index]

    # 5-trading-day lags of the main news features (first 5 rows have no lag -> NaN)
    for c in NEWS_MAIN:
        df[f"{c}_l5"] = df[c].shift(5)

    df = df[df["bdi_t5"].notna()].copy()
    df["split"] = np.where(df.index <= TRAIN_END, "train",
                           np.where(df.index >= TEST_START, "test", "gap"))
    df = df[df["split"] != "gap"].copy()
    mean_emb = mean_emb.loc[df.index]
    df, pca = add_pca(df, mean_emb, df["split"] == "train")

    targets = ["bdi_t5", "ret_t5", "up_t5", "spike_20d"]
    feature_cols = [c for c in df if c not in targets + ["split"]]
    df = df[feature_cols + targets + ["split"]]
    df.index.name = "date"
    df.to_csv(DATA / "daily.csv", float_format="%.6g")

    # ------------------------------------------------------------ checks
    print(f"\n{len(df)} rows -> data/daily.csv, {len(feature_cols)} feature columns")
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    assert tr.index.max() < te.index.min()
    for name, d in [("train", tr), ("test", te)]:
        print(f"{name:5s} {len(d):5d} rows  {d.index.min():%Y-%m-%d}..{d.index.max():%Y-%m-%d}  "
              f"up_t5={d['up_t5'].mean():.3f}  spike_20d={d['spike_20d'].mean():.3f} "
              f"(spike NaN {d['spike_20d'].isna().sum()})")
    na = df[feature_cols].isna().sum()
    print("feature NaNs:", na[na > 0].to_dict())

    # Leakage test: rebuild features with every input cut at day d; rows <= d must match
    lag_cols = [f"{c}_l5" for c in NEWS_MAIN]
    check_cols = [c for c in feature_cols if c not in lag_cols and not c.startswith("emb_pc")]
    for d in ["2022-06-15", "2024-01-10", "2025-06-02"]:
        f_cut, e_cut = build_features(w, h, emb, cut=d)
        a = f_cut.loc[START:d, check_cols]
        b = df.loc[:d, check_cols]
        a = a.loc[b.index]
        assert np.allclose(a.values, b.values, equal_nan=True), f"leak at {d}"
        # embedding PCs from the truncated data must match too
        ok = e_cut.loc[b.index].notna().all(axis=1)
        pcs = pca.transform(e_cut.loc[b.index][ok])
        assert np.allclose(pcs, df.loc[b.index[ok], [f"emb_pc{i+1}" for i in range(N_PCA)]].values,
                           atol=1e-4)
    # Sub-index returns on day t must not change if day t's sub-index values change
    subs = ["cape_ret5", "pmx_ret5", "smx_ret5"]
    for day in df.index[[100, 600, 1100]]:
        w2 = w.copy()
        w2.loc[day, ["Capesize", "Panamax", "Supramax"]] *= 1.5
        assert np.allclose(bdi_features(w2).loc[day, subs].values, df.loc[day, subs].values)
    print("leakage checks passed: features unchanged when inputs are cut at day t; "
          "sub-indices use t-1; PCA fit on train only; train max date < test min date")

    # Labelled headlines the fine-tuned model was trained on (caveat for the notes)
    lab = pd.read_csv(DATA / "labels" / "labels_final.csv", parse_dates=["published_date"])
    lab = lab[lab["split"] == "train"]
    print(f"fine-tune train headlines: {len(lab)}, of which dated in test period: "
          f"{(lab['published_date'] >= TEST_START).sum()}")

    # Correlation of each news feature with ret_t5, TRAIN only
    news_cols = [c for c in feature_cols if c in NEWS_MAIN or c in lag_cols
                 or c.startswith(("emb_pc", "topic_"))]
    r = tr[news_cols].corrwith(tr["ret_t5"]).dropna()
    r = r.reindex(r.abs().sort_values(ascending=False).index)
    print("\nnews feature vs ret_t5 (train), sorted by |r|:")
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
