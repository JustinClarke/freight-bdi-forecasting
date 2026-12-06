"""
Builds the weekly modelling table: one row per week (Saturday to Friday).

Inputs:  data/prices.csv, data/headlines_scored.csv
Output:  data/weekly.csv

Columns
  bdi            BDI on the last trading day of the week
  vlsfo          average Singapore VLSFO price that week ($/t)
  news_*         news features for the week (see below)
  *_lag1         same feature, one week earlier
  bdi_next       TARGET Q1/Q2: BDI next week
  bdi_chg_next   next week's % change (a fairer regression target than the level)
  up_next        TARGET Q3: 1 if next week's BDI is higher
  spike_4w       TARGET Q4: 1 if BDI is >15% above this week at any point in the next 4 weeks
  split          'train' (first 80% of weeks) or 'test' (last 20%)

Usage:
    ~/.venvs/freight/bin/python scripts/build_weekly.py
"""

from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data"
START, END = "2021-04-01", "2026-03-31"
WEEK = "W-FRI"
TOPICS = ["chokepoints", "iron_ore", "coal", "grain"]  # largest, most BDI-relevant topics


def weekly_prices() -> pd.DataFrame:
    p = pd.read_csv(DATA / "prices.csv", parse_dates=["Date"])
    p["Date"] = p["Date"].dt.tz_localize(None)
    w = p.pivot_table(index="Date", columns="Name", values="Price").sort_index()
    out = pd.DataFrame({
        "bdi": w["Baltic dry Index"].resample(WEEK).last(),
        "vlsfo": w["VLSFO_Singapore"].resample(WEEK).mean(),
    })
    # Handymax is dropped: it duplicates the BDI (export error, see notes/)
    return out


def weekly_news() -> pd.DataFrame:
    h = pd.read_csv(DATA / "headlines_scored.csv", parse_dates=["published_date"])
    h = h.set_index("published_date").sort_index()
    g = h.resample(WEEK)
    out = pd.DataFrame({
        "news_count": g.size(),
        "news_sent": g["sentiment"].mean(),                     # average tone, -1..+1
        "news_neg_share": g["label"].apply(lambda s: (s == "negative").mean()),
        "news_disrupt_share": g["is_disruption"].mean(),        # share of headlines about disruption
        "news_disrupt_count": g["is_disruption"].sum(),
        "news_rate_signal": g["rate_signal"].mean(),            # "surge" vs "slump" words
    })
    for t in TOPICS:
        sub = h[h["topics"].str.contains(t)]
        out[f"news_sent_{t}"] = sub["sentiment"].resample(WEEK).mean()
    return out


def main():
    df = weekly_prices().join(weekly_news(), how="inner")
    df = df.loc[START:END]
    # Baltic Exchange does not publish over Christmas/New Year: carry the last BDI forward
    df["bdi"] = df["bdi"].ffill()

    # Topic weeks with no headlines: use neutral 0 (rare, topics are well covered)
    topic_cols = [c for c in df if c.startswith("news_sent_")]
    df[topic_cols] = df[topic_cols].fillna(0)

    # Lags (features known at the end of week t)
    for c in ["bdi", "vlsfo"] + [c for c in df if c.startswith("news_")]:
        df[f"{c}_lag1"] = df[c].shift(1)
    df["bdi_chg"] = df["bdi"].pct_change()                     # this week's momentum
    df["vlsfo_chg"] = df["vlsfo"].pct_change()

    # Targets (week t+1 or t+1..t+4)
    df["bdi_next"] = df["bdi"].shift(-1)
    df["bdi_chg_next"] = df["bdi_next"] / df["bdi"] - 1
    df["up_next"] = (df["bdi_next"] > df["bdi"]).astype(int)
    fwd_max = pd.concat([df["bdi"].shift(-k) for k in range(1, 5)], axis=1).max(axis=1)
    df["spike_4w"] = (fwd_max > 1.15 * df["bdi"]).astype(int)

    # Drop rows without full lags or full 4-week look-ahead
    df = df.iloc[1:-4].copy()

    cut = int(len(df) * 0.8)
    df["split"] = ["train"] * cut + ["test"] * (len(df) - cut)

    df.index.name = "week_ending"
    df.to_csv(DATA / "weekly.csv")
    print(f"{len(df)} weeks -> data/weekly.csv  "
          f"(train {cut}: {df.index[0]:%Y-%m-%d}..{df.index[cut-1]:%Y-%m-%d}, "
          f"test {len(df)-cut}: {df.index[cut]:%Y-%m-%d}..{df.index[-1]:%Y-%m-%d})")
    print(f"missing values: {int(df.isna().sum().sum())}")
    print(f"up_next share: {df['up_next'].mean():.2f} | spike_4w share: {df['spike_4w'].mean():.2f}")


if __name__ == "__main__":
    main()
