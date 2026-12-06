"""
Rehearsal for the live demo: scores ~50 audience-style headlines with the app's own functions.

Input:  app/app.py (models, scoring, news_share, predict)
Output: results/demo_rehearsal.csv and a table on screen. Each headline is tried ALONE:
        add_pp / stress_pp = change of the 5-day forecast in percentage points vs the baseline.
Usage:  OMP_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/demo_rehearsal.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "app"))
from app import (RELEVANT_P, load_bundle, load_models, load_real_window,  # noqa: E402
                 news_share, predict, score_headlines, up_share)

H = {  # group -> headlines
    "bullish": ["Houthi attacks force bulk carriers to avoid the Red Sea",
                "Suez Canal traffic falls sharply as shipping diverts around Africa",
                "Panama Canal drought cuts daily transits for bulk carriers",
                "Port strike halts grain loading in Santos",
                "Severe port congestion delays Capesize vessels in Australia",
                "China iron ore imports surge to record high",
                "Strong Chinese steel demand lifts Capesize rates",
                "Brazil iron ore exports jump as Capesize demand soars"],
    "bearish": ["China economic slowdown cuts steel production",
                "Dry bulk orderbook swells as owners order 40 new Kamsarmaxes",
                "Suez Canal reopens and ships return to the Red Sea",
                "Indonesia bans coal exports",
                "Weak grain harvest cuts Panamax demand",
                "China iron ore imports fall to lowest level in two years",
                "Capesize rates plunge as demand dries up",
                "Port congestion eases as ships clear the backlog"],
    "neutral shipping": ["Port of Singapore opens new berth",
                         "Shipping company names new chief financial officer",
                         "Naming ceremony held for new bulk carrier in Shanghai",
                         "Shipowner publishes annual sustainability report",
                         "Classification society updates survey rules"],
    "irrelevant": ["Local team wins the football championship",
                   "Celebrity couple announces engagement",
                   "New smartphone launched with faster chip",
                   "Best pasta recipe for a quick dinner",
                   "Parliament debates new tax law",
                   "Tennis star retires after 20 years"],
    "tricky": ["Container freight rates jump on Asia-Europe route",
               "Oil tanker rates surge as sanctions bite",
               "Ukraine grain exports halted by port attack",
               "Baltimore bridge collapse closes port to ships",
               "Great, another port strike, just what the market needed",
               "No disruption expected at Suez Canal",
               "Rates up",
               "PORT STRIKE SHUTS DOWN ALL TERMINALS",
               "Baltic Dry Index hits highest level in a year",
               "Baltic Dry Index falls to lowest level in months",
               "Capesize rates rise 12% to $25,000 per day",
               "500 ships stuck waiting outside port"],
    "silly": ["Pirates steal all the ships",
              "Elon Musk buys the ocean",
              "Aliens land at Port of Rotterdam",
              "Giant squid attacks bulk carrier",
              "All the ships in the world sink"],
}

bundle = load_bundle()
row = bundle["latest_row"]
real = load_real_window(bundle["latest_date"])
base_share, _ = up_share(real)
base = predict(bundle, base_share)
rows = []
for group, texts in H.items():
    s = score_headlines(texts, load_models())
    for i in range(len(s)):
        one = s.iloc[[i]]
        rel = float(one["ft_p_relevant"].iloc[0])
        tone = float(one["sentiment"].iloc[0])
        rows.append({"group": group, "headline": texts[i], "effect": one["ft_effect"].iloc[0],
                     "p_up": float(one["ft_p_up"].iloc[0]), "p_down": float(one["ft_p_down"].iloc[0]),
                     "p_none": float(one["ft_p_none"].iloc[0]), "relevance": rel,
                     "finbert_tone": tone,
                     "add_pp": (predict(bundle, news_share(real, one, "add", row)[0]) - base) * 100,
                     "stress_pp": (predict(bundle, news_share(real, one, "replace", row)[0]) - base) * 100})
df = pd.DataFrame(rows)
df.to_csv(PROJECT / "results" / "demo_rehearsal.csv", index=False)
df["shown"] = df.apply(lambda r: r["effect"] if r["relevance"] > RELEVANT_P else "ignored", axis=1)
pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 200)
print(f"baseline forecast {base:+.3%}, up share {base_share:.1%}\n")
print(df[["group", "headline", "shown", "p_up", "p_down", "relevance", "finbert_tone",
          "add_pp", "stress_pp"]].round(2).to_string(index=False))
