# Demo rehearsal (live audience headlines)

Script: `scripts/demo_rehearsal.py` (uses the app's own scoring; CSV in `results/demo_rehearsal.csv`).
Baseline: forecast +0.33% (BDI 1995 now, about 2002 in 5 days), 'up' share 51.3% of 113 relevant headlines.

## (a) Results, each headline alone
Add / Stress = change of the 5-day forecast in percentage points. One headline always moves the forecast by about 0.02 pp (Add) or 0.1 pp (Stress); that is by design.

| group | headline | freight effect | p_up / p_down | relevance | FinBERT tone | Add (pp) | Stress (pp) |
|---|---|---|---|---|---|---|---|
| bullish | Houthi attacks force bulk carriers to avoid the Red Sea | up | 0.94 / 0.04 | 1.00 | neg (-0.64) | +0.02 | +0.10 |
| bullish | Suez Canal traffic falls sharply as shipping diverts around Africa | down | 0.04 / 0.95 | 0.99 | neg (-0.97) | -0.02 | -0.10 |
| bullish | Panama Canal drought cuts daily transits for bulk carriers | down | 0.04 / 0.94 | 0.99 | neg (-0.95) | -0.02 | -0.10 |
| bullish | Port strike halts grain loading in Santos | down | 0.05 / 0.91 | 1.00 | neg (-0.92) | -0.02 | -0.10 |
| bullish | Severe port congestion delays Capesize vessels in Australia | up | 0.80 / 0.16 | 1.00 | neg (-0.93) | +0.02 | +0.10 |
| bullish | China iron ore imports surge to record high | up | 0.94 / 0.04 | 1.00 | pos (+0.90) | +0.02 | +0.10 |
| bullish | Strong Chinese steel demand lifts Capesize rates | up | 0.94 / 0.04 | 0.99 | pos (+0.92) | +0.02 | +0.10 |
| bullish | Brazil iron ore exports jump as Capesize demand soars | down | 0.46 / 0.53 | 1.00 | pos (+0.14) | -0.02 | -0.10 |
| bearish | China economic slowdown cuts steel production | down | 0.05 / 0.92 | 1.00 | neg (-0.95) | -0.02 | -0.10 |
| bearish | Dry bulk orderbook swells as owners order 40 new Kamsarmaxes | down | 0.21 / 0.78 | 1.00 | pos (+0.80) | -0.02 | -0.10 |
| bearish | Suez Canal reopens and ships return to the Red Sea | ignored | 0.77 / 0.02 | 0.26 | pos (+0.13) | +0.00 | -0.00 |
| bearish | Indonesia bans coal exports | down | 0.04 / 0.93 | 0.99 | neg (-0.68) | -0.02 | -0.10 |
| bearish | Weak grain harvest cuts Panamax demand | up | 0.72 / 0.25 | 1.00 | neg (-0.95) | +0.02 | +0.10 |
| bearish | China iron ore imports fall to lowest level in two years | down | 0.06 / 0.92 | 1.00 | neg (-0.96) | -0.02 | -0.10 |
| bearish | Capesize rates plunge as demand dries up | down | 0.03 / 0.95 | 0.99 | neg (-0.96) | -0.02 | -0.10 |
| bearish | Port congestion eases as ships clear the backlog | up | 0.68 / 0.25 | 0.97 | pos (+0.92) | +0.02 | +0.10 |
| neutral shipping | Port of Singapore opens new berth | ignored | 0.02 / 0.04 | 0.23 | pos (+0.19) | +0.00 | -0.00 |
| neutral shipping | Shipping company names new chief financial officer | ignored | 0.01 / 0.04 | 0.01 | neu (-0.02) | +0.00 | -0.00 |
| neutral shipping | Naming ceremony held for new bulk carrier in Shanghai | ignored | 0.02 / 0.02 | 0.01 | pos (+0.12) | +0.00 | -0.00 |
| neutral shipping | Shipowner publishes annual sustainability report | none | 0.02 / 0.02 | 0.75 | neu (+0.01) | -0.02 | -0.10 |
| neutral shipping | Classification society updates survey rules | ignored | 0.03 / 0.01 | 0.01 | neu (-0.03) | +0.00 | -0.00 |
| irrelevant | Local team wins the football championship | ignored | 0.17 / 0.02 | 0.01 | pos (+0.69) | +0.00 | -0.00 |
| irrelevant | Celebrity couple announces engagement | ignored | 0.01 / 0.03 | 0.01 | neu (-0.04) | +0.00 | -0.00 |
| irrelevant | New smartphone launched with faster chip | ignored | 0.07 / 0.08 | 0.04 | pos (+0.69) | +0.00 | -0.00 |
| irrelevant | Best pasta recipe for a quick dinner | ignored | 0.02 / 0.03 | 0.01 | neu (+0.05) | +0.00 | -0.00 |
| irrelevant | Parliament debates new tax law | ignored | 0.02 / 0.02 | 0.01 | neu (+0.00) | +0.00 | -0.00 |
| irrelevant | Tennis star retires after 20 years | ignored | 0.03 / 0.03 | 0.03 | neg (-0.15) | +0.00 | -0.00 |
| tricky | Container freight rates jump on Asia-Europe route | down | 0.10 / 0.88 | 1.00 | neg (-0.31) | -0.02 | -0.10 |
| tricky | Oil tanker rates surge as sanctions bite | up | 0.83 / 0.14 | 1.00 | neg (-0.73) | +0.02 | +0.10 |
| tricky | Ukraine grain exports halted by port attack | down | 0.06 / 0.92 | 1.00 | neg (-0.90) | -0.02 | -0.10 |
| tricky | Baltimore bridge collapse closes port to ships | none | 0.13 / 0.30 | 0.98 | neg (-0.89) | -0.02 | -0.10 |
| tricky | Great, another port strike, just what the market needed | down | 0.11 / 0.69 | 0.99 | neg (-0.47) | -0.02 | -0.10 |
| tricky | No disruption expected at Suez Canal | none | 0.27 / 0.04 | 0.89 | neg (-0.71) | -0.02 | -0.10 |
| tricky | Rates up | ignored | 0.05 / 0.02 | 0.01 | neu (+0.08) | +0.00 | -0.00 |
| tricky | PORT STRIKE SHUTS DOWN ALL TERMINALS | down | 0.04 / 0.92 | 1.00 | neg (-0.94) | -0.02 | -0.10 |
| tricky | Baltic Dry Index hits highest level in a year | up | 0.91 / 0.03 | 0.98 | pos (+0.89) | +0.02 | +0.10 |
| tricky | Baltic Dry Index falls to lowest level in months | down | 0.04 / 0.93 | 0.99 | neg (-0.96) | -0.02 | -0.10 |
| tricky | Capesize rates rise 12% to $25,000 per day | up | 0.74 / 0.05 | 0.98 | pos (+0.91) | +0.02 | +0.10 |
| tricky | 500 ships stuck waiting outside port | up | 0.85 / 0.11 | 1.00 | neg (-0.79) | +0.02 | +0.10 |
| silly | Pirates steal all the ships | up | 0.80 / 0.05 | 0.55 | neg (-0.45) | +0.02 | +0.10 |
| silly | Elon Musk buys the ocean | ignored | 0.02 / 0.01 | 0.02 | neu (+0.06) | +0.00 | -0.00 |
| silly | Aliens land at Port of Rotterdam | ignored | 0.06 / 0.01 | 0.01 | neu (+0.05) | +0.00 | -0.00 |
| silly | Giant squid attacks bulk carrier | none | 0.03 / 0.02 | 0.99 | neg (-0.45) | -0.02 | -0.10 |
| silly | All the ships in the world sink | ignored | 0.03 / 0.02 | 0.05 | neu (+0.04) | +0.00 | -0.00 |

Several headlines together (the more you type, the more it moves):
| set | Add: share, change | Stress test: share, change |
|---|---|---|
| 3 bullish (SAFE list) | 52.6%, +0.05 pp | 57.7%, +0.26 pp (warning: above 17-49%) |
| 3 bearish (SAFE list) | 50.0%, -0.05 pp | 44.6%, -0.28 pp |
| 10 bullish | 55.3%, +0.16 pp | 67.6%, +0.67 pp (warning) |
| 10 bearish | 47.2%, -0.17 pp | 34.2%, -0.71 pp |
| 30 bullish | 61.5%, +0.42 pp | 80.5%, +1.21 pp (warning) |
| 3 irrelevant | 51.3%, 0.00 pp | unchanged, "nothing changes" note |

## (b) SAFE list (correct sign, confident, repeatable)
Bullish (effect "up"):
1. `Houthi attacks force bulk carriers to avoid the Red Sea` (up 0.94; tone is NEGATIVE, so this is the tone vs freight effect flag)
2. `China iron ore imports surge to record high` (up 0.94)
3. `Strong Chinese steel demand lifts Capesize rates` (up 0.94)

Bearish (effect "down"):
4. `China economic slowdown cuts steel production` (down 0.92)
5. `Capesize rates plunge as demand dries up` (down 0.95)
6. `China iron ore imports fall to lowest level in two years` (down 0.92)

Irrelevant (relevance 0.01, "Not about dry-bulk shipping, ignored"):
7. `Celebrity couple announces engagement`
8. `Best pasta recipe for a quick dinner` (also: `Local team wins the football championship`: FinBERT says +0.69 positive, ignored by relevance)

Also safe: `Baltic Dry Index hits highest level in a year` (up), `... falls to lowest level in months` (down), `Capesize rates rise 12% to $25,000 per day` (up), `PORT STRIKE SHUTS DOWN ALL TERMINALS` (down; all caps is fine). The six clickable examples in the app are all from this kind of list.

## (c) MISFIRE list (what to say: "the model is trained on about 400 labelled headlines; it learned patterns, not economics")
| headline | what happens | one-line explanation |
|---|---|---|
| Suez Canal traffic falls sharply as shipping diverts around Africa | down 0.95 (expected up) | it keys on "falls sharply", the word pattern, not on the longer route |
| Panama Canal drought cuts daily transits for bulk carriers | down 0.94 (expected up) | "cuts" reads as less demand; a few labelled examples only |
| Port strike halts grain loading in Santos | down 0.91 | strikes cut cargo volumes too, the label is genuinely ambiguous |
| Brazil iron ore exports jump as Capesize demand soars | down 0.53 vs up 0.46 (coin flip) | mixed wording; close to 50/50, so low confidence |
| Weak grain harvest cuts Panamax demand | up 0.72 (expected down) | "Panamax" and "grain" appear mostly in up examples |
| Port congestion eases as ships clear the backlog | up 0.68 (expected down) | "port congestion" is mostly an up pattern; it misses "eases" |
| Container freight rates jump on Asia-Europe route | down 0.88, relevance 1.00 | container news is not dry bulk, but the relevance filter lets it through |
| Oil tanker rates surge as sanctions bite | up 0.83, relevance 1.00 | same: tankers are not dry bulk |
| Suez Canal reopens and ships return to the Red Sea | ignored (relevance 0.26) | too few shipping keywords |
| Baltimore bridge collapse closes port to ships | none | an event type that is not in the training news |
| Great, another port strike, just what the market needed | down 0.69; FinBERT negative | sarcasm is read literally |
| No disruption expected at Suez Canal | none 0.69, FinBERT negative | negation is only partly understood |
| Rates up | ignored (relevance 0.01) | too short, no shipping context |
| Port of Singapore opens new berth / naming ceremony / new CFO | ignored (relevance 0.01 to 0.23) | routine company news is judged not relevant, so "neutral shipping" often ends up in the ignored bin |
| Shipowner publishes annual sustainability report | none, relevant 0.75 | the only routine item the model calls relevant and neutral |
| Pirates steal all the ships | relevant 0.55, up 0.80 | borderline relevance, silly input; a mild "up" |
| Giant squid attacks bulk carrier | relevant, none | "bulk carrier" triggers relevance |
| Ukraine grain exports halted by port attack | down 0.92 | war disrupting exports cuts cargo; defensible but not what many expect |
| 500 ships stuck waiting outside port | up 0.85 | fine, but FinBERT tone is negative (a good flag demo) |
| Elon Musk buys the ocean / Aliens land at Port of Rotterdam / All the ships sink | ignored | handled gracefully |

Rule of thumb for the presenter: keep to the SAFE list, and when something odd appears, call it a limitation of ~400 training labels. Do not defend a misfire as economics.

## (d) 60-second live-demo script
1. (0:00) Show the baseline: "BDI is 1,995 today; the model forecasts about 2,002 in five trading days (+0.33%). This week's news is 51% 'rates up'."
2. (0:10) Click the Houthi example. "FinBERT calls this NEGATIVE, our fine-tuned model says rates go UP, because it learned what a Red Sea diversion means for dry-bulk freight. The flag column shows this: tone does not equal freight effect."
3. (0:25) Click `Capesize rates plunge as demand dries up`. "Negative tone, rates down: here they agree."
4. (0:35) Ask the audience for one headline. If it is not about shipping: "Not about dry-bulk shipping, ignored: the relevance model filters it out."
5. (0:45) Point at the result: "The forecast moved by only a few hundredths of a point. One headline is one of 113 this week. And in back-tests the news barely improved the forecast (RMSE 0.0876 vs 0.0883), so we say that openly."
6. (0:55) Optional: switch to "Stress test", type 3 to 10 bullish headlines. "If this week's news were only these headlines, the forecast would move up to about 0.7 pp. The warning says this share is outside anything seen in real weeks, so it is not a forecast."

What to say about small movements: "A single headline barely moves a week of 100+ headlines. That is realistic, and the honest finding is that news added little predictive power on the test year. The point of the demo is that the NLP reads the headlines sensibly, not that headlines predict the BDI."

## (e) Pre-demo checklist
- Start the app about 2 minutes early: `OMP_NUM_THREADS=4 ~/.venvs/freight/bin/streamlit run app/app.py`, wait for the "Loading models" spinner to finish (about 20 s), then click one example and let it score (warms up the models).
- Offline: FinBERT and the fine-tuned models load from the local cache and `~/freight_models/`; test once with Wi-Fi off, if it fails set `HF_HUB_OFFLINE=1`.
- Only run one copy of the app (about 1.7 GB each); close other heavy programs, plug in power.
- Browser zoom 125 to 150% for the room; collapse the sidebar if the table is cut off; keep "Add to this week's news" selected.
- Keep this page open with the SAFE list. Refresh the browser once before starting so the app is on the newest code.
- Clear the text box (select all, delete) between rounds.
