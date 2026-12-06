# Daily table: what each column means

File: `data/daily.csv`, built by `scripts/build_daily.py`. One row per BDI trading day, 2021-04-01 to 2026-03-31.
Everything in a row is known on day t. Targets look 5 (or 20) trading days ahead.

## Targets and split

| Column | Meaning |
|---|---|
| `bdi_t5` | BDI 5 trading days later |
| `ret_t5` | % change to then: `bdi_t5 / bdi - 1` |
| `up_t5` | 1 if `bdi_t5` is above today's BDI |
| `spike_20d` | 1 if the BDI is more than 15% above today on any of the next 20 trading days |
| `split` | `train` (up to 2025-02-28) or `test` (from 2025-03-07). The 4 days in between are dropped |

## Features

| Column | Meaning | Set |
|---|---|---|
| `bdi` | BDI today | base |
| `bdi_ret1`, `bdi_ret5`, `bdi_ret20` | BDI % change over the last 1, 5, 20 trading days | base |
| `bdi_vol20` | how jumpy the BDI was: std of daily % changes, last 20 days | base |
| `cape_ret5`, `pmx_ret5`, `smx_ret5` | Capesize, Panamax, Supramax 5-day % change, using yesterday's values (today's are part of today's BDI) | base |
| `vlsfo` | Singapore ship fuel price ($/t) | market |
| `vlsfo_chg5`, `brent_chg5`, `iron_chg5` | 5-trading-day % change of ship fuel, Brent oil, iron ore 62% | market |
| `month` | month number 1-12 | market |
| `cny_window` | 1 in the weeks around Chinese New Year | market |
| `n_news` | headlines in the last 7 days | news_old |
| `has_news` | 1 if there was any headline in the last 7 days (always 1 in this data) | news_old |
| `finbert_sent` | average FinBERT tone of all headlines, -1 to +1 | news_old |
| `kw_disrupt_count` | headlines with a disruption keyword (Red Sea, strike, drought...) | news_old |
| `n_relevant` | headlines the fine-tuned model calls shipping-relevant (p > 0.5) | news_new |
| `finbert_sent_rel` | FinBERT tone of the relevant headlines only | news_new |
| `ft_effect` | fine-tuned model: average (p_up - p_down) over relevant headlines. Above 0 = news points to higher rates | news_new |
| `ft_up_share`, `ft_down_share` | share of relevant headlines the fine-tuned model labels "rates up" / "rates down" | news_new |
| `zs_disrupt_share` | share of headlines the zero-shot model files under disruption or port congestion | news_new |
| `*_l5` | the news feature above, 5 trading days earlier (news one week before) | same set as the original |
| `emb_pc1` ... `emb_pc10` | the week's average headline meaning (sentence embedding), squeezed to 10 numbers with PCA fitted on train rows only | extra |
| `topic_<id>_share` | share of the week's headlines in each of the 10 biggest BERTopic topics (see below) | extra |

The news sets are built on top of `market`. `n_news` and `has_news` are plain counts, so they can go into `news_new` too.

News window: the 7 calendar days up to and including day t. An empty window would give 0 for counts, shares and averages. It never happens: every window has at least 16 headlines.

BERTopic topics used: 0 coal/energy exports, 1 dry bulk shipping, 2 steel/iron ore, 3 Black Sea/Russia, 4 wheat/soybean/corn, 5 Houthis/Red Sea, 6 Panama Canal drought, 7 Ukraine grain, 8 bunker fuel, 9 Red Sea crisis. The outlier topic (-1) is left out, but its headlines still count in the share's denominator.

## Caveats

- **Fine-tuning leak (small).** The fine-tuned model was trained on 400 labelled headlines, and the zero-shot setup was checked against the same labels. So the scores for those 400 headlines are a bit more accurate than for the rest. 120 of the 400 fall in the test period. That's about 400 of 16k headlines, so the effect is negligible.
- **Same-day market prices.** Brent, iron ore and VLSFO on day t are that day's closes. They are known by the end of day t, well before the target 5 days later.
- **`spike_20d` near the split.** For the last train rows, the 20-day look-ahead reaches into March 2025. That only affects the target, not the features.
- **Missing lags.** The first 5 rows have no `_l5` values (NaN).
