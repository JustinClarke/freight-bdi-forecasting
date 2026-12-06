# Extra predictors to try later

**Status:** parked. Get as much value as possible from the news features first, then try these.

All of these were checked on 2026-12-05 and download free through `yfinance` for Apr 2021 to Mar 2026. The exception is coal, noted below.

## Already in `data/prices.csv`

- **Capesize, Panamax and Supramax indices.** The BDI is built from these. Use last week's values only, because the same week's values are part of the BDI itself.
- **Handymax.** Drop it. It matches the BDI on 96% of days, so it's an export error.
- **Capesize below zero in early 2020.** These values are real, not an error, and they fall outside our date range.

## Candidates

| Data | Ticker | Why | Priority |
|---|---|---|---|
| Calendar: month, Chinese New Year weeks | none | The BDI drops every year around Chinese New Year | Must |
| Iron ore 62% futures | `TIO=F` | Iron ore is the biggest dry bulk cargo, mostly shipped to China | Must |
| Brent crude | `BZ=F` | Named on the slides. Use it alongside VLSFO | Must |
| BDRY freight futures fund | `BDRY` | Reflects traders' own expectations for the BDI | Strong |
| Star Bulk, Genco shares | `SBLK`, `GNK` | Investors price in expected freight rates | Optional |
| Copper, AUD/USD, USD/CNY | `HG=F`, `AUDUSD=X`, `CNY=X` | General signals of commodity demand and China's economy | Optional |
| Coal Rotterdam futures | `MTF=F` | Data stops in Dec 2025, leaving a gap in the test period | Skip |

## How to add them without hiding the news

Build the models in three steps so the news is tested fairly:

1. **BDI only:** last week's and the week before's BDI.
2. **+ market data:** the rows above.
3. **+ news:** FinBERT sentiment, share of negative news, disruption count.

Compare step 3 with step 2 to see what the news adds. Run BDRY as a separate comparison, the market's own forecast, not as a model input. It's strong enough to hide everything else.
