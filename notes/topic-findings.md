# Topic findings (BERTopic + sentence embeddings)

Script: `scripts/embed_topics.py` · chart: `notes/figures/topic_lead_corr.png` · numbers: `data/topic_lead_corr.csv`

## Setup
- Each headline became a 768-number "meaning vector" (all-mpnet-base-v2). Headlines that mean similar things get similar vectors.
- BERTopic grouped those vectors into topics. Smallest topic = 55 headlines (tried 40 → 52 topics, 80 → 14 topics).
- Result: **31 topics**. 26% of headlines fit no clear topic (outlier group -1).
- Weekly features: share of each week's headlines per topic (`data/weekly_topics.csv`, outliers kept as `topic_outlier`, shares sum to 1), plus the week's average meaning vector squeezed to 10 numbers with PCA (`data/weekly_embed_pca.csv`, PCA fit on train weeks only).

## Most interesting topics (with example headlines)
- **#0 Coal trade** (2,244, biggest): "Kyrgyzstan ... Bans Road Coal Exports as Shipments to China Surge"
- **#5 Houthi attacks** (707): "Russians Helped Houthis Target International Shipping"
- **#9 Red Sea crisis / navies** (494): "Seafarers Can Now Refuse to Work Ships Transiting the Red Sea Region"
- **#6 Panama Canal / drought** (606): "How Does the Panama Canal Slowdown Affect Shipping Contracts?"
- **#3 Black Sea war** (745): "Ukrainian Navy Says It Hit Russian Salvage Ship In Sevastopol"
- **#14 Simandou iron ore mine, Guinea** (221): "Will Guinea's Simandou iron ore mine be the 'Pilbara killer'?"
- **#26 BHP–China iron ore dispute** (65): "Two iron ore ships idled off China as BHP dispute drags on"
- **#22 Ammonia / green fuels** (85): "Berge Bulk invests in two ammonia-fuelled Newcastlemax newbuilds"
- Also clean topics for grain (Ukraine deal, wheat/soy, river low water), Rio Tinto, Vale, port strikes, congestion, Hormuz.

## Do topics lead BDI? (204 train weeks, |r| > ~0.14 is roughly significant)
- **Short answer: barely.** Nothing beats |r| = 0.19. With 31 topics + 10 PCA parts tested, 2–3 hits this size are expected by luck alone.
- Next-week BDI % change:
  - Coal trade share: r = -0.15 (more coal-policy news → slightly weaker BDI next week). Big, steady topic, so this one is the most believable.
  - BHP–China dispute: r = +0.15, but only 7 train weeks have any such headline. Ignore.
  - Vale (+0.13), Black Sea (+0.12), Panama drought (+0.11): right direction for "disruption = higher rates", but below the significance line.
- BDI spike within 4 weeks:
  - Ammonia/green fuel: r = +0.19. Almost certainly a fluke (no sensible reason, tiny topic).
  - Suez transits: r = +0.14, borderline.
  - Red Sea / Houthi topics: slightly negative (-0.08 to -0.09). The Red Sea crisis hit container ships far more than dry bulk.
- PCA parts: best is PC3, r = -0.14 with next-week change. The rest are below 0.13. Weak.
- Outlier share: no link (r ≈ 0.00).
- **Takeaway:** topic shares are weak, noisy single predictors. Use a few big ones (coal, Black Sea, Panama, Red Sea) plus 2–3 PCA parts as extra model inputs, and check them on the test set. Don't expect a big jump.

## Caveats
- BERTopic was fit on **all** headlines, including test-period ones. It never saw BDI (no target leakage), but test-period themes (e.g. BHP dispute, Hormuz 2026) helped shape the topic list.
- Topic shares are noisy in weeks with few headlines.
- Correlation tests a straight-line link only. It says nothing about cause.
