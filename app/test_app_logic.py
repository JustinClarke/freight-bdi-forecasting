"""
Checks the GUI logic without starting Streamlit.

1. No typed headlines in "add" mode reproduces latest_row's ft_up_share (= build_daily.py).
2. An "up" headline raises the forecast, a "down" headline lowers it, an irrelevant one
   leaves it unchanged (both modes). Replace (stress test) shrinks toward the real share.
3. The forecast parts (average + BDI history + news) add up to the model's prediction.

Usage:
    OMP_NUM_THREADS=4 ~/.venvs/freight/bin/python app/test_app_logic.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import (SHRINK_M, stress_blend, clean_input, forecast_parts, load_bundle, load_models, load_real_window,  # noqa: E402
                 news_share, predict, score_headlines, share_band, up_share)

bundle = load_bundle()
row = bundle["latest_row"]
real = load_real_window(bundle["latest_date"])
assert bundle["std_coefs"]["ft_up_share"] > 0, "news coefficient should be positive"

# 1. Baseline matches the data build
base, _ = news_share(real, real.iloc[:0], "add", row)
assert abs(base - row["ft_up_share"]) <= 1e-6, (base, row["ft_up_share"])
r0 = predict(bundle, base)
print(f"[ok] 1. {len(real)} real headlines reproduce ft_up_share {base:.6f} "
      f"(diff {abs(base - row['ft_up_share']):.1e}); baseline forecast {r0:+.4%}")

# 2. Direction per headline type
typed = score_headlines(["Capesize rates surge on strong Brazilian iron ore exports",    # up
                         "China steel output falls as property slump deepens",           # down
                         "Local bakery wins award for best sourdough bread"], models=load_models())
print(typed[["headline", "ft_effect", "ft_p_relevant"]].round(2).to_string())
up, down, irrelevant = (typed.iloc[[i]] for i in range(3))
assert up["ft_effect"].item() == "up" and down["ft_effect"].item() == "down"
assert irrelevant["ft_p_relevant"].item() <= 0.5
for mode in ["add", "replace"]:
    r_up = predict(bundle, news_share(real, up, mode, row)[0])
    r_down = predict(bundle, news_share(real, down, mode, row)[0])
    s_irr, note = news_share(real, irrelevant, mode, row)
    r_irr = predict(bundle, s_irr)
    assert r_up > r0 > r_down, (mode, r_up, r0, r_down)
    assert abs(r_irr - r0) < 1e-6, (mode, r_irr, r0)
    assert (note != "") == (mode == "replace")        # replace explains why nothing changed
    assert abs(r_irr - r0) < 1e-6
    print(f"[ok] 2. {mode:7s}: up {r_up:+.4%} > base {r0:+.4%} > down {r_down:+.4%}; "
          f"irrelevant {r_irr:+.4%} (unchanged)")

# 3. Parts add up to the prediction
for s in [0.0, base, 1.0]:
    assert np.isclose(forecast_parts(bundle, s).sum(), predict(bundle, s), atol=1e-10)
print("[ok] 3. average + BDI history + news parts add up to the prediction")

# 4. Stress test: shrinkage formula, neutral near baseline, ordering, no extremes
bull = score_headlines(["Capesize rates surge on strong Brazilian iron ore exports",
                        "Houthi attacks force bulk carriers to divert around the Cape of Good Hope",
                        "Panama Canal cuts daily transits amid drought"], load_models())
bear = score_headlines(["China steel output falls as property slump deepens",
                        "Grain corridor reopens as Black Sea deal agreed",
                        "Dry bulk orderbook swells as owners order 40 new Kamsarmaxes"], load_models())
neutral = score_headlines(["Port of Singapore opens new berth", "Shipping firm names new finance director"],
                          load_models())
base_share, _ = up_share(real)
for name, d in [("bull", bull), ("bear", bear), ("neutral", neutral)]:
    sh, n = up_share(d)
    want = (n * sh + SHRINK_M * base_share) / (n + SHRINK_M) if n else row["ft_up_share"]
    got = news_share(real, d, "replace", row)[0]
    assert abs(got - want) < 1e-12, (name, got, want)
    print(f"     {name}: {n} relevant, typed share {sh:.0%} -> stress share {got:.1%}, forecast {predict(bundle, got):+.3%}")
r_bull, r_bear, r_neu = (predict(bundle, news_share(real, d, "replace", row)[0]) for d in (bull, bear, neutral))
assert r_bull > r_neu > r_bear or r_bull > r_bear, (r_bull, r_neu, r_bear)
assert r_bull > r_bear
assert abs(r_neu - r0) < 0.005, (r_neu, r0)      # neutral stays within 0.5 pp of baseline
lo, hi = share_band()
assert 0.15 < lo < 0.2 and 0.45 < hi < 0.52, (lo, hi)
print(f"[ok] 4. stress test: bullish {r_bull:+.3%} > neutral {r_neu:+.3%} (baseline {r0:+.3%}) > bearish {r_bear:+.3%}")

# 5. Odd inputs do not crash
texts, note = clean_input("  \n\n   a   b  \n" + "\n".join(f"h{i}" for i in range(40)) + "\n" + "x" * 500)
assert len(texts) == 30 and texts[0] == "a b" and note
texts, note = clean_input("y" * 500)
assert len(texts[0]) == 300 and note
odd = score_headlines(["🚢🚢🚢", "Rates up", "日本の港でストライキ", "!!!", "a", "BDI HITS 3000 !!!"], load_models())
assert len(odd) == 6 and odd["ft_p_relevant"].between(0, 1).all()
for mode in ["add", "replace"]:
    assert np.isfinite(predict(bundle, news_share(real, odd, mode, row)[0]))
for d in (bull, bear, neutral):
    sb = stress_blend(real, d)
    assert sb["weight"] == sb["n_rel"] / (sb["n_rel"] + SHRINK_M)
    assert (sb["typed_share"], sb["n_rel"]) == up_share(d)
print("[ok] 4b. stress_blend weight = n/(n+M), typed share = up_share")
print("[ok] 5. blank, long, emoji, non-English and very short inputs handled")
print("\nall tests passed")
