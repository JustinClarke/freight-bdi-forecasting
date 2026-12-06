"""
Is the big swing in the GUI's "Replace this week's news" mode real model behaviour or an
extrapolation artifact?  Reproduces every number in notes/gui-sensitivity.md.

Input:  models/gui_ridge.joblib, data/daily.csv, app/app.py (scoring + feature functions)
Output: results/gui_news_sensitivity.png, results/gui_three_scenarios.csv,
        results/gui_scenario_scores.csv (per-headline scores, cached so the models load once)

Usage:
    OMP_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/gui_sensitivity.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "app"))
from app import (forecast_parts, load_bundle, load_real_window, news_share,  # noqa: E402
                 predict, up_share)

bundle = load_bundle()
row = bundle["latest_row"]
scaler, ridge = bundle["model"].named_steps["scaler"], bundle["model"].named_steps["model"]
feats = bundle["features"]
i = feats.index("ft_up_share")
mu, sd, coef = scaler.mean_[i], scaler.scale_[i], ridge.coef_[i]
real = load_real_window(bundle["latest_date"])
base_share, base_rel = up_share(real)
base_ret = predict(bundle, base_share)
bdi = row["bdi"]
pd.set_option("display.width", 200)

# ---- 1. scaler and coefficient
print("== 1. scaler / coefficient")
print(f"mean {mu:.4f}  std {sd:.4f}  std-coef {coef:.5f}  intercept {ridge.intercept_:.5f}")
raw = coef / sd
print(f"raw coef {raw:.5f} per 1.00 share = {raw*100:.3f} pp of 5-day return per +100 pts of share "
      f"= {raw*10:.3f} pp per +10 pts of share")

# ---- 2. distribution
df = pd.read_csv(PROJECT / "data" / "daily.csv", parse_dates=["date"]).set_index("date")
print("\n== 2. ft_up_share distribution")
qs = {}
for name, d in [("train", df[df.split == "train"]), ("test", df[df.split == "test"]), ("all", df)]:
    s = d["ft_up_share"].dropna()
    qs[name] = [s.min(), s.quantile(.05), s.median(), s.quantile(.95), s.max()]
    print(f"{name:5s} n={len(s)}  min {qs[name][0]:.3f} p5 {qs[name][1]:.3f} med {qs[name][2]:.3f} "
          f"p95 {qs[name][3]:.3f} max {qs[name][4]:.3f}")
lo, p5, med, p95, hi = qs["all"]
print(f"days with n_relevant==0: {(df.n_relevant==0).sum()}; share==0 days: {(df.ft_up_share==0).sum()}; "
      f"share==1 days: {(df.ft_up_share==1).sum()}")
z = lambda s: (s - mu) / sd
print(f"latest real {base_share:.3f} (n_rel {base_rel}, {len(real)} headlines) z={z(base_share):+.2f}; "
      f"row value {row['ft_up_share']:.3f}")
print(f"z(1.0)={z(1):+.2f}  z(0.0)={z(0):+.2f}; train max z={z(qs['train'][4]):+.2f} min z={z(qs['train'][0]):+.2f}")
print(f"1.0 is {(1-hi)/sd:.2f} sd above data max {hi:.3f}; 0.0 is {(lo-0)/sd:.2f} sd below data min {lo:.3f}")

# ---- 3. decomposition
print("\n== 3. decomposition (pp of 5-day return)")
tab = pd.DataFrame({k: forecast_parts(bundle, s) * 100 for k, s in
                    [("before 51.3%", base_share), ("bullish 100%", 1.0), ("bearish 0%", 0.0)]})
tab.loc["TOTAL"] = tab.sum()
print(tab.round(3))
for k, s in [("bullish", 1.0), ("bearish", 0.0)]:
    print(f"{k}: total {predict(bundle, s):+.4%}, BDI {bdi*(1+predict(bundle,s)):.0f} vs base {bdi*(1+base_ret):.0f}")
grid = np.linspace(0, 1, 101)
news_pp = coef * (grid - mu) / sd * 100
fc = np.array([predict(bundle, g) * 100 for g in grid])

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.axvspan(0, lo, color="#d9d9d9", alpha=.6, lw=0, label="never seen in data")
ax.axvspan(hi, 1, color="#d9d9d9", alpha=.6, lw=0)
ax.axvspan(p5, p95, color="#9ecae1", alpha=.5, lw=0, label=f"5-95% of real weeks ({p5:.0%}-{p95:.0%})")
ax.axvline(lo, color="grey", ls=":", lw=1); ax.axvline(hi, color="grey", ls=":", lw=1)
ax.plot(grid, fc, color="#08519c", lw=2.2, label="forecast of 5-day change")
ax.scatter([base_share, 1, 0], [base_ret * 100, predict(bundle, 1) * 100, predict(bundle, 0) * 100],
           color="#d94801", zorder=5)
ax.annotate(f"today: {base_ret:+.2%}", (base_share, base_ret * 100), (base_share + .04, base_ret * 100 - .6))
ax.annotate(f"1 bullish headline,\nReplace: {predict(bundle,1):+.2%}", (1, predict(bundle, 1) * 100), (.62, 1.7))
ax.annotate(f"1 bearish headline,\nReplace: {predict(bundle,0):+.2%}", (0, predict(bundle, 0) * 100), (.03, -1.0))
ax.axhline(0, color="k", lw=.6)
ax.set_xlabel("ft_up_share (share of relevant headlines read as 'up')"); ax.set_ylabel("forecast 5-day change (%)")
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set_title("News effect on the forecast: only the blue band is backed by data", loc="left")
ax.legend(loc="lower right", frameon=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(PROJECT / "results" / "gui_news_sensitivity.png", dpi=150)
print("saved results/gui_news_sensitivity.png")
print("news contribution (pp) at share 0/.25/.5/.75/1:", news_pp[[0, 25, 50, 75, 100]].round(3))
print(f"news pp at p5 {coef*(p5-mu)/sd*100:+.3f}, p95 {coef*(p95-mu)/sd*100:+.3f}, min {coef*(lo-mu)/sd*100:+.3f}, max {coef*(hi-mu)/sd*100:+.3f}")
print(f"forecast range inside [p5,p95]: {predict(bundle,p5):+.3%} .. {predict(bundle,p95):+.3%}; "
      f"[min,max]: {predict(bundle,lo):+.3%} .. {predict(bundle,hi):+.3%}")

# ---- 4. realistic variation
print("\n== 4. natural week-to-week variation")
for name, d in [("all", df), ("train", df[df.split == "train"]), ("test", df[df.split == "test"])]:
    ch = d["ft_up_share"].diff(5).dropna()
    print(f"{name:5s} std of 5-row change {ch.std():.3f}; mean abs {ch.abs().mean():.3f}; "
          f"-> forecast change for 1 std = {raw*ch.std()*100:.3f} pp")
print(f"1 headline in Add mode (~{base_rel} relevant): share moves ~{abs(1-base_share)/(base_rel+1):.3f}"
      f" -> {raw*abs(1-base_share)/(base_rel+1)*100:.3f} pp")
print(f"1 std of the level (sd {sd:.3f}) = {raw*sd*100:.3f} pp; whole [p5,p95] range = {raw*(p95-p5)*100:.3f} pp")
print(f"for comparison: test RMSE of 5-day change = {bundle['test_metrics']['rmse_ret']*100:.2f} pp")

# ---- 5. monotone / sign / granularity (uses the app's own functions; share set directly)
print("\n== 5. monotone + granularity")
f = np.array([predict(bundle, g) for g in grid])
print("monotone increasing:", bool(np.all(np.diff(f) > 0)), "| slope pp per +10 pts share:", round(raw * 10, 3))
print("replace-mode share granularity with k typed relevant headlines (u = # up):")
rows = []
for k in [1, 3, 10, 30]:
    for lab, u in [("all up", k), ("all down", 0), ("mixed ~half", k // 2)]:
        s = u / k
        rows.append((k, lab, s, predict(bundle, s) * 100, z(s)))
print(pd.DataFrame(rows, columns=["k_typed", "case", "share", "forecast_pp", "z"]).round(3).to_string(index=False))
print("smallest possible step with k headlines = 1/k:",
      {k: round(raw * 100 / k, 3) for k in [1, 3, 10, 30]}, "pp")

# ---- 6. scenarios (real fine-tuned scores, cached)
SETS = {
 "bullish": ["Capesize rates surge as Brazilian iron ore shipments hit record high",
             "Panamax earnings jump on strong grain exports from South America",
             "Houthi attacks force bulk carriers to divert around Cape of Good Hope, tightening vessel supply",
             "China steel mills ramp up iron ore imports ahead of restocking season",
             "Red Sea disruption lifts dry bulk freight rates to multi-month highs",
             "Port congestion in Australia delays Capesize loadings, supporting rates"],
 "bearish": ["Capesize rates slump as China iron ore demand weakens",
             "China steel output falls as property slump deepens",
             "Dry bulk orderbook swells as owners order 40 new Kamsarmaxes",
             "Iron ore port stocks in China climb to record, cutting demand for Capesize shipments",
             "Supramax earnings tumble amid weak coal imports into India",
             "Panama Canal drought eases, restoring normal transits for bulk carriers"],
 "neutral": ["Port of Rotterdam publishes monthly container throughput statistics",
             "Shipping company appoints new chief financial officer",
             "Port of Santos publishes weekly vessel arrival schedule",
             "Port of Singapore announces scheduled berth maintenance",
             "Classification society publishes annual report on vessel safety",
             "Local bakery wins award for best sourdough bread"],
}
cache = PROJECT / "results" / "gui_scenario_scores.csv"
if cache.exists():
    scored = pd.read_csv(cache)
else:
    from app import load_models, score_headlines
    scored = pd.concat([score_headlines(t, load_models()).assign(scenario=k) for k, t in SETS.items()])
    scored.to_csv(cache, index=False)
print("\n== 6. per-headline scores")
print(scored[["scenario", "headline", "ft_effect", "ft_p_up", "ft_p_down", "ft_p_relevant"]].round(2).to_string(index=False))

M = 20   # pseudo-count weight for fix (b): typed share is shrunk toward this week's real share


def fixes(typed, mode):
    """Forecast under each candidate fix; returns dict name -> (share used, forecast)."""
    raw_share = news_share(real, typed, mode, row)[0]
    n_rel = up_share(typed)[1]
    out = {"as is": raw_share}
    if mode == "replace":
        out["(a1) clip 5-95%"] = float(np.clip(raw_share, p5, p95))
        out["(a2) clip min-max"] = float(np.clip(raw_share, lo, hi))
        out["(b) shrink, M=20"] = (n_rel * raw_share + M * base_share) / (n_rel + M) if n_rel else raw_share
    return out, n_rel

recs = []
for k in SETS:
    typed = scored[scored.scenario == k].reset_index(drop=True)
    for mode in ["add", "replace"]:
        fx, n_rel = fixes(typed, mode)
        for fname, s in fx.items():
            r = predict(bundle, s)
            recs.append(dict(scenario=k, mode=mode, fix=fname, n_typed=len(typed), n_relevant_typed=n_rel,
                             share_before=base_share, share_after=s, ret_before=base_ret, ret_after=r,
                             change_pp=(r - base_ret) * 100, bdi_now=bdi,
                             bdi_before=bdi * (1 + base_ret), bdi_after=bdi * (1 + r)))
out = pd.DataFrame(recs)
out.to_csv(PROJECT / "results" / "gui_three_scenarios.csv", index=False)
show = out.assign(ret_after=lambda d: d.ret_after * 100, ret_before=lambda d: d.ret_before * 100)
print("\n", show[["scenario", "mode", "fix", "n_relevant_typed", "share_after", "ret_after",
                  "change_pp", "bdi_after"]].round(3).to_string(index=False))
print(f"\nbaseline: share {base_share:.3f}, forecast {base_ret:+.3%}, BDI now {bdi:.0f} -> {bdi*(1+base_ret):.0f}")
print("fix (c) 'stress test' label changes no numbers. Fix (b-alt) require >=20 typed headlines: "
      "all three sets above have 6 -> Replace would be blocked.")
