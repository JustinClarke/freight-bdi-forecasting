"""
Freight news what-if: type shipping headlines and see how they move the predicted
Baltic Dry Index (BDI) 5 trading days ahead.

Input:  models/gui_ridge.joblib (scripts/train_gui_model.py),
        data/headlines_scored.csv + data/headlines_finetuned.csv (the real news window),
        FinBERT (ProsusAI/finbert) and the fine-tuned models in ~/freight_models/
Model: Ridge on BDI history + ft_up_share (the only news input; formula as in scripts/build_daily.py)

Usage:
    ~/.venvs/freight/bin/streamlit run app/app.py

The logic (scoring, the news feature, prediction) lives in plain functions so that
app/test_app_logic.py can import and test it without starting Streamlit.
"""

import sys
import time
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
from score_headlines import DISRUPTION_TERMS, count_terms  # noqa: E402  (same keyword list)

MODEL_DIR = Path.home() / "freight_models"
RELEVANT_P = 0.5          # a headline counts as "relevant" above this probability
SHRINK_M = 20             # Stress test: typed headlines count like a small sample next to 20 "real" ones
MAX_HEADLINES, MAX_CHARS = 30, 300   # live-demo limits
BATCH = 16                # small batches keep memory and heat low
MAX_LEN = 64              # same as the data build
EXAMPLES = [
    "Houthi attacks force bulk carriers to divert around the Cape of Good Hope",
    "China steel output falls as property slump deepens",
    "Capesize rates surge on strong Brazilian iron ore exports",
    "Capesize rates plunge as demand dries up",
    "Dry bulk orderbook swells as owners order 40 new Kamsarmaxes",
    "Celebrity couple announces engagement",
]
torch.set_num_threads(4)


# ---------------------------------------------------------------- loading (once per session)
@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(PROJECT / "models" / "gui_ridge.joblib")


@st.cache_resource
def load_models() -> dict:
    """The three small BERT classifiers, on CPU (a handful of headlines needs no GPU)."""
    out = {}
    for name, path in [("finbert", "ProsusAI/finbert"), ("effect", MODEL_DIR / "effect"),
                       ("relevance", MODEL_DIR / "relevance")]:
        tok = AutoTokenizer.from_pretrained(path)
        out[name] = (tok, AutoModelForSequenceClassification.from_pretrained(path).eval())
    return out


@st.cache_data
def share_band() -> tuple:
    """5th and 95th percentile of ft_up_share over all real days (the 'normal' range)."""
    s = pd.read_csv(PROJECT / "data" / "daily.csv")["ft_up_share"].dropna()
    return float(s.quantile(.05)), float(s.quantile(.95))


@st.cache_data
def load_real_window(latest_date: str) -> pd.DataFrame:
    """The real headlines in the 7 calendar days up to and including the latest day."""
    h = pd.read_csv(PROJECT / "data" / "headlines_scored.csv",
                    usecols=["published_date", "headline", "sentiment", "is_disruption"],
                    parse_dates=["published_date"])
    ft = pd.read_csv(PROJECT / "data" / "headlines_finetuned.csv").set_index("hid")
    h = h.join(ft)                                   # hid = row position, as in build_daily.py
    day = h["published_date"].dt.normalize()
    end = pd.Timestamp(latest_date)
    keep = (day > end - pd.Timedelta(days=7)) & (day <= end)
    return h[keep].reset_index(drop=True)


# ---------------------------------------------------------------- scoring typed headlines
def probs(model_pair, texts) -> torch.Tensor:
    tok, model = model_pair
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i:i + BATCH], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt")
            out.append(torch.softmax(model(**enc).logits, dim=-1))
    return torch.cat(out)


def score_headlines(texts, models) -> pd.DataFrame:
    """Per-headline scores, with the same column names as the real data files."""
    fin_model = models["finbert"][1]
    labels = [fin_model.config.id2label[i].lower() for i in range(fin_model.config.num_labels)]
    pf, pe, pr = (probs(models[m], texts) for m in ["finbert", "effect", "relevance"])
    df = pd.DataFrame({"headline": texts})
    df["sentiment"] = (pf[:, labels.index("positive")] - pf[:, labels.index("negative")]).numpy()
    df["ft_effect"] = [["up", "down", "none"][i] for i in pe.argmax(1).tolist()]
    df["ft_p_up"], df["ft_p_down"], df["ft_p_none"] = pe[:, 0].numpy(), pe[:, 1].numpy(), pe[:, 2].numpy()
    df["ft_p_relevant"] = pr[:, 1].numpy()
    df["is_disruption"] = [int(count_terms(t.lower(), DISRUPTION_TERMS) > 0) for t in texts]
    return df


# ---------------------------------------------------------------- feature and prediction
def up_share(h: pd.DataFrame):
    """ft_up_share over one window, exactly as build_daily.py: share of RELEVANT headlines
    (relevance p > 0.5) that the fine-tuned model labels "up". Returns (share, n_relevant)."""
    rel = h["ft_p_relevant"] > RELEVANT_P
    n_rel = int(rel.sum())
    return (float(((h["ft_effect"] == "up") & rel).sum() / n_rel) if n_rel else 0.0), n_rel


def clean_input(text: str):
    """Typed lines -> (headlines, friendly note). Blank lines dropped, whitespace stripped,
    at most MAX_HEADLINES lines and MAX_CHARS characters each."""
    texts = [" ".join(t.split()) for t in text.splitlines() if t.strip()]
    notes = []
    if len(texts) > MAX_HEADLINES:
        notes.append(f"Only the first {MAX_HEADLINES} headlines are used ({len(texts)} typed).")
        texts = texts[:MAX_HEADLINES]
    if any(len(t) > MAX_CHARS for t in texts):
        notes.append(f"Headlines longer than {MAX_CHARS} characters were shortened.")
        texts = [t[:MAX_CHARS] for t in texts]
    return texts, " ".join(notes)


def news_share(real, typed, mode: str, latest_row: dict):
    """ft_up_share after the user's headlines, plus a note when nothing could be computed.
    'add': typed headlines join the real week.
    'replace' (stress test): typed share shrunk toward this week's real share,
    share = (n_rel * typed_share + M * base_share) / (n_rel + M), so a few headlines cannot
    reach 0% or 100%."""
    if mode == "add":
        return up_share(pd.concat([real, typed], ignore_index=True))[0], ""
    share, n_rel = up_share(typed)
    if n_rel == 0:
        return latest_row["ft_up_share"], ("None of your headlines is about dry-bulk shipping "
                                           "(relevance p <= 0.5), so nothing changes.")
    base, _ = up_share(real)
    return (n_rel * share + SHRINK_M * base) / (n_rel + SHRINK_M), ""


def stress_blend(real, typed) -> dict:
    """Display-only numbers behind the stress-test blend (same up_share() as news_share):
    typed share, n relevant, weight of the typed headlines n/(n+M), and the real week's share."""
    typed_share, n_rel = up_share(typed)
    base, _ = up_share(real)
    return {"typed_share": typed_share, "n_rel": n_rel, "weight": n_rel / (n_rel + SHRINK_M),
            "base_share": base}


def forecast_parts(bundle: dict, share: float) -> pd.Series:
    """The Ridge forecast split into parts that add up to it exactly:
    average + BDI-history push (fixed at the latest day) + news push (coef x standardised share)."""
    scaler, ridge = bundle["model"].named_steps["scaler"], bundle["model"].named_steps["model"]
    x = pd.Series({**bundle["latest_row"], "ft_up_share": share})[bundle["features"]]
    push = pd.Series(ridge.coef_ * (x.values - scaler.mean_) / scaler.scale_, index=x.index)
    return pd.Series({"Average week (intercept)": ridge.intercept_,
                      "BDI history (fixed)": push.drop("ft_up_share").sum(),
                      "News: ft_up_share": push["ft_up_share"]})


def predict(bundle: dict, share: float) -> float:
    """Predicted 5-day % change (as a fraction); BDI history stays at the latest real day."""
    row = {**bundle["latest_row"], "ft_up_share": share}
    return float(bundle["model"].predict(pd.DataFrame([row])[bundle["features"]])[0])


# ---------------------------------------------------------------- the page
PAGES = ["Overview", "Try your headlines", "How it works", "Model accuracy"]
MODES = ["Add to this week's news", "Stress test: only my headlines"]
CSS = """<style>
@keyframes rise {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: none;}}
.reveal {animation: rise .5s ease-out;}
section[data-testid="stSidebar"] .stRadio label {padding: .15rem 0;}
</style>"""


def add_example(text):
    st.session_state["typed"] = (st.session_state.get("typed", "").rstrip() + "\n" + text).strip()


def clear_run():
    st.session_state["typed"] = ""
    st.session_state.pop("run", None)


def intro(title: str, plain: str):
    st.title(title)
    st.caption(plain)


def page_overview(bundle, real):
    row = bundle["latest_row"]
    base_share, base_rel = up_share(real)
    base_ret = predict(bundle, base_share)
    intro("Freight news what-if",
          "A look at the Baltic Dry Index (BDI), a daily price index for shipping raw materials like "
          "iron ore and coal, and what this week's news suggests for the next five trading days.")
    st.subheader(f"Where things stand, {bundle['latest_date']}")
    c = st.columns(4)
    c[0].metric("BDI today", f"{row['bdi']:,.0f}", help="Current level of the Baltic Dry Index.")
    c[1].metric("Forecast: 5-day change", f"{base_ret:+.2%}",
                help="Expected move over the next 5 trading days (about one week).")
    c[2].metric("Forecast: BDI in 5 trading days", f"{row['bdi'] * (1 + base_ret):,.0f}")
    c[3].metric("This week's 'up' share", f"{base_share:.1%}",
                f"of {base_rel} relevant / {len(real)} headlines", delta_color="off",
                help="Share of this week's shipping headlines that the news model reads as pushing "
                     "freight rates up (ft_up_share).")
    st.caption("The forecast starts from the recent price history. The news adds one small nudge, "
               "based on how many headlines point towards higher rates.")
    with st.expander("This week's real headlines"):
        st.dataframe(real[["published_date", "headline", "ft_effect", "ft_p_relevant"]],
                     hide_index=True)
    st.info("Want to see what different news would do? Open **Try your headlines** in the menu.")


def page_how():
    intro("How it works", "From a headline to a forecast, in four steps.")
    st.markdown(
        "**1. Is it about shipping?**  \n"
        "A fine-tuned language model gives each headline a relevance probability. Above 0.5 it counts; "
        "anything else (a phone launch, a football result) is ignored.\n\n"
        "**2. Would it push freight rates up?**  \n"
        "A second fine-tuned model labels each relevant headline *up*, *down* or *none* for dry-bulk "
        "freight rates. This is different from tone: a headline can sound bad but be good for rates.\n\n"
        "**3. Count the 'up' headlines.**  \n"
        "`ft_up_share` = relevant headlines labelled up / all relevant headlines in the week. A neutral "
        "(*none*) headline counts as not-up, so *none* and *down* have the same effect on this number. "
        "That is how the model was trained.\n\n"
        "**4. Feed it to the forecast.**  \n"
        "A Ridge regression (standardised inputs) combines the price history with `ft_up_share` to "
        "predict the 5-day change. The price-history inputs stay fixed at the latest real day.")
    st.subheader("The two modes")
    st.markdown(
        f"- **Add to this week's news:** your headlines join the real ones, then the share is recomputed. "
        "Closest to a real forecast, but one headline among ~100 barely moves it.\n"
        f"- **Stress test:** only your headlines are scored, then blended with the real week: "
        f"`blended = w x typed share + (1 - w) x real-week share`, with `w = n / (n + {SHRINK_M})` "
        "and n = your relevant headlines. This keeps a handful of headlines from producing 0% or 100%. "
        "The result is a hypothetical scenario, **not a forecast**.")
    st.caption("Plainly: a stress test asks 'what if the news looked like this?'. It does not say it will.")


def page_accuracy(bundle):
    cmp, m = bundle["compare"], bundle["test_metrics"]
    nv, b = cmp["naive (no change)"], cmp["Ridge base (BDI history only)"]
    intro("Model accuracy", "How the model did on data it never saw, March 2025 to March 2026 (267 days).")
    c = st.columns(3)
    c[0].metric("Direction right", f"{m['dir_acc']:.1%}", f"naive {nv['dir_acc']:.1%}", delta_color="off",
                help="How often the model got up vs down right. Naive = always guess 'up'.")
    c[1].metric("RMSE, 5-day % change", f"{m['rmse_ret']:.4f}", f"naive {nv['rmse_ret']:.4f}", delta_color="off",
                help="Typical size of the forecast error (lower is better).")
    c[2].metric("RMSE, BDI level", f"{m['rmse_level']:.0f}", f"naive {nv['rmse_level']:.0f}", delta_color="off")
    st.warning("News adds little predictive power in back-tests, so expect small changes. "
               f"Without the news feature: direction {b['dir_acc']:.1%}, RMSE {b['rmse_ret']:.4f}.")
    st.subheader("All models compared")
    st.table(pd.DataFrame(cmp).T.rename(columns={"rmse_ret": "RMSE % change", "rmse_level": "RMSE level",
             "dir_acc": "direction"}).style.format({"RMSE % change": "{:.4f}", "RMSE level": "{:.0f}",
                                                    "direction": "{:.1%}"}))
    st.caption(f"Model: StandardScaler + Ridge (alpha {bundle['alpha']:g}, chosen by time-series CV on "
               "2021-2025 training data). The bigger 30-feature models did not do better, and the "
               "XGBoost forecast jumps in steps that are hard to explain.")


def render_results(run, bundle, real):
    """Everything shown after 'Run analysis'. Same calculations as before the redesign."""
    row, mode, typed, texts = bundle["latest_row"], run["mode"], run["typed"], run["texts"]
    base_share, _ = up_share(real)
    base_ret = predict(bundle, base_share)

    st.subheader("What the model read")
    st.caption("Each headline is checked for relevance to dry-bulk shipping, then for its likely effect "
               "on freight rates. Tone alone is shown for comparison only.")
    rel = typed["ft_p_relevant"] > RELEVANT_P
    tone = typed["sentiment"].map(lambda v: "positive" if v > 0.1 else "negative" if v < -0.1 else "neutral")
    clash = rel & (((tone == "negative") & (typed["ft_effect"] == "up")) |
                   ((tone == "positive") & (typed["ft_effect"] == "down")))
    st.dataframe(pd.DataFrame({
        "headline": typed["headline"],
        "FinBERT tone": tone + typed["sentiment"].map(" ({:+.2f})".format),
        "freight effect (used)": typed["ft_effect"].where(rel, "Not about dry-bulk shipping, ignored"),
        "tone ≠ freight effect": clash.map({True: "YES", False: ""}),
        "p_up (info)": typed["ft_p_up"].round(2), "p_down (info)": typed["ft_p_down"].round(2),
        "relevance p (used)": typed["ft_p_relevant"].round(2),
        "disruption keyword (info)": typed["is_disruption"].map({1: "yes", 0: "no"}),
    }), hide_index=True)

    new_share, note = news_share(real, typed, mode, row)
    new_ret = predict(bundle, new_share)
    if note:
        st.info(note)
    st.subheader("Result" if mode == "add" else "Result: hypothetical stress test, not a forecast")
    lo, hi = share_band()
    if mode == "replace" and not note and not lo <= new_share <= hi:
        st.warning(f"This scenario is outside the historical range: real weeks had {lo:.0%}-{hi:.0%} "
                   f"'up' share (5th-95th percentile), this one has {new_share:.1%}.")
    c = st.columns(4)
    hyp = "" if mode == "add" else "Hypothetical "
    c[0].metric(f"{hyp}'Up' share: before -> after", f"{base_share:.1%} -> {new_share:.1%}",
                help="Share of relevant headlines pointing to higher freight rates.")
    c[1].metric(f"{hyp}5-day change: before -> after", f"{base_ret:+.2%} -> {new_ret:+.2%}",
                f"{(new_ret - base_ret) * 100:+.2f} points", delta_color="off")
    c[2].metric(f"{hyp}BDI in 5 days: after", f"{row['bdi'] * (1 + new_ret):,.0f}",
                f"{row['bdi'] * (new_ret - base_ret):+.1f} index points", delta_color="off")
    c[3].metric("BDI in 5 days: before", f"{row['bdi'] * (1 + base_ret):,.0f}")

    if mode == "replace" and not note:
        sb = stress_blend(real, typed)
        n_rel, w = sb["n_rel"], sb["weight"]
        if n_rel < 5:
            st.warning(f"Only {n_rel} relevant headline{'s' if n_rel != 1 else ''}: with so few, the "
                       "typed share can only take a few discrete values and the result is dominated "
                       "by the real week.")
        st.markdown(
            f"**How your headlines are blended (hypothetical)**\n\n"
            f"- Typed: {len(texts)} headline{'s' if len(texts) != 1 else ''}, of which **{n_rel} relevant** "
            f"(the rest are ignored). Typed-only 'up' share: **{sb['typed_share']:.1%}**.\n"
            f"- Influence: {n_rel} relevant headline{'s' if n_rel != 1 else ''} = **{w:.1%}** "
            f"(n / (n + {SHRINK_M})); the real week keeps **{1 - w:.1%}** "
            f"(real week 'up' share {sb['base_share']:.1%}).\n"
            f"- Formula: blended = weight x typed share + (1 - weight) x real-week share.\n"
            f"- This run: {w:.1%} x {sb['typed_share']:.1%} + {1 - w:.1%} x {sb['base_share']:.1%} "
            f"= **{new_share:.1%}**.")
        st.caption("The 'up' share counts only headlines labelled UP; a neutral (NONE) headline counts "
                   "as not-UP, exactly like a DOWN one, so NONE and DOWN have the identical effect on "
                   "the feature. This is how the model was trained.")

    st.caption("Typed headlines are a small share of the week's news, so the forecast moves a little. "
               "In back-tests news added little predictive power." if mode == "add" else
               "Your headlines are blended with this week's real share, so the forecast moves a "
               "little. In back-tests news added little predictive power.")

    with st.expander("Why did the forecast move? (breakdown)"):
        before, after = forecast_parts(bundle, base_share) * 100, forecast_parts(bundle, new_share) * 100
        st.caption("The forecast is the sum of these parts, in % points. Only the news part depends on "
                   "your headlines (Ridge coefficient x standardised 'up' share).")
        chart_df = pd.DataFrame({"part": after.index, "after (% points)": after.values,
                                 "before (% points)": before.values})
        chart_df["direction"] = ["pushes up" if v >= 0 else "pushes down" for v in after.values]
        st.altair_chart(alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("after (% points):Q", title="push on the 5-day forecast (% points)"),
            y=alt.Y("part:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["pushes up", "pushes down"],
                                                           range=["#257de0", "#ec4647"])),
            tooltip=["part", alt.Tooltip("before (% points):Q", format="+.3f"),
                     alt.Tooltip("after (% points):Q", format="+.3f")],
        ).properties(height=150), width="stretch")
        st.dataframe(chart_df.set_index("part")[["before (% points)", "after (% points)"]].round(3))


def page_try(bundle, real, models):
    intro("Try your headlines",
          "Write a few shipping headlines, press Run, and see how the forecast would shift.")
    st.markdown("**1. Your headlines**")
    st.caption("One per line. Click an example to add it.")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        cols[i % 3].button(ex, key=f"ex{i}", on_click=add_example, args=(ex,), width="stretch")
    st.text_area("Headlines", key="typed", height=140, label_visibility="collapsed",
                 placeholder="e.g. Capesize rates surge on strong Brazilian iron ore exports")
    st.markdown("**2. How should they be used?**")
    mode_label = st.radio("Mode", MODES, key="mode_label", horizontal=True, label_visibility="collapsed")
    mode = "add" if mode_label == MODES[0] else "replace"
    st.caption("Add: your headlines join this week's real news (closest to a real forecast)." if mode == "add"
               else "Stress test: a 'what if the news looked like this?' scenario. Hypothetical, not a forecast.")

    texts, limit_note = clean_input(st.session_state.get("typed", ""))
    if limit_note:
        st.info(limit_note)
    b1, b2, _ = st.columns([1.2, 1, 4])
    go = b1.button("Run analysis", type="primary", disabled=not texts, width="stretch")
    b2.button("Clear", on_click=clear_run, width="stretch")
    if not texts:
        st.caption("Add at least one headline to enable Run.")

    if go:
        placeholder = st.empty()
        with placeholder.container(), st.spinner("Reading your headlines..."):
            t0 = time.time()
            typed = score_headlines(texts, models)
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))     # a steady ~1 s load screen
        placeholder.empty()
        st.session_state["run"] = {"texts": texts, "mode": mode, "typed": typed, "fresh": True}

    run = st.session_state.get("run")
    if not run:
        return
    st.divider()
    if run["texts"] != texts or run["mode"] != mode:
        st.warning("Your headlines or mode changed since the last run. Press **Run analysis** to update. "
                   "The results below are from the earlier run.")
    reveal = run.pop("fresh", False)
    if reveal:
        st.markdown('<div class="reveal">', unsafe_allow_html=True)
    render_results(run, bundle, real)
    if reveal:
        st.markdown("</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Freight news what-if", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    # keep widget values when the user switches pages (Streamlit drops widgets that are not on screen)
    for k in ("typed", "mode_label"):
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    with st.spinner("Loading models (about 20 seconds, once)..."):
        models = load_models()
        bundle = load_bundle()
    real = load_real_window(bundle["latest_date"])

    with st.sidebar:
        st.markdown("### Freight news what-if")
        page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.caption("Predicts the Baltic Dry Index 5 trading days ahead. Stress-test results are "
                   "hypothetical scenarios, not forecasts.")

    if page == "Overview":
        page_overview(bundle, real)
    elif page == "Try your headlines":
        page_try(bundle, real, models)
    elif page == "How it works":
        page_how()
    else:
        page_accuracy(bundle)


if __name__ == "__main__":
    main()
