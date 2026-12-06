"""
Trains and compares the forecasting models Q1-Q5 (spec: notes/build-plan.md).

Input:  data/daily.csv  (one row per BDI trading day, split column train/test)
Output: results/metrics.csv      tidy table: question, model, feature_set, split, metric, value
        results/*.png            charts for the slides
        models/q1_best.joblib, q3_best.joblib, q4_best.joblib, gui_bundle.joblib
        models/gui_contract_xgb_old.md   notes for the earlier XGBoost GUI model (not used by the app)
        results/q*_table.csv, q5_*.csv, train_summary.json  (numbers for notes/model-results.md)

Rules (so the test numbers are honest):
  - every setting (Ridge alpha, logistic C, tree depth, XGBoost grid) is picked with
    TimeSeriesSplit(n_splits=5, gap=5) inside TRAIN only (gap=20 for the 20-day spike target)
  - every "best" choice (feature set, model family) is also made on the train CV score
  - the TEST rows are used once, at the end, for the reported numbers
  - linear models get a StandardScaler inside a Pipeline (fit on train only);
    trees don't need scaling, so they see raw values (this keeps the tree rules readable)

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/train_models.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT = Path(__file__).resolve().parent.parent
DATA, RESULTS, MODELS, NOTES = (PROJECT / d for d in ["data", "results", "models", "notes"])
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEED = 0
CV = TimeSeriesSplit(n_splits=5, gap=5)
CV_SPIKE = TimeSeriesSplit(n_splits=5, gap=20)   # spike target looks 20 days ahead
N_INDEPENDENT = 55                                # ~267 test days / 5-day overlapping targets

# Chart colours (reference palette): model = blue, naive = grey, highlight = orange
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8c8c8c", "#191919"

# ---------------------------------------------------------------- feature sets
BASE = ["bdi", "bdi_ret1", "bdi_ret5", "bdi_ret20", "bdi_vol20", "cape_ret5", "pmx_ret5", "smx_ret5"]
MARKET = BASE + ["vlsfo", "vlsfo_chg5", "brent_chg5", "iron_chg5", "month", "cny_window"]
lag = lambda cols: cols + [f"{c}_l5" for c in cols]           # add the 1-week-earlier copies
OLD_COLS = lag(["n_news", "finbert_sent", "kw_disrupt_count"])  # has_news dropped: always 1
NEW_COLS = lag(["n_relevant", "finbert_sent_rel", "ft_effect", "ft_up_share",
                "ft_down_share", "zs_disrupt_share"])
EXTRA_COLS = [f"emb_pc{i}" for i in range(1, 11)] + [f"topic_{i}_share" for i in range(10)]
GUI_NEWS = lag(["ft_effect", "ft_up_share", "ft_down_share", "n_relevant", "finbert_sent_rel"])

def dedupe(cols):
    return list(dict.fromkeys(cols))

SETS = {
    "base": BASE,
    "market": MARKET,
    "news_old": MARKET + OLD_COLS,
    "news_new": dedupe(MARKET + NEW_COLS + lag(["n_news"])),
    "news_all": dedupe(MARKET + OLD_COLS + NEW_COLS),
    "news_new_extra": dedupe(MARKET + NEW_COLS + lag(["n_news"]) + EXTRA_COLS),
    "gui": dedupe(MARKET + OLD_COLS + GUI_NEWS),   # no zs_/emb_/topic_: cheap to compute live
}
NEWS_SETS = [s for s in SETS if s not in ("base", "market")]
HEAVY = ("zs_", "emb_", "topic_")
GUI_OK = [s for s in SETS if all(c in SETS[s] for c in ["ft_effect", "finbert_sent", "kw_disrupt_count"])
          and not any(c.startswith(HEAVY) for c in SETS[s])]

# Small grids (XGBoost <= 20 combos)
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
LOGIT_CS = [0.001, 0.01, 0.1, 1, 10]
XGB_GRID = {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.03, 0.1],
            "model__n_estimators": [100, 300]}                  # 12 combos
TREE_GRID = {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100]}
XGB_FIXED = dict(tree_method="hist", n_jobs=4, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=10, random_state=SEED)

rows = []   # tidy metrics


def record(question, model, fset, split, metrics):
    for k, v in metrics.items():
        rows.append(dict(question=question, model=model, feature_set=fset, split=split,
                         metric=k, value=float(v)))


def linear_pipe(est):
    return Pipeline([("scaler", StandardScaler()), ("model", est)])


def tree_pipe(est):
    return Pipeline([("model", est)])


def xgb_early_stop(pipe, X, y, classifier=False):
    """Pick the number of trees by early stopping on the last 20% of TRAIN, then refit on all train."""
    params = {k.split("__")[1]: v for k, v in pipe.get_params().items()
              if k.startswith("model__") and k.split("__")[1] in ("max_depth", "learning_rate",
                                                                  "scale_pos_weight")}
    cut = int(len(X) * 0.8)
    Est = XGBClassifier if classifier else XGBRegressor
    es = Est(n_estimators=1000, early_stopping_rounds=30, **params, **XGB_FIXED)
    es.fit(X.iloc[:cut], y.iloc[:cut], eval_set=[(X.iloc[cut:], y.iloc[cut:])], verbose=False)
    n = int(es.best_iteration) + 1
    final = tree_pipe(Est(n_estimators=n, **params, **XGB_FIXED)).fit(X, y)
    return final, n


# ---------------------------------------------------------------- data
df = pd.read_csv(DATA / "daily.csv", parse_dates=["date"]).set_index("date")
df = df.iloc[5:]                                         # first 5 rows: _l5 lags are NaN
assert df[sorted(set(sum(SETS.values(), [])))].notna().all().all()
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
print(f"train {len(tr)} rows {tr.index.min():%Y-%m-%d}..{tr.index.max():%Y-%m-%d}, "
      f"test {len(te)} rows {te.index.min():%Y-%m-%d}..{te.index.max():%Y-%m-%d}")
print("GUI-compatible feature sets:", GUI_OK)


# ================================================================ Q1: BDI in 5 days
def q1_test_metrics(pred_ret):
    y, lvl = te["ret_t5"].values, te["bdi_t5"].values
    pred_lvl = te["bdi"].values * (1 + pred_ret)
    return {"rmse_level": mean_squared_error(lvl, pred_lvl) ** 0.5,
            "mae_level": mean_absolute_error(lvl, pred_lvl),
            "r2_level": r2_score(lvl, pred_lvl),
            "rmse_ret": mean_squared_error(y, pred_ret) ** 0.5,
            "r2_ret": r2_score(y, pred_ret),
            "dir_acc": np.mean(np.sign(pred_ret) == np.sign(y)) if np.any(pred_ret != 0)
            else np.mean(y > 0)}   # naive has no direction: score it as "always up"


def cv_rmse(est, X, y, cv=CV):
    return -cross_val_score(est, X, y, cv=cv, scoring="neg_root_mean_squared_error").mean()


print("\n=== Q1: regression of ret_t5 ===")
q1_models, q1_cv, q1_pred = {}, {}, {}
naive_pred = np.zeros(len(te))
record("Q1", "naive", "-", "test", q1_test_metrics(naive_pred))
q1_cv[("naive", "-")] = cv_rmse(DummyRegressor(strategy="constant", constant=0.0),
                                tr[BASE], tr["ret_t5"])
record("Q1", "naive", "-", "cv", {"rmse_ret": q1_cv[("naive", "-")]})

for fset, cols in SETS.items():
    X, y = tr[cols], tr["ret_t5"]
    ols = linear_pipe(LinearRegression())
    ridge = GridSearchCV(linear_pipe(Ridge()), {"model__alpha": RIDGE_ALPHAS}, cv=CV,
                         scoring="neg_root_mean_squared_error").fit(X, y)
    xgb = GridSearchCV(tree_pipe(XGBRegressor(**XGB_FIXED)), XGB_GRID, cv=CV,
                       scoring="neg_root_mean_squared_error").fit(X, y)
    xgb_final, n_trees = xgb_early_stop(xgb.best_estimator_, X, y)
    fitted = {"ols": ols.fit(X, y), "ridge": ridge.best_estimator_, "xgb": xgb_final}
    cvs = {"ols": cv_rmse(linear_pipe(LinearRegression()), X, y),
           "ridge": -ridge.best_score_, "xgb": cv_rmse(clone(xgb_final), X, y)}
    for m, est in fitted.items():
        q1_models[(m, fset)] = est
        q1_cv[(m, fset)] = cvs[m]
        q1_pred[(m, fset)] = est.predict(te[cols])
        record("Q1", m, fset, "cv", {"rmse_ret": cvs[m]})
        record("Q1", m, fset, "test", q1_test_metrics(q1_pred[(m, fset)]))
    record("Q1", "ridge", fset, "param", {"alpha": ridge.best_params_["model__alpha"]})
    record("Q1", "xgb", fset, "param", {"max_depth": xgb.best_params_["model__max_depth"],
                                        "learning_rate": xgb.best_params_["model__learning_rate"],
                                        "n_trees_early_stop": n_trees})
    print(f"  {fset:15s} ridge alpha={ridge.best_params_['model__alpha']:<6} "
          f"xgb {xgb.best_params_} -> {n_trees} trees")

M = pd.DataFrame(rows)


def table(question, split="test"):
    t = M[(M.question == question) & (M.split == split)]
    return t.pivot_table(index=["model", "feature_set"], columns="metric", values="value", sort=False)


q1_tab = table("Q1")
q1_tab["cv_rmse_ret"] = [q1_cv[k] for k in q1_tab.index]
pd.set_option("display.width", 200)
print(q1_tab[["cv_rmse_ret", "rmse_ret", "r2_ret", "dir_acc", "rmse_level", "mae_level", "r2_level"]]
      .round(4).to_string())

# Pre-declared Ridge rule. The news set is chosen by train CV (not by test).
naive_rmse = q1_tab.loc[("naive", "-"), "rmse_ret"]
ridge_news = min(NEWS_SETS, key=lambda s: q1_cv[("ridge", s)])
r = q1_tab.loc[("ridge", ridge_news)]
passes = (r["rmse_ret"] < naive_rmse) and (r["dir_acc"] > 0.55)
n_pass = sum((q1_tab.loc[("ridge", s), "rmse_ret"] < naive_rmse) and
             (q1_tab.loc[("ridge", s), "dir_acc"] > 0.55) for s in NEWS_SETS)
verdict = (f"Ridge verdict: news set picked by train CV = {ridge_news}; test RMSE(ret) "
           f"{r['rmse_ret']:.4f} vs naive {naive_rmse:.4f}, dir. acc {r['dir_acc']:.1%} -> "
           f"{'PASS: good enough' if passes else 'FAIL: not good enough'} "
           f"({n_pass}/{len(NEWS_SETS)} Ridge news sets would pass on test)")
print("\n" + verdict)
record("Q1", "ridge", ridge_news, "verdict", {"pass": passes})

# Best models (all chosen by train CV RMSE)
fams = ["ols", "ridge", "xgb"]
best_q1 = min([(m, s) for m in fams for s in SETS], key=q1_cv.get)
best_q1_news = min([(m, s) for m in fams for s in NEWS_SETS], key=q1_cv.get)
best_family = min(fams, key=lambda m: np.mean([q1_cv[(m, s)] for s in SETS]))
best_gui = min([(m, s) for m in fams for s in GUI_OK], key=q1_cv.get)
print(f"best Q1 by CV: {best_q1}; best with news: {best_q1_news}; best family: {best_family}; "
      f"best GUI-compatible: {best_gui}")


def block_bootstrap_diff(pred, n_boot=1000, block=20):
    """95% interval for (model RMSE - naive RMSE) on ret_t5, resampling 20-day blocks of test."""
    rng = np.random.default_rng(SEED)
    y = te["ret_t5"].values
    n = len(y)
    starts = np.arange(n - block + 1)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block)
                              for s in rng.choice(starts, n // block + 1)])[:n]
        diffs.append(np.sqrt(np.mean((y[idx] - pred[idx]) ** 2)) - np.sqrt(np.mean(y[idx] ** 2)))
    return np.percentile(diffs, [2.5, 97.5])


for fset in SETS:
    lo, hi = block_bootstrap_diff(q1_pred[(best_family, fset)])
    record("Q1", best_family, fset, "test_bootstrap", {"rmse_ret_minus_naive_lo": lo,
                                                       "rmse_ret_minus_naive_hi": hi})

# ================================================================ Q2: what moves the BDI
print("\n=== Q2: OLS with HAC errors on", best_q1_news[1], "===")
q2_cols = SETS[best_q1_news[1]]
Xs = (tr[q2_cols] - tr[q2_cols].mean()) / tr[q2_cols].std()
ys = (tr["ret_t5"] - tr["ret_t5"].mean()) / tr["ret_t5"].std()
ols_hac = sm.OLS(ys, sm.add_constant(Xs)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
coefs = pd.DataFrame({"std_coef": ols_hac.params, "p_value": ols_hac.pvalues}).drop("const")
coefs = coefs.reindex(coefs["std_coef"].abs().sort_values().index)
print(coefs.round(3).iloc[::-1].to_string())
print(f"train R² = {ols_hac.rsquared:.3f}")
for f, rr in coefs.iterrows():
    record("Q2", "ols_hac", best_q1_news[1], "train", {f"coef__{f}": rr["std_coef"],
                                                       f"pvalue__{f}": rr["p_value"]})

fig, ax = plt.subplots(figsize=(7, 0.28 * len(coefs) + 1.2))
sig = coefs["p_value"] < 0.05
ax.barh(coefs.index, coefs["std_coef"], color=np.where(sig, ORANGE, "#c9c9c9"), height=0.7)
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("standardised coefficient (effect of +1 std on ret_t5, in std)")
ax.set_title(f"Q2: what moves the 5-day BDI change? (OLS, HAC errors, set '{best_q1_news[1]}')\n"
             "orange = significant at 5%, grey = not", fontsize=10, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS / "q2_std_coefficients.png", dpi=150)
plt.close(fig)

best_est = q1_models[best_q1]
perm = permutation_importance(best_est, te[SETS[best_q1[1]]], te["ret_t5"], n_repeats=20,
                              random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=1)
pimp = pd.Series(perm.importances_mean, index=SETS[best_q1[1]]).sort_values(ascending=False)
print(f"\npermutation importance on TEST of best model {best_q1} (RMSE increase):")
print(pimp.head(10).round(5).to_string())
for f, v in pimp.items():
    record("Q2", best_q1[0], best_q1[1], "test_perm_importance", {f"perm__{f}": v})

# ================================================================ Q3: up or down
def clf_metrics(y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba) if len(np.unique(proba)) > 1 else 0.5,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def run_classification(q, target, cv, scoring, fam_specs):
    """Majority baseline + each model family per feature set. Returns fitted models and CV scores."""
    models, cvsc = {}, {}
    y_tr, y_te = tr[target].astype(int), te[target].astype(int)
    maj = DummyClassifier(strategy="most_frequent").fit(tr[BASE], y_tr)
    record(q, "majority", "-", "test",
           clf_metrics(y_te, maj.predict(te[BASE]), maj.predict_proba(te[BASE])[:, 1]))
    if q == "Q4":   # "never spike" scores F1 = 0, so also show the opposite trivial rule
        ones = np.ones(len(y_te), dtype=int)
        record(q, "always_positive", "-", "test", clf_metrics(y_te, ones, ones * 0.5))
    for fset, cols in SETS.items():
        for name, (pipe, grid, is_xgb) in fam_specs.items():
            gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring).fit(tr[cols], y_tr)
            est, score = gs.best_estimator_, gs.best_score_
            if is_xgb:
                est, n = xgb_early_stop(est, tr[cols], y_tr, classifier=True)
                score = cross_val_score(clone(est), tr[cols], y_tr, cv=cv, scoring=scoring).mean()
                record(q, name, fset, "param", {"n_trees_early_stop": n})
            record(q, name, fset, "param", {k.split("__")[1]: v for k, v in gs.best_params_.items()})
            models[(name, fset)], cvsc[(name, fset)] = est, score
            record(q, name, fset, "cv", {scoring: score})
            record(q, name, fset, "test", clf_metrics(y_te, est.predict(te[cols]),
                                                      est.predict_proba(te[cols])[:, 1]))
    return models, cvsc


print("\n=== Q3: up_t5 ===")
q3_models, q3_cv = run_classification("Q3", "up_t5", CV, "roc_auc", {
    "logit": (linear_pipe(LogisticRegression(max_iter=2000)), {"model__C": LOGIT_CS}, False),
    "xgb": (tree_pipe(XGBClassifier(**XGB_FIXED)), XGB_GRID, True)})

print("=== Q4: spike_20d ===")
pos = tr["spike_20d"].mean()
q4_models, q4_cv = run_classification("Q4", "spike_20d", CV_SPIKE, "f1", {
    "tree": (tree_pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
             TREE_GRID, False),
    "xgb": (tree_pipe(XGBClassifier(scale_pos_weight=(1 - pos) / pos, **XGB_FIXED)),
            XGB_GRID, True)})

M = pd.DataFrame(rows)
q3_tab = table("Q3")
q3_tab["cv_auc"] = [q3_cv.get(k, np.nan) for k in q3_tab.index]
q4_tab = table("Q4")
q4_tab["cv_f1"] = [q4_cv.get(k, np.nan) for k in q4_tab.index]
clf_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"]
print("\nQ3 (positive class = up) TEST:")
print(q3_tab[["cv_auc"] + clf_cols].round(3).to_string())
print("\nQ4 (positive class = spike) TEST:")
print(q4_tab[["cv_f1"] + clf_cols].round(3).to_string())

best_q3 = max(q3_cv, key=q3_cv.get)
best_q4 = max(q4_cv, key=q4_cv.get)
best_tree = max([k for k in q4_cv if k[0] == "tree"], key=q4_cv.get)
print(f"best Q3 by CV: {best_q3}; best Q4 by CV: {best_q4}; best tree: {best_tree}")

tree = q4_models[best_tree].named_steps["model"]
rules = export_text(tree, feature_names=SETS[best_tree[1]], decimals=3, show_weights=True)
(RESULTS / "q4_tree_rules.txt").write_text(
    f"Decision tree for spike_20d, feature set '{best_tree[1]}' (raw, unscaled values).\n"
    f"weights = [no spike, spike] after class_weight='balanced'\n\n{rules}")
print(rules)
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(tree, feature_names=SETS[best_tree[1]], class_names=["no spike", "spike"], filled=True,
          impurity=False, proportion=True, rounded=True, fontsize=8, ax=ax)
ax.set_title(f"Q4: decision tree for a >15% BDI spike within 20 days (set '{best_tree[1]}')")
fig.tight_layout()
fig.savefig(RESULTS / "q4_tree.png", dpi=130)
plt.close(fig)

# ================================================================ Q5: what-if
# Direction of "calm" for each news feature (heavy disruption = the other tail).
# Disruption headlines get labelled "rates up" by the fine-tuned model, so heavy
# disruption = high ft_effect / ft_up_share, low ft_down_share, negative tone.
CALM_LOW = ["kw_disrupt_count", "zs_disrupt_share", "ft_effect", "ft_up_share"]   # calm = p10
CALM_HIGH = ["finbert_sent", "finbert_sent_rel", "ft_down_share"]                 # calm = p90


def scenario_rows(model_key):
    m, fset = model_key
    cols = SETS[fset]
    base = te[cols].iloc[-1].copy()
    q = tr[cols].quantile([0.1, 0.5, 0.9])
    best, worst = base.copy(), base.copy()
    for c in cols:
        root = c.removesuffix("_l5")
        if root in CALM_LOW:
            best[c], worst[c] = q.loc[0.1, c], q.loc[0.9, c]
        elif root in CALM_HIGH:
            best[c], worst[c] = q.loc[0.9, c], q.loc[0.1, c]
    best[["brent_chg5", "vlsfo_chg5"]] = 0.0
    worst[["brent_chg5", "vlsfo_chg5"]] = 0.10
    sc = pd.DataFrame({"best (calm news, stable oil)": best, "base (latest test day)": base,
                       "worst (heavy disruption, oil +10%)": worst})
    pred = q1_models[model_key].predict(sc.T[cols])
    out = pd.DataFrame({"pred_ret_t5": pred, "pred_bdi_t5": base["bdi"] * (1 + pred)},
                       index=sc.columns)
    changed = sc[(sc.nunique(axis=1) > 1)]
    return out, changed


print(f"\n=== Q5: what-if with {best_q1_news} (latest test day {te.index[-1]:%Y-%m-%d}, "
      f"BDI {te['bdi'].iloc[-1]:.0f}, actual BDI 5 days later {te['bdi_t5'].iloc[-1]:.0f}) ===")
q5_out, q5_changed = scenario_rows(best_q1_news)
print(q5_out.round(4).to_string())
print("feature values that differ between scenarios:")
print(q5_changed.round(4).to_string())
for sc_name, rr in q5_out.iterrows():
    record("Q5", best_q1_news[0], best_q1_news[1], sc_name.split(" ")[0],
           {"pred_ret_t5": rr["pred_ret_t5"], "pred_bdi_t5": rr["pred_bdi_t5"]})
if best_gui != best_q1_news:
    q5_gui, _ = scenario_rows(best_gui)
    print(f"same scenarios with the GUI model {best_gui}:")
    print(q5_gui.round(4).to_string())
    for sc_name, rr in q5_gui.iterrows():
        record("Q5", best_gui[0], best_gui[1], sc_name.split(" ")[0],
               {"pred_ret_t5": rr["pred_ret_t5"], "pred_bdi_t5": rr["pred_bdi_t5"]})
else:
    q5_gui = q5_out

# ================================================================ charts: key test
M = pd.DataFrame(rows)
fs_order = list(SETS)
kt = q1_tab.loc[best_family].reindex(fs_order)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric, label, naive_v, better in [
        (axes[0], "dir_acc", "directional accuracy (test)", q1_tab.loc[("naive", "-"), "dir_acc"],
         "higher is better"),
        (axes[1], "rmse_ret", "RMSE of 5-day % change (test)", naive_rmse, "lower is better")]:
    vals = kt[metric]
    colors = [ORANGE if s in NEWS_SETS else BLUE for s in fs_order]
    ax.bar(fs_order, vals, color=colors, width=0.65)
    ax.axhline(naive_v, color=GREY, ls="--", lw=1.5)
    ax.text(len(fs_order) - 0.5, naive_v, " naive" + (" (always up)" if metric == "dir_acc" else
                                                       " (no change)"),
            va="bottom", ha="right", color=INK, fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1%}" if metric == "dir_acc" else f"{v:.4f}", ha="center",
                va="bottom", fontsize=8, color=INK)
    lo = min(vals.min(), naive_v)
    ax.set_ylim(lo * 0.9 if metric == "rmse_ret" else 0.4, max(vals.max(), naive_v) * 1.06)
    ax.set_title(f"{label}\n{better}", fontsize=10, loc="left")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.suptitle(f"Does news add predictive power? {best_family.upper()} by feature set "
             f"(blue = no news, orange = with news)", fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS / "key_test_news_value.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4.2))
dates = te.index + pd.tseries.offsets.BDay(5)          # plot against the day being predicted
ax.plot(dates, te["bdi_t5"], color=INK, lw=2, label="actual BDI")
ax.plot(dates, te["bdi"], color=GREY, lw=1.5, ls="--", label="naive (BDI today)")
ax.plot(dates, te["bdi"] * (1 + q1_pred[best_q1]), color=BLUE, lw=1.5,
        label=f"best model by CV: {best_q1[0]} / {best_q1[1]}")
ax.set_ylabel("BDI level")
ax.set_title("Q1 test period: BDI 5 trading days ahead, actual vs predicted", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(RESULTS / "q1_actual_vs_predicted.png", dpi=150)
plt.close(fig)

# ================================================================ save
M = pd.DataFrame(rows)
M.to_csv(RESULTS / "metrics.csv", index=False, float_format="%.6g")
joblib.dump({"model": q1_models[best_q1], "features": SETS[best_q1[1]], "key": best_q1},
            MODELS / "q1_best.joblib")
joblib.dump({"model": q3_models[best_q3], "features": SETS[best_q3[1]], "key": best_q3},
            MODELS / "q3_best.joblib")
joblib.dump({"model": q4_models[best_q4], "features": SETS[best_q4[1]], "key": best_q4},
            MODELS / "q4_best.joblib")
joblib.dump({"model": q4_models[best_tree], "features": SETS[best_tree[1]], "key": best_tree},
            MODELS / "q4_tree.joblib")

gui_cols = SETS[best_gui[1]]
gui_test = q1_tab.loc[best_gui].to_dict()
gui_test["naive_rmse_ret"] = naive_rmse
gui_test["naive_rmse_level"] = q1_tab.loc[("naive", "-"), "rmse_level"]
joblib.dump({
    "model": q1_models[best_gui],
    "model_family": best_gui[0],
    "features": gui_cols,
    "latest_row": {k: float(v) for k, v in te[gui_cols].iloc[-1].items()},
    "latest_date": f"{te.index[-1]:%Y-%m-%d}",
    "train_quantiles": {c: {"p10": float(tr[c].quantile(0.1)), "p50": float(tr[c].quantile(0.5)),
                            "p90": float(tr[c].quantile(0.9))} for c in gui_cols},
    "feature_set_name": best_gui[1],
    "test_metrics": {k: float(v) for k, v in gui_test.items()},
    "target": "ret_t5 (predicted BDI in 5 trading days = bdi * (1 + prediction))",
}, MODELS / "gui_bundle.joblib")

contract = f"""# GUI contract: how to turn typed headlines into model features

Bundle: `models/gui_bundle.joblib` (keys: model, model_family, features, latest_row, latest_date,
train_quantiles, feature_set_name, test_metrics, target). Model: **{best_gui[0]}** on feature set
**{best_gui[1]}**, chosen by train CV among GUI-compatible sets {GUI_OK}.
Call `bundle["model"].predict(X)` with a one-row DataFrame whose columns are exactly
`bundle["features"]` in that order. Output = predicted `ret_t5`;
predicted BDI in 5 trading days = `bdi * (1 + ret_t5)`.

Features in order:
`{", ".join(gui_cols)}`

## Step 1: per-headline scores (same models as the data build)
| Score | How | Source |
|---|---|---|
| `sentiment` | FinBERT `ProsusAI/finbert`, softmax, `p_positive - p_negative` (max_length 64) | scripts/score_headlines.py |
| `is_disruption` | 1 if the lower-cased headline contains any DISRUPTION_TERMS as a whole word/phrase (regex `\\b<term>\\b`) | scripts/score_headlines.py (copy the list exactly) |
| `ft_p_up`, `ft_p_down` | fine-tuned effect model `~/freight_models/effect`, softmax over [up, down, none] | scripts/finetune_headlines.py |
| `ft_effect` label | argmax of [up, down, none] | same |
| `ft_p_relevant` | fine-tuned relevance model `~/freight_models/relevance`, softmax[:, 1] | same |
| `rel` | 1 if `ft_p_relevant > 0.5` else 0 | scripts/build_daily.py |

## Step 2: window features (the 7 calendar days up to and including day t)
Over the N headlines in the window (N_rel = sum of `rel`). Mirror of `news_features()` in
scripts/build_daily.py; a ratio with an empty denominator is 0.

| Feature | Formula |
|---|---|
| `n_news` | N |
| `finbert_sent` | sum(sentiment) / N |
| `kw_disrupt_count` | sum(is_disruption) (a count, not a share) |
| `n_relevant` | N_rel |
| `finbert_sent_rel` | sum(sentiment * rel) / N_rel |
| `ft_effect` | sum((ft_p_up - ft_p_down) * rel) / N_rel |
| `ft_up_share` | sum((label == "up") * rel) / N_rel |
| `ft_down_share` | sum((label == "down") * rel) / N_rel |
| `<feature>_l5` | the same feature 5 trading days earlier (the GUI can't compute this from typed headlines: keep `latest_row` values, or set them equal to the current-window values, and say which in the UI) |

Counts depend on how many headlines are in the window: a real week has
{int(tr['n_news'].quantile(0.1))}-{int(tr['n_news'].quantile(0.9))} headlines (train p10-p90,
median {int(tr['n_news'].median())}). If the user types only a few headlines, the count features
(`n_news`, `n_relevant`, `kw_disrupt_count`) will be far below anything the model saw. Safer:
compute only the averages/shares from the typed headlines and keep counts from `latest_row`
(or scale `kw_disrupt_count` as share * latest `n_news`).

## Step 3: non-news features
All other features (BDI history, market, calendar) come from `latest_row` (the last test day,
{te.index[-1]:%Y-%m-%d}) unless the user overrides them (e.g. a `brent_chg5` slider; values are
fractions, 0.10 = +10%). `train_quantiles` gives p10/p50/p90 for slider ranges.

## Honest caveat to show in the GUI
Test RMSE of ret_t5: model {gui_test['rmse_ret']:.4f} vs naive (no change) {naive_rmse:.4f};
directional accuracy {gui_test['dir_acc']:.1%}. See notes/model-results.md.
"""
(MODELS / "gui_contract_xgb_old.md").write_text(contract)  # old XGBoost GUI notes; app uses models/gui_contract.md (train_gui_model.py)

# Everything the summary note needs
summary = {
    "verdict": verdict, "ridge_pass": bool(passes), "best_q1": best_q1, "best_q1_news": best_q1_news,
    "best_family": best_family, "best_gui": best_gui, "best_q3": best_q3, "best_q4": best_q4,
    "best_tree": best_tree, "r2_train_q2": ols_hac.rsquared,
}
(RESULTS / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
q1_tab.to_csv(RESULTS / "q1_table.csv", float_format="%.5g")
q3_tab.to_csv(RESULTS / "q3_table.csv", float_format="%.5g")
q4_tab.to_csv(RESULTS / "q4_table.csv", float_format="%.5g")
q5_out.to_csv(RESULTS / "q5_scenarios.csv", float_format="%.5g")
q5_changed.to_csv(RESULTS / "q5_scenario_inputs.csv", float_format="%.5g")
coefs.iloc[::-1].to_csv(RESULTS / "q2_coefficients.csv", float_format="%.5g")
pimp.to_csv(RESULTS / "q2_permutation_importance.csv", header=["rmse_increase"], float_format="%.5g")
print("\nsaved results/ and models/")
