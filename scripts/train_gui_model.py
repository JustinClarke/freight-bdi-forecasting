"""
Trains the GUI's model: Ridge regression (StandardScaler + Ridge) on BDI history + ONE news
feature, ft_up_share (share of this week's relevant headlines the fine-tuned model calls "up").

Why so small? It is easy to explain: an "up" headline raises the share and the forecast, a
"down" headline lowers it, an irrelevant headline does not count. It also scores as well as
the bigger models on test (table printed below). A linear model moves smoothly, and each
feature's push on the forecast is simply coefficient x standardised change.

Input:  data/daily.csv, models/gui_bundle.joblib (old 30-feature "gui" set + its XGBoost)
Output: models/gui_ridge.joblib  (model, features, latest_row, latest_date, test_metrics,
        compare = test metrics of naive / base-only Ridge / this model / old gui Ridge and
        XGBoost, alpha, std_coefs = per-feature standardised coefficients)

Usage:
    OMP_NUM_THREADS=4 ~/.venvs/freight/bin/python scripts/train_gui_model.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parent.parent
# Same Ridge setup as scripts/train_models.py: StandardScaler + Ridge, this alpha grid,
# GridSearchCV on RMSE with TimeSeriesSplit(5, gap=5) inside train only
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
BASE = ["bdi", "bdi_ret1", "bdi_ret5", "bdi_ret20", "bdi_vol20", "cape_ret5", "pmx_ret5", "smx_ret5"]
FEATURES = BASE + ["ft_up_share"]
THIS = "Ridge base + ft_up_share (this app)"

xgb_bundle = joblib.load(PROJECT / "models" / "gui_bundle.joblib")
OLD_GUI = xgb_bundle["features"]

df = pd.read_csv(PROJECT / "data" / "daily.csv", parse_dates=["date"]).set_index("date")
df = df.iloc[5:]                                 # as train_models.py: first 5 rows have NaN lags
assert df[OLD_GUI].notna().all().all()
tr, te = df[df["split"] == "train"], df[df["split"] == "test"]


def metrics(pred_ret):
    """RMSE of the 5-day % change and of the BDI level, and % of days with the right direction."""
    y = te["ret_t5"].values
    return {"rmse_ret": mean_squared_error(y, pred_ret) ** 0.5,
            "rmse_level": mean_squared_error(te["bdi_t5"], te["bdi"] * (1 + pred_ret)) ** 0.5,
            "dir_acc": float(np.mean(np.sign(pred_ret) == np.sign(y))) if np.any(pred_ret != 0)
            else float(np.mean(y > 0))}          # naive: no direction, scored as "always up"


def fit_ridge(cols):
    """Alpha picked with 5 time-ordered folds inside TRAIN (5-row gap: targets don't overlap)."""
    search = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
                          {"model__alpha": ALPHAS}, cv=TimeSeriesSplit(n_splits=5, gap=5),
                          scoring="neg_root_mean_squared_error").fit(tr[cols], tr["ret_t5"])
    return search.best_estimator_, search.best_params_["model__alpha"]


model, alpha = fit_ridge(FEATURES)
compare = {
    "naive (no change)": metrics(np.zeros(len(te))),
    "Ridge base (BDI history only)": metrics(fit_ridge(BASE)[0].predict(te[BASE])),
    THIS: metrics(model.predict(te[FEATURES])),
    "Ridge old gui (30 features)": metrics(fit_ridge(OLD_GUI)[0].predict(te[OLD_GUI])),
    "XGBoost old gui (30 features)": metrics(xgb_bundle["model"].predict(te[OLD_GUI])),
}
# Standardised coefficient = change in predicted ret_t5 for a 1-standard-deviation move
std_coefs = dict(zip(FEATURES, model.named_steps["model"].coef_.astype(float)))

print(f"train {len(tr)} rows, test {len(te)} rows; alpha (train CV) = {alpha}")
print(f"{'model':38s} {'RMSE %chg':>10s} {'RMSE level':>11s} {'direction':>10s}")
for name, m in compare.items():
    print(f"{name:38s} {m['rmse_ret']:10.4f} {m['rmse_level']:11.1f} {m['dir_acc']:10.1%}")
print("\nstandardised coefficients:")
for f, c in std_coefs.items():
    print(f"  {f:12s} {c:+.5f}")

joblib.dump({
    "model": model,
    "features": FEATURES,
    "latest_row": {k: float(v) for k, v in te[FEATURES].iloc[-1].items()},
    "latest_date": f"{te.index[-1]:%Y-%m-%d}",
    "test_metrics": compare[THIS],
    "compare": compare,
    "alpha": float(alpha),
    "std_coefs": std_coefs,
}, PROJECT / "models" / "gui_ridge.joblib")
print("\nsaved -> models/gui_ridge.joblib")
