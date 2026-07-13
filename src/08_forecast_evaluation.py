# out-of-sample h=1 forecast comparison: naive(0), AR(8) per series, VAR(8),
# VAR(8)-X. Expanding window, refit at every step, 80/20 train/test split.
#
# same p=8 for AR/VAR/VAR-X so it's an apples-to-apples comparison (not
# re-tuning lag order per model).
#
# caveat: VAR-X forecasts use next week's actual box office as a known
# exogenous input (release calendars are usually known in advance, but this
# is still optimistic relative to also having to forecast BO itself).

import os
import time
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.ar_model import AutoReg

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

LAGS = 8

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

bo = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].loc[dpx.index]

data  = dpx.join(bo).dropna()
endog = data[["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]]
exog  = data[["BO_DIS",  "BO_CMCSA",  "BO_SONY"]]

SERIES = endog.columns.tolist()
n = len(endog)
train_size = int(0.8 * n)
test_size  = n - train_size

print(f"{n} obs -> {train_size} train / {test_size} test, expanding window, h=1")

MODEL_NAMES = ["Naive (0)", "AR(8)", "VAR(8)", "VAR(8)-X"]
forecasts = {name: np.zeros((test_size, 3)) for name in MODEL_NAMES}
actuals   = np.zeros((test_size, 3))
endog_vals = endog.values
exog_vals  = exog.values

t0 = time.time()
for i, t in enumerate(range(train_size, n)):
    y_train = endog.iloc[:t]
    x_train = exog.iloc[:t]
    actuals[i] = endog_vals[t]

    forecasts["Naive (0)"][i] = 0.0

    ar_fc = np.zeros(3)
    for j, col in enumerate(SERIES):
        ar_res = AutoReg(y_train[col], lags=LAGS, trend="c").fit()
        ar_fc[j] = ar_res.forecast(steps=1).iloc[0]
    forecasts["AR(8)"][i] = ar_fc

    var_res = VAR(y_train).fit(LAGS)
    forecasts["VAR(8)"][i] = var_res.forecast(y_train.values[-LAGS:], steps=1)[0]

    varx_res = VAR(y_train, exog=x_train).fit(LAGS)
    exog_future = exog_vals[t:t + 1]
    forecasts["VAR(8)-X"][i] = varx_res.forecast(
        y_train.values[-LAGS:], steps=1, exog_future=exog_future
    )[0]

    if (i + 1) % 50 == 0 or (i + 1) == test_size:
        elapsed = time.time() - t0
        print(f"  {i + 1}/{test_size} ({elapsed:.1f}s)")

print(f"done in {time.time() - t0:.1f}s")

summary_rows = []
for name in MODEL_NAMES:
    errors = actuals - forecasts[name]
    rmse_per_series = np.sqrt(np.mean(errors ** 2, axis=0))
    mae_per_series  = np.mean(np.abs(errors), axis=0)
    for j, col in enumerate(SERIES):
        summary_rows.append({"model": name, "series": col,
                              "RMSE": round(rmse_per_series[j], 6), "MAE": round(mae_per_series[j], 6)})
    summary_rows.append({"model": name, "series": "AVERAGE",
                          "RMSE": round(rmse_per_series.mean(), 6), "MAE": round(mae_per_series.mean(), 6)})

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv("results/forecast_evaluation.csv", index=False)

pivot_rmse = summary_df.pivot(index="series", columns="model", values="RMSE")[MODEL_NAMES]
print("\nRMSE:\n", pivot_rmse.to_string())

for target in SERIES + ["AVERAGE"]:
    sub = summary_df[summary_df["series"] == target]
    best = sub.loc[sub["RMSE"].idxmin()]
    print(f"best for {target}: {best['model']} (RMSE={best['RMSE']:.6f})")

avg_row = summary_df[summary_df["series"] == "AVERAGE"].set_index("model")
naive_rmse = avg_row.loc["Naive (0)", "RMSE"]
ar_rmse    = avg_row.loc["AR(8)", "RMSE"]
var_rmse   = avg_row.loc["VAR(8)", "RMSE"]
varx_rmse  = avg_row.loc["VAR(8)-X", "RMSE"]

varx_vs_naive = (naive_rmse - varx_rmse) / naive_rmse * 100
varx_vs_var   = (var_rmse - varx_rmse) / var_rmse * 100
varx_vs_ar    = (ar_rmse - varx_rmse) / ar_rmse * 100

print(f"\nVAR(8)-X RMSE vs naive: {varx_vs_naive:+.2f}%, vs AR(8): {varx_vs_ar:+.2f}%, "
      f"vs VAR(8) no-BO: {varx_vs_var:+.2f}%")

best_model_avg = avg_row["RMSE"].idxmin()
print("best model on average:", best_model_avg)

if best_model_avg == "Naive (0)":
    print("naive forecast=0 wins - consistent with the quasi-martingale return "
          "assumption. none of the richer models beat it out-of-sample, so the "
          "in-sample Granger significance doesn't translate into forecasting "
          "value at h=1.")
elif best_model_avg == "VAR(8)-X" and varx_vs_naive > 1 and varx_vs_var > 1:
    print("VAR(8)-X clearly beats naive and the BO-free VAR(8) here.")
else:
    print("no model dominates cleanly - box office doesn't show a robust "
          "out-of-sample forecasting edge even where Granger tests were significant.")
