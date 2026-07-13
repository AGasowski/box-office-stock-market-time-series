# src/07_varx_estimation.py only reports the best lag per (cause, effect)
# pair. dump the full 9x8 grid (every lag 1..8, not just the minimum) so
# the whole thing is checkable, not just the cherry-picked minimum.

import os
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

os.makedirs("results", exist_ok=True)

MAXLAG = 8

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]
bo = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].loc[dpx.index]
data = dpx.join(bo).dropna()

BO_COLS = ["BO_DIS", "BO_CMCSA", "BO_SONY"]
PX_COLS = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

grid_rows = []
best_lag_check = []

for bo_col in BO_COLS:
    for px_col in PX_COLS:
        test_data = data[[px_col, bo_col]].dropna()
        gc_res = grangercausalitytests(test_data, maxlag=MAXLAG, verbose=False)

        pvals_by_lag = {}
        for lag in range(1, MAXLAG + 1):
            f_stat, p_val, _, _ = gc_res[lag][0]["ssr_ftest"]
            grid_rows.append({"cause": bo_col, "effect": px_col, "lag": lag,
                               "F_statistic": round(f_stat, 6), "p_value": round(p_val, 6)})
            pvals_by_lag[lag] = p_val

        best_lag = min(pvals_by_lag, key=pvals_by_lag.get)
        best_lag_check.append({"cause": bo_col, "effect": px_col,
                                "best_lag": best_lag, "best_p": round(pvals_by_lag[best_lag], 4)})

        line = "  ".join(f"lag{lag}={pvals_by_lag[lag]:.4f}{'*' if lag == best_lag else ''}"
                          for lag in range(1, MAXLAG + 1))
        print(f"{bo_col} -> {px_col}: {line}")

grid_df = pd.DataFrame(grid_rows)
grid_df.to_csv("results/granger_full_lag_grid.csv", index=False)
print(f"\n{len(grid_df)} rows saved (9 pairs x {MAXLAG} lags)")

check_df = pd.DataFrame(best_lag_check)
reference_path = "results/granger_p8.csv"
if os.path.exists(reference_path):
    ref_df = pd.read_csv(reference_path)[["cause", "effect", "best_lag", "best_p"]]
    merged = check_df.merge(ref_df, on=["cause", "effect"], suffixes=("_grid", "_table7"))
    merged["match"] = (merged["best_lag_grid"] == merged["best_lag_table7"]) & \
                       ((merged["best_p_grid"] - merged["best_p_table7"]).abs() < 1e-6)
    print(merged.to_string(index=False))
    if merged["match"].all():
        print("all 9 pairs match the main results table exactly - grid is a "
              "faithful expansion, nothing cherry-picked")
    else:
        print(f"{(~merged['match']).sum()} pair(s) don't match - check before publishing")
else:
    print(f"{reference_path} not found, skipping cross-check")

sony_dis = check_df[(check_df["cause"] == "BO_SONY") & (check_df["effect"] == "dPX_DIS")]
if len(sony_dis) > 0:
    row = sony_dis.iloc[0]
    print(f"\nsanity check BO_SONY -> dPX_DIS: lag={row['best_lag']} p={row['best_p']:.4f} "
          f"(expected lag=3, p~0.025)")
