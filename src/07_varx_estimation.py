# VAR(8)-X: log-returns of DIS/CMCSA/SONY endogenous, box office (log level)
# exogenous. Granger causality, significant coefficients, IRF, FEVD.

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import grangercausalitytests

os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)

LAGS    = 8
PERIODS = 12
MAX_H   = 10
HORIZONS = [1, 4, 8, 10]

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

bo = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].loc[dpx.index]

data  = dpx.join(bo).dropna()
endog = data[["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]]
exog  = data[["BO_DIS",  "BO_CMCSA",  "BO_SONY"]]

print(f"endog {endog.shape}, exog {exog.shape}, {endog.index.min()} - {endog.index.max()}")

model   = VAR(endog, exog=exog)
results = model.fit(LAGS)
print(results.summary())

port = results.test_whiteness(nlags=20)
stable = results.is_stable()
print(f"\nPortmanteau p={port.pvalue:.4f} ({'no autocorrelation detected' if port.pvalue > 0.05 else 'autocorrelation detected'}), stable={stable}")

# --- significant coefficients (p<0.05): BO regressors and own-lag terms ---

params  = results.params
pvalues = results.pvalues

exog_rows = [r for r in params.index if r.startswith("BO_")]
lag_rows  = [r for r in params.index if r.startswith("L")]


def significant_table(rows, label):
    recs = []
    for regressor in rows:
        for eqn in params.columns:
            coef = params.loc[regressor, eqn]
            pval = pvalues.loc[regressor, eqn]
            if pval < 0.05:
                recs.append({"equation": eqn, "regressor": regressor,
                             "coef": round(coef, 5), "pvalue": round(pval, 5)})
    tbl = pd.DataFrame(recs)
    print(f"\n{label}: {len(tbl)} significant at p<0.05")
    if len(tbl) > 0:
        print(tbl.sort_values(["equation", "pvalue"]).to_string(index=False))
    return tbl


sig_exog_df = significant_table(exog_rows, "BO regressors")
sig_lag_df  = significant_table(lag_rows,  "own-lag (L1..L8) regressors")

sig_all_df = pd.concat(
    [sig_exog_df.assign(group="exogenous_BO"), sig_lag_df.assign(group="own_lag")],
    ignore_index=True
)
sig_all_df.to_csv("results/varx_p8_significant_coefficients.csv", index=False)

# --- full coefficient table, all regressors x all equations ---

std_errs = results.stderr
full_rows = []
for regressor in lag_rows + exog_rows:
    for eqn in params.columns:
        full_rows.append({
            "equation":  eqn,
            "regressor": regressor,
            "type":      "exogenous_BO" if regressor.startswith("BO_") else "own_lag",
            "coef":      round(params.loc[regressor, eqn], 6),
            "std_err":   round(std_errs.loc[regressor, eqn], 6),
            "pvalue":    round(pvalues.loc[regressor, eqn], 6),
        })

full_coef_df = pd.DataFrame(full_rows)
print(f"\n{len(full_coef_df)} total coefficients (const excluded)")
full_coef_df.to_csv("results/varx_full_coefficients.csv", index=False)

# --- Granger causality, 9 BO -> dPX pairs, maxlag=8 ---

granger_rows = []
for bo_col in ["BO_DIS", "BO_CMCSA", "BO_SONY"]:
    for px_col in ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]:
        test_data = data[[px_col, bo_col]].dropna()
        gc_res    = grangercausalitytests(test_data, maxlag=LAGS, verbose=False)

        f_stat = gc_res[LAGS][0]["ssr_ftest"][0]
        p_val  = gc_res[LAGS][0]["ssr_ftest"][1]
        best_lag = min(gc_res, key=lambda k: gc_res[k][0]["ssr_ftest"][1])
        best_p   = gc_res[best_lag][0]["ssr_ftest"][1]
        reject = "Yes" if best_p < 0.05 else "No"

        print(f"{bo_col} -> {px_col}: F={f_stat:.4f} p={p_val:.4f} (lag {LAGS}), "
              f"best lag={best_lag} p={best_p:.4f}, reject={reject}")

        granger_rows.append({
            "cause": bo_col, "effect": px_col,
            f"F_lag{LAGS}": round(f_stat, 4), f"p_lag{LAGS}": round(p_val, 4),
            "best_lag": best_lag, "best_p": round(best_p, 4), "reject": reject
        })

granger_df = pd.DataFrame(granger_rows)

# multiple-testing corrections on the 9 best-lag p-values
m = len(granger_df)
bonf_alpha = 0.05 / m
granger_df["bonferroni_reject"] = granger_df["best_p"] < bonf_alpha

sorted_df = granger_df.sort_values("best_p").reset_index(drop=True)
q = 0.05
sorted_df["rank"] = np.arange(1, m + 1)
sorted_df["bh_threshold"] = sorted_df["rank"] / m * q
sorted_df["bh_below_threshold"] = sorted_df["best_p"] <= sorted_df["bh_threshold"]
k_max = sorted_df.loc[sorted_df["bh_below_threshold"], "rank"].max() if sorted_df["bh_below_threshold"].any() else 0
sorted_df["bh_reject"] = sorted_df["rank"] <= k_max

granger_df = granger_df.merge(sorted_df[["cause", "effect", "bh_reject"]], on=["cause", "effect"], how="left")
granger_df.to_csv("results/granger_p8.csv", index=False)

print(f"\nBonferroni threshold 0.05/{m}={bonf_alpha:.5f}, BH q=0.05: {k_max}/{m} rejected")
print(granger_df[["cause", "effect", "best_p", "reject", "bonferroni_reject", "bh_reject"]].to_string(index=False))

survivors_unc  = granger_df[granger_df["best_p"] < 0.05]
survivors_bonf = granger_df[granger_df["bonferroni_reject"]]
survivors_bh   = granger_df[granger_df["bh_reject"]]
print(f"significant: {len(survivors_unc)}/{m} uncorrected, {len(survivors_bonf)}/{m} Bonferroni, {len(survivors_bh)}/{m} BH")

# --- IRF ---

irf = results.irf(periods=PERIODS)
fig = irf.plot(orth=True, signif=0.1, figsize=(14, 10))
fig.suptitle(f"Orthogonalized IRF: VAR({LAGS})-X on Log-Returns\n"
             "(rows = response, columns = impulse)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/irf.pdf")
plt.close()

# --- FEVD, Cholesky order DIS/CMCSA/SONY ---

fevd     = results.fevd(MAX_H)
fevd_arr = fevd.decomp
labels   = endog.columns.tolist()

fevd_rows = []
for i, resp in enumerate(labels):
    for h in range(1, MAX_H + 1):
        row = {"response": resp, "horizon": h}
        for j, shock in enumerate(labels):
            row[f"shock_{shock}"] = round(fevd_arr[i, h - 1, j], 4)
        fevd_rows.append(row)

fevd_df = pd.DataFrame(fevd_rows)
fevd_df.to_csv("results/fevd_p8.csv", index=False)
print("\nFEVD at horizons", HORIZONS)
print(fevd_df[fevd_df["horizon"].isin(HORIZONS)].to_string(index=False))

fig = fevd.plot(figsize=(14, 6))
plt.suptitle(f"Forecast Error Variance Decomposition: VAR({LAGS})-X", fontsize=12)
plt.tight_layout()
plt.savefig("plots/fevd.pdf")
plt.close()

print(f"\nsummary: VAR({LAGS})-X, {len(endog)} obs, portmanteau p={port.pvalue:.4f}, stable={stable}")
if len(survivors_unc) > 0:
    print("significant BO -> PX pairs (uncorrected):")
    for _, row in survivors_unc.iterrows():
        print(f"  {row['cause']} -> {row['effect']} (lag={row['best_lag']}, p={row['best_p']:.4f})")
else:
    print("no significant BO -> PX pairs at 5% uncorrected")
