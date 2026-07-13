# the VAR-X uses contemporaneous box office b_t, same week as the return
# it's supposed to explain - timing is ambiguous (both measured over the
# same Mon-Sun window). refit with b_{t-1} instead, which strictly precedes
# the return, and see if the BO_SONY -> dPX_DIS result survives.

import os
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VAR

os.makedirs("results", exist_ok=True)

LAGS = 8

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

bo = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]]
bo_lag1 = bo.shift(1).loc[dpx.index]

data  = dpx.join(bo_lag1).dropna()
endog = data[["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]]
exog  = data[["BO_DIS",  "BO_CMCSA",  "BO_SONY"]]  # now b_{t-1}

print(f"endog {endog.shape}, exog(t-1) {exog.shape} - same sample size as the "
      f"contemporaneous model, the first dpx date already has a valid b_(t-1)")

model   = VAR(endog, exog=exog)
results = model.fit(LAGS)
print(results.summary())

port = results.test_whiteness(nlags=20)
stable = results.is_stable()
print(f"\nportmanteau p={port.pvalue:.4f}, stable={stable}")

params, pvalues, std_errs = results.params, results.pvalues, results.stderr
bo_rows = [r for r in params.index if r.startswith("BO_")]

lagged_records = []
for regressor in bo_rows:
    for eqn in params.columns:
        lagged_records.append({
            "equation": eqn, "regressor": regressor,
            "coef": round(params.loc[regressor, eqn], 6),
            "std_err": round(std_errs.loc[regressor, eqn], 6),
            "pvalue": round(pvalues.loc[regressor, eqn], 6),
            "significant_5pct": pvalues.loc[regressor, eqn] < 0.05,
        })

lagged_df = pd.DataFrame(lagged_records)
print(lagged_df.to_string(index=False))
lagged_df.to_csv("results/varx_lagged_bo_coefficients.csv", index=False)

contemp_path = "results/varx_full_coefficients.csv"
if os.path.exists(contemp_path):
    contemp_df = pd.read_csv(contemp_path)
    contemp_bo = contemp_df[contemp_df["type"] == "exogenous_BO"][
        ["equation", "regressor", "coef", "std_err", "pvalue"]
    ].rename(columns={"coef": "coef_contemp", "std_err": "se_contemp", "pvalue": "pvalue_contemp"})

    cmp_df = lagged_df.merge(contemp_bo, on=["equation", "regressor"], how="left") \
        .rename(columns={"coef": "coef_lag1", "std_err": "se_lag1", "pvalue": "pvalue_lag1"})

    print(f"\n{'eqn':<10}{'reg':<10}{'coef(t)':>10}{'p(t)':>9}{'coef(t-1)':>11}{'p(t-1)':>9}")
    for _, row in cmp_df.iterrows():
        print(f"{row['equation']:<10}{row['regressor']:<10}{row['coef_contemp']:>10.5f}"
              f"{row['pvalue_contemp']:>9.4f}{row['coef_lag1']:>11.5f}{row['pvalue_lag1']:>9.4f}")

    cmp_df.to_csv("results/varx_bo_timing_comparison.csv", index=False)

    focus = cmp_df[(cmp_df["equation"] == "dPX_DIS") & (cmp_df["regressor"] == "BO_SONY")]
    if len(focus) > 0:
        f = focus.iloc[0]
        print(f"\nBO_SONY -> dPX_DIS: contemporaneous p={f['pvalue_contemp']:.4f}, "
              f"lagged p={f['pvalue_lag1']:.4f}")
        if f["pvalue_lag1"] < 0.05:
            print("-> still significant with b_{t-1}, not a timing artifact")
        else:
            print("-> doesn't survive the b_t -> b_{t-1} swap, could be genuinely "
                  "contemporaneous rather than predictive")
else:
    print(f"\n{contemp_path} not found, run src/07_varx_estimation.py first for the comparison")

sig_lagged = lagged_df[lagged_df["significant_5pct"]]
print(f"\n{len(sig_lagged)}/{len(lagged_df)} BO(t-1) coefficients significant at 5%")
for _, row in sig_lagged.iterrows():
    print(f"  {row['regressor']} -> {row['equation']} (coef={row['coef']:.5f}, p={row['pvalue']:.4f})")
