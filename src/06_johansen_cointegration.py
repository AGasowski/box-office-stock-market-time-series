# Johansen cointegration test on log stock prices, k_ar_diff=7 (p=8 - 1)

import pandas as pd
import numpy as np
import os
from statsmodels.tsa.vector_ar.vecm import coint_johansen

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
px = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]].dropna()
print(f"{px.shape[0]} obs, {px.index[0].date()} to {px.index[-1].date()}")

result = coint_johansen(px, det_order=0, k_ar_diff=7)
eigenvalues = result.eig
print("eigenvalues:", np.sort(eigenvalues)[::-1].round(6))

CV_IDX = 1  # 95%
n = px.shape[1]

trace_rows = []
for r in range(n):
    stat = result.lr1[r]
    cv90, cv95, cv99 = result.cvt[r, 0], result.cvt[r, 1], result.cvt[r, 2]
    reject = "Yes" if stat > cv95 else "No"
    trace_rows.append({"H0": f"r <= {r}", "Statistic": round(stat, 4),
                        "CV 90%": round(cv90, 4), "CV 95%": round(cv95, 4),
                        "CV 99%": round(cv99, 4), "Reject 5%?": reject})
trace_df = pd.DataFrame(trace_rows)
print("\ntrace test:")
print(trace_df.to_string(index=False))

maxeig_rows = []
for r in range(n):
    stat = result.lr2[r]
    cv90, cv95, cv99 = result.cvm[r, 0], result.cvm[r, 1], result.cvm[r, 2]
    reject = "Yes" if stat > cv95 else "No"
    maxeig_rows.append({"H0": f"r = {r}", "Statistic": round(stat, 4),
                         "CV 90%": round(cv90, 4), "CV 95%": round(cv95, 4),
                         "CV 99%": round(cv99, 4), "Reject 5%?": reject,
                         "eigenvalue": round(np.sort(eigenvalues)[::-1][r], 6)})
maxeig_df = pd.DataFrame(maxeig_rows)
print("\nmax eigenvalue test:")
print(maxeig_df.to_string(index=False))

trace_df["test"]  = "Trace"
maxeig_df["test"] = "Max Eigenvalue"
combined = pd.concat([trace_df, maxeig_df], ignore_index=True)
combined.to_csv("results/johansen_p8_results.csv", index=False)

beta = result.evec
beta_df = pd.DataFrame(beta, index=px.columns, columns=[f"CV{i+1}" for i in range(n)])
print("\ncointegrating vectors:")
print(beta_df.round(6).to_string())

r_trace = sum(result.lr1[r] > result.cvt[r, CV_IDX] for r in range(n))
r_maxeig = sum(result.lr2[r] > result.cvm[r, CV_IDX] for r in range(n))
r_final = r_trace if r_trace == r_maxeig else min(r_trace, r_maxeig)
print(f"\ntrace -> r={r_trace}, max eigenvalue -> r={r_maxeig}, "
      f"{'agree' if r_trace == r_maxeig else 'disagree, using conservative min'}: r={r_final}")

# same test at the old p=6 lag, for comparison
result6 = coint_johansen(px, det_order=0, k_ar_diff=5)
r_trace6 = sum(result6.lr1[r] > result6.cvt[r, CV_IDX] for r in range(n))
r_maxeig6 = sum(result6.lr2[r] > result6.cvm[r, CV_IDX] for r in range(n))
r_final6 = r_trace6 if r_trace6 == r_maxeig6 else min(r_trace6, r_maxeig6)
print(f"p=6 (k_ar_diff=5): r={r_final6}   p=8 (k_ar_diff=7): r={r_final}")

if r_final == r_final6:
    print(f"conclusion unchanged between p=6 and p=8 (r={r_final})")
else:
    print(f"conclusion changes: r went from {r_final6} (p=6) to {r_final} (p=8)")

interpretations = {
    0: "no cointegration - use VAR in first differences",
    1: "one cointegrating relationship",
    2: "two cointegrating relationships",
    3: "full rank - contradicts the unit root results",
}
print("interpretation:", interpretations.get(r_final, "unknown"))
print(f"\nfinal: r={r_final}, p=8 (used as input for src/07_varx_estimation.py)")
