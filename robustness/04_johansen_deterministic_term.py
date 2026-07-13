# the log price series have a visible 20-year upward drift - does the
# Johansen test's deterministic-term choice (det_order) matter for the
# "no cointegration" conclusion? try all three options at k_ar_diff=7 (p=8)

import pandas as pd
import numpy as np
import os
from statsmodels.tsa.vector_ar.vecm import coint_johansen

os.makedirs("results", exist_ok=True)

K_AR_DIFF = 7
CV_IDX = 1  # 95%

DET_ORDERS = {
    -1: "no deterministic term",
    0:  "restricted constant (current spec)",
    1:  "unrestricted constant + restricted trend",
}

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
px = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]].dropna()
n = px.shape[1]
print(f"{px.shape[0]} obs, k_ar_diff={K_AR_DIFF}")

all_rows = []
rank_summary = []

for det_order, label in DET_ORDERS.items():
    print(f"\ndet_order={det_order} ({label})")
    result = coint_johansen(px, det_order=det_order, k_ar_diff=K_AR_DIFF)
    print("eigenvalues:", np.sort(result.eig)[::-1].round(6))

    trace_rows = []
    for r in range(n):
        stat = result.lr1[r]
        cv90, cv95, cv99 = result.cvt[r, 0], result.cvt[r, 1], result.cvt[r, 2]
        trace_rows.append({"det_order": det_order, "det_label": label, "test": "Trace",
                            "H0": f"r <= {r}", "Statistic": round(stat, 4),
                            "CV 90%": round(cv90, 4), "CV 95%": round(cv95, 4),
                            "CV 99%": round(cv99, 4), "Reject 5%?": "Yes" if stat > cv95 else "No"})
    print(pd.DataFrame(trace_rows).drop(columns=["det_order", "det_label"]).to_string(index=False))

    maxeig_rows = []
    for r in range(n):
        stat = result.lr2[r]
        cv90, cv95, cv99 = result.cvm[r, 0], result.cvm[r, 1], result.cvm[r, 2]
        maxeig_rows.append({"det_order": det_order, "det_label": label, "test": "Max Eigenvalue",
                             "H0": f"r = {r}", "Statistic": round(stat, 4),
                             "CV 90%": round(cv90, 4), "CV 95%": round(cv95, 4),
                             "CV 99%": round(cv99, 4), "Reject 5%?": "Yes" if stat > cv95 else "No"})
    print(pd.DataFrame(maxeig_rows).drop(columns=["det_order", "det_label"]).to_string(index=False))

    all_rows.extend(trace_rows)
    all_rows.extend(maxeig_rows)

    r_trace = sum(result.lr1[r] > result.cvt[r, CV_IDX] for r in range(n))
    r_maxeig = sum(result.lr2[r] > result.cvm[r, CV_IDX] for r in range(n))
    r_final = r_trace if r_trace == r_maxeig else min(r_trace, r_maxeig)
    print(f"r_trace={r_trace}, r_maxeig={r_maxeig} -> r={r_final}")

    rank_summary.append({"det_order": det_order, "det_label": label,
                          "r_trace": r_trace, "r_maxeig": r_maxeig, "r_final": r_final})

pd.DataFrame(all_rows).to_csv("results/johansen_det_order_robustness.csv", index=False)

rank_df = pd.DataFrame(rank_summary)
print("\n", rank_df.to_string(index=False))

ranks = rank_df["r_final"].tolist()
if len(set(ranks)) == 1:
    print(f"\nconclusion unchanged across all three det_order specs: r={ranks[0]}")
    if ranks[0] == 0:
        print("the price drift doesn't affect the no-cointegration finding at p=8")
else:
    print(f"\nconclusion differs: {dict(zip(rank_df['det_order'], rank_df['r_final']))}")
    print("det_order is not innocuous here - worth re-checking before finalizing")
