# is the DIS -> CMCSA / DIS -> SONY FEVD share just a Cholesky-ordering
# artifact? try 3 orderings + the order-invariant GFEVD (Pesaran & Shin 1998)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from statsmodels.tsa.vector_ar.var_model import VAR

os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)

LAGS     = 8
PERIODS  = 12
MAX_H    = 10
HORIZONS = [1, 4, 8, 10]

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]
bo  = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].loc[dpx.index]

data = dpx.join(bo).dropna()
exog = data[["BO_DIS", "BO_CMCSA", "BO_SONY"]]
print(f"{len(data)} obs, {data.index.min()} - {data.index.max()}")

BASE_LABELS  = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]
base_model   = VAR(data[BASE_LABELS], exog=exog)
base_results = base_model.fit(LAGS)
port = base_results.test_whiteness(nlags=20)
print(f"baseline VAR(8)-X: loglik={base_results.llf:.4f}, stable={base_results.is_stable()}, "
      f"portmanteau p={port.pvalue:.4f} (should match src/07_varx_estimation.py exactly)")

ORDERS = {
    "Order 1 (original): DIS, CMCSA, SONY": ("order1_dis_cmcsa_sony", ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]),
    "Order 2 (reverse): SONY, CMCSA, DIS":   ("order2_sony_cmcsa_dis", ["dPX_SONY", "dPX_CMCSA", "dPX_DIS"]),
    "Order 3: CMCSA, DIS, SONY":             ("order3_cmcsa_dis_sony", ["dPX_CMCSA", "dPX_DIS", "dPX_SONY"]),
}

fevd_by_order = {}
fevd_rows_all = []

for name, (key, cols) in ORDERS.items():
    print(f"\n{name}")
    endog_o   = data[cols]
    results_o = VAR(endog_o, exog=exog).fit(LAGS)
    print(f"  stable={results_o.is_stable()} (reordering doesn't change the "
          f"loglik/residuals, only the Cholesky factor)")

    irf_o = results_o.irf(periods=PERIODS)
    fig = irf_o.plot(orth=True, signif=0.1, figsize=(14, 10))
    fig.suptitle(f"Orthogonalized IRF: VAR({LAGS})-X, {name}\n(rows = response, columns = impulse)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"plots/robustness_irf_p8_{key}.png", dpi=150)
    plt.close()

    fevd_o   = results_o.fevd(MAX_H)
    fevd_arr = fevd_o.decomp
    fevd_by_order[name] = (cols, fevd_arr)

    fevd_rows = []
    for i, resp in enumerate(cols):
        for h in range(1, MAX_H + 1):
            row = {"ordering": name, "response": resp, "horizon": h}
            for j, shock in enumerate(cols):
                row[f"shock_{shock}"] = round(fevd_arr[i, h - 1, j], 4)
            fevd_rows.append(row)
    fevd_rows_all.extend(fevd_rows)
    fevd_df_o = pd.DataFrame(fevd_rows)
    print(fevd_df_o[fevd_df_o["horizon"].isin(HORIZONS)].to_string(index=False))

pd.DataFrame(fevd_rows_all).to_csv("results/robustness_fevd_by_order_p8.csv", index=False)

# GIRF / GFEVD - order invariant, computed once off the baseline fit
labels = BASE_LABELS
n = len(labels)
Sigma      = base_results.sigma_u.loc[labels, labels].values
sigma_diag = np.diag(Sigma)
Phi        = base_results.ma_rep(PERIODS)

girf = np.zeros((PERIODS + 1, n, n))
for h in range(PERIODS + 1):
    PhiSigma = Phi[h] @ Sigma
    for k in range(n):
        girf[h, :, k] = PhiSigma[:, k] / np.sqrt(sigma_diag[k])

print("\nGIRF, response of dPX_DIS at horizons", HORIZONS)
for h in HORIZONS:
    vals = "  ".join(f"{col}={girf[h, 0, j]:.4f}" for j, col in enumerate(labels))
    print(f"  h={h}: {vals}")

girf_rows = []
for i, resp in enumerate(labels):
    for h in range(PERIODS + 1):
        row = {"response": resp, "horizon": h}
        for j, shock in enumerate(labels):
            row[f"shock_{shock}"] = round(girf[h, i, j], 4)
        girf_rows.append(row)
pd.DataFrame(girf_rows).to_csv("results/robustness_girf_p8.csv", index=False)

fig, axes = plt.subplots(n, n, figsize=(14, 10), sharex=True)
for i, resp in enumerate(labels):
    for j, shock in enumerate(labels):
        ax = axes[i, j]
        ax.plot(range(PERIODS + 1), girf[:, i, j])
        ax.axhline(0, color="black", linewidth=0.6)
        if i == 0:
            ax.set_title(f"shock: {shock}", fontsize=9)
        if j == 0:
            ax.set_ylabel(f"resp: {resp}", fontsize=9)
fig.suptitle(f"Generalized IRF (Pesaran & Shin, 1998): VAR({LAGS})-X on Log-Returns\n(order-invariant)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/robustness_girf_p8.png", dpi=150)
plt.close()

num = np.zeros((n, n))
den = np.zeros(n)
gfevd_raw  = np.zeros((MAX_H, n, n))
gfevd_norm = np.zeros((MAX_H, n, n))
for H in range(1, MAX_H + 1):
    h_idx = H - 1
    Ph = Phi[h_idx]
    num += (Ph @ Sigma) ** 2
    den += np.einsum("ik,kl,il->i", Ph, Sigma, Ph)
    theta = (num / sigma_diag[np.newaxis, :]) / den[:, np.newaxis]
    gfevd_raw[h_idx]  = theta
    gfevd_norm[h_idx] = theta / theta.sum(axis=1, keepdims=True)

gfevd_rows = []
for i, resp in enumerate(labels):
    for h in range(1, MAX_H + 1):
        row = {"response": resp, "horizon": h}
        for j, shock in enumerate(labels):
            row[f"shock_{shock}_raw"]  = round(gfevd_raw[h - 1, i, j], 4)
            row[f"shock_{shock}_norm"] = round(gfevd_norm[h - 1, i, j], 4)
        gfevd_rows.append(row)
gfevd_df = pd.DataFrame(gfevd_rows)
gfevd_df.to_csv("results/robustness_gfevd_p8.csv", index=False)
norm_cols = ["response", "horizon"] + [f"shock_{c}_norm" for c in labels]
print("\nGFEVD (row-normalized):")
print(gfevd_df[gfevd_df["horizon"].isin(HORIZONS)][norm_cols].to_string(index=False))


def cholesky_share(name, response, shock, horizon):
    cols, fevd_arr = fevd_by_order[name]
    return fevd_arr[cols.index(response), horizon - 1, cols.index(shock)]


def gfevd_share(response, shock, horizon):
    return gfevd_norm[horizon - 1, labels.index(response), labels.index(shock)]


summary_rows = []
for name in ORDERS:
    summary_rows.append({
        "method": name,
        "cmcsa_share_h10": round(cholesky_share(name, "dPX_CMCSA", "dPX_DIS", MAX_H), 4),
        "sony_share_h10":  round(cholesky_share(name, "dPX_SONY",  "dPX_DIS", MAX_H), 4),
    })
summary_rows.append({
    "method": "Generalized (GFEVD, order-invariant)",
    "cmcsa_share_h10": round(gfevd_share("dPX_CMCSA", "dPX_DIS", MAX_H), 4),
    "sony_share_h10":  round(gfevd_share("dPX_SONY",  "dPX_DIS", MAX_H), 4),
})

summary_df = pd.DataFrame(summary_rows)
summary_df["cmcsa_pct"] = (summary_df["cmcsa_share_h10"] * 100).round(2)
summary_df["sony_pct"]  = (summary_df["sony_share_h10"]  * 100).round(2)
summary_df.to_csv("results/robustness_cholesky_ordering_p8.csv", index=False)

print(f"\n{'method':<40}{'CMCSA<-DIS':>12}{'SONY<-DIS':>12}")
for _, row in summary_df.iterrows():
    print(f"{row['method']:<40}{row['cmcsa_pct']:>11.2f}%{row['sony_pct']:>11.2f}%")

orig_key  = "Order 1 (original): DIS, CMCSA, SONY"
gfevd_key = "Generalized (GFEVD, order-invariant)"
cmcsa_vals = dict(zip(summary_df["method"], summary_df["cmcsa_share_h10"]))
sony_vals  = dict(zip(summary_df["method"], summary_df["sony_share_h10"]))


def assess(vals, label):
    lo, hi = min(vals.values()), max(vals.values())
    orig_v, gfevd_v = vals[orig_key], vals[gfevd_key]
    print(f"\n{label}: range [{lo*100:.2f}%, {hi*100:.2f}%], "
          f"original order {orig_v*100:.2f}%, GFEVD {gfevd_v*100:.2f}%")
    if gfevd_v > 0.05 and lo > 0.03 and (hi - lo) < 0.5 * hi:
        print("  -> robust: DIS shock share stays substantial across orderings + GFEVD")
        return "ROBUST"
    if gfevd_v < 0.4 * orig_v:
        print("  -> artifact-prone: share collapses under order-free GFEVD")
        return "ARTIFACT-PRONE"
    print("  -> mixed: sensitive to ordering but doesn't vanish under GFEVD")
    return "MIXED"


v_cmcsa = assess(cmcsa_vals, "CMCSA")
v_sony  = assess(sony_vals,  "SONY")

if v_cmcsa == "ROBUST" and v_sony == "ROBUST":
    print("\noverall: Disney's dominance is not primarily an ordering artifact.")
elif "ARTIFACT-PRONE" in (v_cmcsa, v_sony):
    print("\noverall: Disney's apparent dominance is largely ordering-driven, "
          "qualify the claim in the report.")
else:
    print("\noverall: mixed - directionally supported but not fully ordering-robust.")

p6_path = "results/robustness_cholesky_ordering.csv"
if os.path.exists(p6_path):
    p6_df = pd.read_csv(p6_path)
    p6_orig, p6_gfevd = p6_df[p6_df["method"] == orig_key].iloc[0], p6_df[p6_df["method"] == gfevd_key].iloc[0]
    p8_orig, p8_gfevd = summary_df[summary_df["method"] == orig_key].iloc[0], summary_df[summary_df["method"] == gfevd_key].iloc[0]
    print(f"\np=6 vs p=8, original order: CMCSA {p6_orig['cmcsa_pct']:.2f}% -> {p8_orig['cmcsa_pct']:.2f}%, "
          f"SONY {p6_orig['sony_pct']:.2f}% -> {p8_orig['sony_pct']:.2f}%")
    print(f"p=6 vs p=8, GFEVD: CMCSA {p6_gfevd['cmcsa_pct']:.2f}% -> {p8_gfevd['cmcsa_pct']:.2f}%, "
          f"SONY {p6_gfevd['sony_pct']:.2f}% -> {p8_gfevd['sony_pct']:.2f}%")
