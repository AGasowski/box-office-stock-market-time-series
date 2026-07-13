# VAR on log stock prices (DIS/CMCSA/SONY), final lag order p=8.
#
# p=8 over p=6: better AIC and a much cleaner Portmanteau residual test
# (p-value ~0.31 vs ~0.06 at nlags=20, see robustness/01_portmanteau_extended.py).

import os
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.var_model import VAR

os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)

FINAL_P = 8

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
px = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]].dropna()
print(f"{px.shape[0]} obs, {px.index[0].date()} to {px.index[-1].date()}")

model   = VAR(px)
results = model.fit(FINAL_P)
print(results.summary())

port = results.test_whiteness(nlags=20)
print(f"\nPortmanteau (nlags=20): stat={port.test_statistic:.4f} p={port.pvalue:.4f} "
      f"({'ok' if port.pvalue > 0.05 else 'autocorrelation present'})")

norm = results.test_normality()
print(f"Normality (JB): stat={norm.test_statistic:.4f} p={norm.pvalue:.4f} "
      f"({'roughly normal' if norm.pvalue > 0.05 else 'non-normal'})")

stable = results.is_stable()
moduli = sorted(abs(e) for e in results.roots)
print(f"Stable: {stable} (root moduli range {moduli[0]:.4f}-{moduli[-1]:.4f}, "
      f"need all > 1)")

print(f"AIC={results.aic:.4f} BIC={results.bic:.4f} HQIC={results.hqic:.4f}")

resid = results.resid
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for i, col in enumerate(px.columns):
    axes[i].plot(resid.index, resid[col],
                 color=["steelblue", "darkorange", "seagreen"][i],
                 linewidth=0.7, alpha=0.85)
    axes[i].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[i].set_ylabel(col)
    axes[i].grid(alpha=0.3)
axes[0].set_title(f"VAR({FINAL_P}) Residuals")
plt.tight_layout()
plt.savefig("plots/var_residuals.pdf")
plt.close()

# quick side-by-side against the old p=6 spec
res6  = model.fit(6)
port6 = res6.test_whiteness(nlags=20)
norm6 = res6.test_normality()

comparison = pd.DataFrame([
    {"p": 6, "AIC": round(res6.aic, 4), "BIC": round(res6.bic, 4), "HQIC": round(res6.hqic, 4),
     "portmanteau_pvalue": round(port6.pvalue, 4), "normality_pvalue": round(norm6.pvalue, 4),
     "stable": res6.is_stable()},
    {"p": 8, "AIC": round(results.aic, 4), "BIC": round(results.bic, 4), "HQIC": round(results.hqic, 4),
     "portmanteau_pvalue": round(port.pvalue, 4), "normality_pvalue": round(norm.pvalue, 4),
     "stable": results.is_stable()},
])
print("\n", comparison.to_string(index=False))
comparison.to_csv("results/var_p8_diagnostics.csv", index=False)
