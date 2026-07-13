# histograms + KDE + normal overlay for the 6 series as they enter the
# VAR-X: dPX_* (returns, endogenous) and BO_* (log levels, exogenous)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

os.makedirs("results", exist_ok=True)
os.makedirs("plots",   exist_ok=True)

COLORS = ["steelblue", "darkorange", "seagreen"]

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

px  = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx = px.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

bo = df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].loc[dpx.index]

data  = dpx.join(bo).dropna()
endog = data[["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]]
exog  = data[["BO_DIS",  "BO_CMCSA",  "BO_SONY"]]

SERIES = {
    "dPX_DIS":   endog["dPX_DIS"],
    "dPX_CMCSA": endog["dPX_CMCSA"],
    "dPX_SONY":  endog["dPX_SONY"],
    "BO_DIS":    exog["BO_DIS"],
    "BO_CMCSA":  exog["BO_CMCSA"],
    "BO_SONY":   exog["BO_SONY"],
}

print(f"{endog.shape[0]} obs, {data.index.min()} to {data.index.max()}")

records = []
for name, s in SERIES.items():
    mean, std = s.mean(), s.std()
    skew = stats.skew(s)
    exkurt = stats.kurtosis(s, fisher=True)
    jb = stats.jarque_bera(s)
    normal = jb.pvalue > 0.05

    print(f"{name:<10} mean={mean:.5f} std={std:.5f} skew={skew:.3f} "
          f"exkurt={exkurt:.3f} JB p={jb.pvalue:.5f} ({'normal-ish' if normal else 'non-normal'})")

    records.append({
        "series": name, "mean": round(mean, 6), "std": round(std, 6),
        "skewness": round(skew, 4), "excess_kurtosis": round(exkurt, 4),
        "jarque_bera_stat": round(jb.statistic, 4), "jarque_bera_pvalue": round(jb.pvalue, 6),
    })

summary_df = pd.DataFrame(records)
summary_df.to_csv("results/distribution_summary.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
ROW_LABELS = [
    ("dPX_DIS",  "dPX_CMCSA", "dPX_SONY"),
    ("BO_DIS",   "BO_CMCSA",  "BO_SONY"),
]

for row, names in enumerate(ROW_LABELS):
    for col, name in enumerate(names):
        ax = axes[row, col]
        s = SERIES[name]
        color = COLORS[col]

        ax.hist(s, bins=40, density=True, color=color, alpha=0.35,
                edgecolor="white", linewidth=0.4, label="histogram")

        kde = stats.gaussian_kde(s)
        x_grid = np.linspace(s.min(), s.max(), 400)
        ax.plot(x_grid, kde(x_grid), color=color, linewidth=1.8, label="KDE")

        normal_pdf = stats.norm.pdf(x_grid, loc=s.mean(), scale=s.std())
        ax.plot(x_grid, normal_pdf, color="black", linewidth=1.2,
                linestyle="--", alpha=0.8, label="Normal(μ,σ)")

        ax.set_title(name, fontsize=11)
        ax.grid(alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(fontsize=8)

axes[0, 0].set_ylabel("Density\n(log-returns)")
axes[1, 0].set_ylabel("Density\n(log BO level)")
fig.suptitle("Distributional Summaries: VAR(6)-X Inputs\n"
             "Row 1 = endogenous log-returns ($\\Delta$PX) | "
             "Row 2 = exogenous log box-office levels (BO)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/distributions.pdf")
plt.close()

n_nonnormal = sum(1 for r in records if r["jarque_bera_pvalue"] <= 0.05)
print(f"\n{n_nonnormal}/{len(records)} series reject normality at 5% (JB).")
print("returns are leptokurtic as usual for financial data; BO levels pick up "
      "some skew from the release/no-release week pattern.")
