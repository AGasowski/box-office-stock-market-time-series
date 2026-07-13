# descriptive visual inspection of the six series entering the model:
# log-level series, BO/PX pairs, correlation matrix, ACF, first differences.
# purely descriptive -- no dependency on any statistical test, hence
# sequenced between preprocessing (02) and the formal unit-root tests (03).
# run from repo root

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)

# --- series_log: log levels, BO on top, PX on bottom ---

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
df[["BO_DIS", "BO_CMCSA", "BO_SONY"]].plot(ax=axes[0])
axes[0].set_title("Weekly Box Office (log)")
axes[0].set_ylabel("log(USD)")
df[["PX_DIS", "PX_CMCSA", "PX_SONY"]].plot(ax=axes[1])
axes[1].set_title("Weekly Stock Prices (log)")
axes[1].set_ylabel("log(USD)")
plt.tight_layout()
plt.savefig("plots/series_log.pdf")
plt.close()

# --- pairs: BO vs PX dual-axis, one panel per studio ---

studios = ["DIS", "CMCSA", "SONY"]
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
for i, s in enumerate(studios):
    ax1 = axes[i]
    ax2 = ax1.twinx()
    ax1.plot(df.index, df[f"BO_{s}"], color="blue", alpha=0.7, label=f"BO_{s}")
    ax2.plot(df.index, df[f"PX_{s}"], color="red", alpha=0.7, label=f"PX_{s}")
    ax1.set_ylabel("BO (log)", color="blue")
    ax2.set_ylabel("PX (log)", color="red")
    axes[i].set_title(f"Box Office vs Stock Price ({s})")
plt.tight_layout()
plt.savefig("plots/pairs.pdf")
plt.close()

# --- correlation matrix (not shown in the report, values are cited in text) ---

print(df.corr().round(2))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("plots/correlation.pdf")
plt.close()

# --- ACF, all six series, lag 40 ---

fig, axes = plt.subplots(3, 2, figsize=(14, 10))
cols = ["BO_DIS", "PX_DIS", "BO_CMCSA", "PX_CMCSA", "BO_SONY", "PX_SONY"]
for i, col in enumerate(cols):
    plot_acf(df[col].dropna(), lags=40, ax=axes[i // 2][i % 2])
    axes[i // 2][i % 2].set_title(f"ACF ({col})")
plt.tight_layout()
plt.savefig("plots/acf.pdf")
plt.close()

# --- first differences, BO on top, PX on bottom ---

df_diff = df.diff().dropna()
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
df_diff[["BO_DIS", "BO_CMCSA", "BO_SONY"]].plot(ax=axes[0], alpha=0.7)
axes[0].axhline(y=0, color="black", linewidth=1.5, linestyle="--")
axes[0].set_title("First Differences: Box Office (log)")
df_diff[["PX_DIS", "PX_CMCSA", "PX_SONY"]].plot(ax=axes[1], alpha=0.7)
axes[1].axhline(y=0, color="black", linewidth=1.5, linestyle="--")
axes[1].set_title("First Differences: Stock Prices (log)")
plt.tight_layout()
plt.savefig("plots/diff.pdf")
plt.close()

print(df_diff.mean().round(4))
