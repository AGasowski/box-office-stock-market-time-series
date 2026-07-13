# does the Granger causality result depend on how zero-revenue weeks are
# handled? default pipeline does log(BO) with 0 -> NaN -> linear
# interpolation. here: log(1+BO), keep the zeros, no interpolation.
#
# rebuilds the raw weekly panel from the film-level data itself (same fix as
# preprocessing.py: Week x Ticker combos absent from the groupby are real
# zero-revenue weeks, not missing data, so fillna(0) after the groupby).

import os
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

os.makedirs("results", exist_ok=True)

LAGS = 8

attr  = pd.read_csv("data/Attributes_DataFrame.csv")
daily = pd.read_csv("data/Daily_DataFrame.csv", parse_dates=["Date"])
merged = daily.merge(attr, left_on="Movie_Title", right_on="Title", how="left")

DIST_MAP = {
    "Walt Disney Studios Motion Pictures": "DIS",
    "Miramax":                             "DIS",
    "Buena Vista Pictures":                "DIS",
    "Universal Pictures":                  "CMCSA",
    "Focus Features":                      "CMCSA",
    "DreamWorks Distribution":             "CMCSA",
    "DreamWorks":                          "CMCSA",
    "Sony Pictures Entertainment (SPE)":   "SONY",
    "Screen Gems":                         "SONY",
    "Sony Pictures Classics":              "SONY",
    "TriStar Pictures":                    "SONY",
    "Twentieth Century Fox":               "NWSA",
    "Fox Searchlight Pictures":            "NWSA",
}

merged["Ticker"] = merged["Distributor"].map(DIST_MAP)
merged = merged.dropna(subset=["Ticker"])
merged["Week"] = merged["Date"].dt.to_period("W").dt.to_timestamp()

weekly_bo = (
    merged.groupby(["Week", "Ticker"])["Daily"].sum()
    .unstack(level="Ticker")
    .rename(columns=lambda t: f"BO_{t}")
    .fillna(0)
)

px = pd.read_csv("data/all_weekly.csv", parse_dates=["Date"], index_col="Date")
px.index = px.index.to_period("W").to_timestamp()
px.index.name = "Date"
px = px.rename(columns={t: f"PX_{t}" for t in ["DIS", "CMCSA", "SONY", "NWSA"]})

MAIN_TICKERS = ["DIS", "CMCSA", "SONY"]
bo_cols = ["BO_DIS", "BO_CMCSA", "BO_SONY"]
px_cols = ["PX_DIS", "PX_CMCSA", "PX_SONY"]


def build_panel(tickers, start, end):
    bcols = [f"BO_{t}" for t in tickers]
    pcols = [f"PX_{t}" for t in tickers]
    px_sub = px.loc[start:end, pcols].copy()
    bo_available = [c for c in bcols if c in weekly_bo.columns]
    bo_sub = weekly_bo[bo_available].reindex(px_sub.index, fill_value=0)
    for col in bcols:
        if col not in bo_sub.columns:
            bo_sub[col] = 0
    return pd.concat([bo_sub[bcols], px_sub[pcols]], axis=1)


panel_raw = build_panel(MAIN_TICKERS, "2000-01-01", "2020-12-31")
print(f"raw panel {panel_raw.shape}, NaN in BO cols: {panel_raw[bo_cols].isna().sum().to_dict()}")

panel_alt = panel_raw.copy()
panel_alt[bo_cols] = np.log1p(panel_alt[bo_cols])
panel_alt[px_cols] = np.log(panel_alt[px_cols])

df_orig = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
panel_alt = panel_alt.reindex(df_orig.index)
print(f"aligned to data_main_log.csv index: {panel_alt.index.equals(df_orig.index)}")

px_o  = df_orig[["PX_DIS", "PX_CMCSA", "PX_SONY"]]
dpx   = px_o.diff().dropna()
dpx.columns = ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]

bo_alt = panel_alt[bo_cols].loc[dpx.index]
data_alt = dpx.join(bo_alt).dropna()
print(f"data_alt shape {data_alt.shape} (should be 1095, same as the p=8 baseline)")

alt_records = []
for bo_col in bo_cols:
    for px_col in ["dPX_DIS", "dPX_CMCSA", "dPX_SONY"]:
        test_alt = data_alt[[px_col, bo_col]].dropna()
        gc_alt   = grangercausalitytests(test_alt, maxlag=LAGS, verbose=False)

        f_a = gc_alt[LAGS][0]["ssr_ftest"][0]
        p_a = gc_alt[LAGS][0]["ssr_ftest"][1]
        best_lag_a = min(gc_alt, key=lambda k: gc_alt[k][0]["ssr_ftest"][1])
        best_p_a   = gc_alt[best_lag_a][0]["ssr_ftest"][1]
        reject_a   = "Yes" if best_p_a < 0.05 else "No"

        print(f"{bo_col} -> {px_col}: best lag={best_lag_a} p={best_p_a:.4f} reject={reject_a}")

        alt_records.append({
            "cause": bo_col, "effect": px_col,
            f"F_lag{LAGS}_alt": round(f_a, 4), f"p_lag{LAGS}_alt": round(p_a, 4),
            "best_lag_alt": best_lag_a, "best_p_alt": round(best_p_a, 4),
            "reject_alt": reject_a,
        })

alt_df = pd.DataFrame(alt_records)

baseline_path = "results/granger_p8.csv"
if not os.path.exists(baseline_path):
    raise FileNotFoundError(f"{baseline_path} missing - run src/07_varx_estimation.py first")

baseline_df = pd.read_csv(baseline_path)
merged_df = baseline_df.merge(alt_df, on=["cause", "effect"])

print(f"\n{'cause':<10}{'effect':<12}{'lag base':>9}{'p base':>9}  {'lag alt':>8}{'p alt':>9}  flip?")
for _, row in merged_df.iterrows():
    reject_base = "Yes" if row["best_p"] < 0.05 else "No"
    flip = "YES" if reject_base != row["reject_alt"] else "no"
    print(f"{row['cause']:<10}{row['effect']:<12}{row['best_lag']:>9}{row['best_p']:>9.4f}  "
          f"{row['best_lag_alt']:>8}{row['best_p_alt']:>9.4f}  {flip}")

focus_pairs = [("BO_SONY", "dPX_DIS"), ("BO_CMCSA", "dPX_SONY"), ("BO_CMCSA", "dPX_DIS")]
for cause, effect in focus_pairs:
    row = merged_df[(merged_df["cause"] == cause) & (merged_df["effect"] == effect)]
    if len(row) == 0:
        continue
    row = row.iloc[0]
    reject_alt = row["reject_alt"] == "Yes"
    print(f"{cause} -> {effect}: p {row['best_p']:.4f} -> {row['best_p_alt']:.4f}, "
          f"lag {row['best_lag']} -> {row['best_lag_alt']}, "
          f"{'still significant' if reject_alt else 'no longer significant'}")

out_path = "results/robustness_zero_handling_p8_granger.csv"
merged_df.to_csv(out_path, index=False)

n_flipped = sum(
    ("Yes" if row["best_p"] < 0.05 else "No") != row["reject_alt"]
    for _, row in merged_df.iterrows()
)
print(f"\n{n_flipped}/9 pairs flip significance under log(1+x)/zeros-kept at p=8")
if n_flipped == 0:
    print("Granger results are robust to zero-handling.")
else:
    print("some sensitivity to zero-handling, consistent with the p=6 check - see", out_path)
