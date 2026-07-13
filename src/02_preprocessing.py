# merges box office + stock price data, builds weekly panels, log-transforms
# run from repo root

import os
import numpy as np
import pandas as pd

attr  = pd.read_csv("data/Attributes_DataFrame.csv")
daily = pd.read_csv("data/Daily_DataFrame.csv", parse_dates=["Date"])

merged = daily.merge(attr, left_on="Movie_Title", right_on="Title", how="left")

print(f"daily rows: {len(daily):,}, after merge: {len(merged):,}, "
      f"missing attrs: {merged['Distributor'].isna().sum():,}")

DIST_MAP = {
    # DIS
    "Walt Disney Studios Motion Pictures": "DIS",
    "Miramax":                             "DIS",
    "Buena Vista Pictures":                "DIS",
    # CMCSA
    "Universal Pictures":                  "CMCSA",
    "Focus Features":                      "CMCSA",
    "DreamWorks Distribution":             "CMCSA",
    "DreamWorks":                          "CMCSA",
    # SONY
    "Sony Pictures Entertainment (SPE)":   "SONY",
    "Screen Gems":                         "SONY",
    "Sony Pictures Classics":              "SONY",
    "TriStar Pictures":                    "SONY",
    # NWSA
    "Twentieth Century Fox":               "NWSA",
    "Fox Searchlight Pictures":            "NWSA",
}

merged["Ticker"] = merged["Distributor"].map(DIST_MAP)

before = len(merged)
merged = merged.dropna(subset=["Ticker"])
print(f"kept {len(merged):,}/{before:,} rows after mapping to a ticker")
print(merged["Ticker"].value_counts().to_string())

# Monday-anchored weekly aggregation
merged["Week"] = merged["Date"].dt.to_period("W").dt.to_timestamp()

weekly_bo = (
    merged
    .groupby(["Week", "Ticker"])["Daily"]
    .sum()
    .unstack(level="Ticker")
    .rename(columns=lambda t: f"BO_{t}")
)

print(f"weekly box office shape {weekly_bo.shape}, "
      f"{weekly_bo.index.min().date()} to {weekly_bo.index.max().date()}")

px = pd.read_csv("data/all_weekly.csv", parse_dates=["Date"], index_col="Date")
# align to the same Monday-anchored index as weekly_bo
px.index = px.index.to_period("W").to_timestamp()
px.index.name = "Date"
px = px.rename(columns={t: f"PX_{t}" for t in ["DIS", "CMCSA", "SONY", "NWSA"]})


def build_panel(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Aligned panel of BO_<T>/PX_<T> columns. Weeks with no release get BO=0."""
    bo_cols = [f"BO_{t}" for t in tickers]
    px_cols = [f"PX_{t}" for t in tickers]

    px_sub = px.loc[start:end, px_cols].copy()

    bo_available = [c for c in bo_cols if c in weekly_bo.columns]
    bo_sub = weekly_bo[bo_available].reindex(px_sub.index, fill_value=0)
    for col in bo_cols:
        if col not in bo_sub.columns:
            bo_sub[col] = 0

    return pd.concat([bo_sub[bo_cols], px_sub[px_cols]], axis=1)


MAIN_TICKERS = ["DIS", "CMCSA", "SONY"]
FOX_TICKERS  = ["DIS", "CMCSA", "SONY", "NWSA"]

panel_main_raw = build_panel(MAIN_TICKERS, "2000-01-01", "2020-12-31")
panel_fox_raw  = build_panel(FOX_TICKERS,  "2013-06-01", "2020-12-31")

print(f"main panel {panel_main_raw.shape}, fox panel {panel_fox_raw.shape}")


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    BO: 0 revenue -> NaN -> log -> linear interpolation over no-release gaps,
    ffill/bfill for anything left at the edges. PX: log directly (always > 0).
    """
    df_log = df.copy()
    bo_cols = [c for c in df.columns if c.startswith("BO_")]
    px_cols = [c for c in df.columns if c.startswith("PX_")]

    df_log[bo_cols] = df_log[bo_cols].replace(0, np.nan)
    df_log[bo_cols] = np.log(df_log[bo_cols])
    df_log[bo_cols] = df_log[bo_cols].interpolate(method="linear").ffill().bfill()

    df_log[px_cols] = np.log(df_log[px_cols])
    return df_log


panel_main_log = log_transform(panel_main_raw)
panel_fox_log  = log_transform(panel_fox_raw)

zeros = (panel_main_raw[["BO_DIS", "BO_CMCSA", "BO_SONY"]] == 0).sum()
print("BO zeros before interpolation:", zeros.to_dict())

outputs = {
    "data/data_main_raw.csv": panel_main_raw,
    "data/data_main_log.csv": panel_main_log,
    "data/data_fox_raw.csv":  panel_fox_raw,
    "data/data_fox_log.csv":  panel_fox_log,
}

for path, df in outputs.items():
    df.to_csv(path)
    print(f"saved {path} ({df.shape[0]} x {df.shape[1]})")

for path, df in outputs.items():
    print(f"\n{path}: {df.shape[0]} rows, {df.index[0].date()} to {df.index[-1].date()}, "
          f"NaN per column: {df.isna().sum().to_dict()}")
