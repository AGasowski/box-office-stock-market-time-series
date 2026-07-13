# run from repo root, writes into data/

import yfinance as yf
import pandas as pd
import os

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TICKERS = {
    "DIS":   ("Walt Disney Company",  "2000-01-03", "2021-01-04"),
    "CMCSA": ("Comcast/Universal",    "2000-01-03", "2021-01-04"),
    "SONY":  ("Sony Group",           "2000-01-03", "2021-01-04"),
    "NWSA":  ("News Corp/Fox",        "2013-06-17", "2021-01-04"),
}

series = {}

for ticker, (label, start, end) in TICKERS.items():
    print(f"downloading {ticker} ({label})")
    raw = yf.Ticker(ticker).history(
        start=start,
        end=end,
        interval="1wk",
        auto_adjust=True,
    )
    close = raw["Close"].dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.name = ticker

    out_path = os.path.join(OUTPUT_DIR, f"{ticker}_weekly.csv")
    close.to_csv(out_path, header=True)

    series[ticker] = close
    print(f"  {len(close)} obs, {close.index[0].date()} - {close.index[-1].date()}, saved {out_path}")

# outer join so NWSA is NaN before it starts trading (2013)
combined = pd.concat(series.values(), axis=1, join="outer")
combined.to_csv(os.path.join(OUTPUT_DIR, "all_weekly.csv"))
print("saved", f"{OUTPUT_DIR}/all_weekly.csv")
print(combined.tail())
