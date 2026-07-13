# ADF / KPSS / PP unit root tests, level + first difference, for every
# series in data_main_log.csv. Run from repo root.
#
# level regression: constant + trend ('ct'); first diff: constant only ('c')

import os
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
COLUMNS = df.columns.tolist()

print(f"{len(df)} obs, {df.index[0].date()} to {df.index[-1].date()}, series: {COLUMNS}")


def run_adf(series, regression):
    stat, pval, nlags, _, cv, _ = adfuller(series.dropna(), maxlag=None,
                                            regression=regression, autolag="AIC")
    return {"stat": round(stat, 4), "pval": round(pval, 4), "nlags": int(nlags),
            "cv_1": round(cv["1%"], 4), "cv_5": round(cv["5%"], 4), "cv_10": round(cv["10%"], 4)}


def run_kpss(series, regression):
    # statsmodels only gives table-interpolated p-values, floored/capped at
    # 0.01 / 0.10 - flag it so it's clear in the output
    stat, pval, nlags, cv = kpss(series.dropna(), regression=regression, nlags="auto")
    flag = ""
    if pval <= 0.01:
        flag = "<= 0.01"
    elif pval >= 0.10:
        flag = ">= 0.10"
    return {"stat": round(stat, 4), "pval": round(pval, 4), "pval_flag": flag,
            "nlags": int(nlags), "cv_1": round(cv["1%"], 4), "cv_5": round(cv["5%"], 4),
            "cv_10": round(cv["10%"], 4)}


def run_pp(series, trend):
    pp = PhillipsPerron(series.dropna(), trend=trend)
    return {"stat": round(float(pp.stat), 4), "pval": round(float(pp.pvalue), 4)}


def conclude(adf_lv, adf_fd, kpss_lv, kpss_fd):
    """I(1) needs ADF-level non-stat + ADF-diff stat + KPSS-level rejects +
    KPSS-diff doesn't reject. I(0) needs ADF-level rejects + KPSS-level
    doesn't reject. Anything else is ambiguous."""
    adf_lv_ns  = adf_lv["pval"]  > 0.05
    adf_fd_s   = adf_fd["pval"]  < 0.05
    kpss_lv_ns = kpss_lv["pval"] <= 0.05
    kpss_fd_s  = kpss_fd["pval"] > 0.05

    if adf_lv_ns and adf_fd_s and kpss_lv_ns and kpss_fd_s:
        return "I(1)"
    if not adf_lv_ns and not kpss_lv_ns:
        return "I(0)"
    return "ambiguous"


def fmt_pval(r, key="pval"):
    flag = r.get("pval_flag", "")
    return f"{r[key]:.4f}{' (' + flag + ')' if flag else ''}"


records = []

for col in COLUMNS:
    series = df[col]
    diff   = series.diff().dropna()

    adf_lv  = run_adf(series, regression="ct")
    adf_fd  = run_adf(diff,   regression="c")
    kpss_lv = run_kpss(series, regression="ct")
    kpss_fd = run_kpss(diff,   regression="c")
    pp_lv   = run_pp(series,   trend="ct")
    pp_fd   = run_pp(diff,     trend="c")

    verdict = conclude(adf_lv, adf_fd, kpss_lv, kpss_fd)

    print(f"\n{col}")
    print(f"  ADF  level {adf_lv['stat']:>9.4f}  p={fmt_pval(adf_lv):<10} "
          f"diff {adf_fd['stat']:>9.4f}  p={fmt_pval(adf_fd)}")
    print(f"  KPSS level {kpss_lv['stat']:>9.4f}  p={fmt_pval(kpss_lv):<10} "
          f"diff {kpss_fd['stat']:>9.4f}  p={fmt_pval(kpss_fd)}")
    print(f"  PP   level {pp_lv['stat']:>9.4f}  p={pp_lv['pval']:<10.4f} "
          f"diff {pp_fd['stat']:>9.4f}  p={pp_fd['pval']:.4f}")
    print(f"  -> {verdict}")

    records.append({
        "series": col,
        "adf_lv_stat": adf_lv["stat"], "adf_lv_pval": adf_lv["pval"], "adf_lv_lags": adf_lv["nlags"],
        "adf_lv_cv1": adf_lv["cv_1"], "adf_lv_cv5": adf_lv["cv_5"], "adf_lv_cv10": adf_lv["cv_10"],
        "adf_fd_stat": adf_fd["stat"], "adf_fd_pval": adf_fd["pval"], "adf_fd_lags": adf_fd["nlags"],
        "kpss_lv_stat": kpss_lv["stat"], "kpss_lv_pval": kpss_lv["pval"],
        "kpss_lv_pval_flag": kpss_lv["pval_flag"], "kpss_lv_cv5": kpss_lv["cv_5"],
        "kpss_fd_stat": kpss_fd["stat"], "kpss_fd_pval": kpss_fd["pval"],
        "kpss_fd_pval_flag": kpss_fd["pval_flag"], "kpss_fd_cv5": kpss_fd["cv_5"],
        "pp_lv_stat": pp_lv["stat"], "pp_lv_pval": pp_lv["pval"],
        "pp_fd_stat": pp_fd["stat"], "pp_fd_pval": pp_fd["pval"],
        "conclusion": verdict,
    })

print(f"\n{'series':<12}{'ADF lv':>9}{'ADF fd':>9}{'KPSS lv':>9}{'KPSS fd':>9}{'PP lv':>9}  conclusion")
for r in records:
    kpss_lv_disp = "REJ" if r["kpss_lv_pval"] <= 0.05 else "ok"
    kpss_fd_disp = "REJ" if r["kpss_fd_pval"] <= 0.05 else "ok"
    print(f"{r['series']:<12}{r['adf_lv_pval']:>9.4f}{r['adf_fd_pval']:>9.4f}"
          f"{kpss_lv_disp:>9}{kpss_fd_disp:>9}{r['pp_lv_pval']:>9.4f}  {r['conclusion']}")

results_df = pd.DataFrame(records)
out_path = "results/unit_root_results.csv"
results_df.to_csv(out_path, index=False)
print("saved", out_path)
