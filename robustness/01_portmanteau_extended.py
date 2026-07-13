# checking p=1..12 Portmanteau test, not just where the sequential search
# from p_bic happened to stop -- want to see if p=6 was actually the best
# stopping point or if something else looks cleaner

import os
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VAR

os.makedirs("results", exist_ok=True)

MAXLAG     = 12
PORT_NLAGS = 20

df = pd.read_csv("data/data_main_log.csv", index_col=0, parse_dates=True)
px = df[["PX_DIS", "PX_CMCSA", "PX_SONY"]].dropna()
print(f"{px.shape[0]} obs, {px.index[0].date()} to {px.index[-1].date()}")

model = VAR(px)
sel   = model.select_order(maxlags=MAXLAG)
p_aic, p_bic, p_hq = sel.aic, sel.bic, sel.hqic
print(f"AIC->p={p_aic}, BIC->p={p_bic}, HQIC->p={p_hq}")

records = []
for p in range(1, MAXLAG + 1):
    res  = model.fit(p)
    port = res.test_whiteness(nlags=PORT_NLAGS)
    records.append({
        "p": p, "aic": round(res.aic, 4), "bic": round(res.bic, 4), "hqic": round(res.hqic, 4),
        "portmanteau_stat": round(port.test_statistic, 4),
        "portmanteau_pvalue": round(port.pvalue, 4),
        "reject_5pct": port.pvalue < 0.05,
        "stable": res.is_stable(),
    })

table_df = pd.DataFrame(records).set_index("p")
print(f"\n{'p':>3} {'AIC':>10} {'BIC':>10} {'Port.pval':>10}  decision")
for p, row in table_df.iterrows():
    decision = "reject" if row["reject_5pct"] else "ok"
    flag = " <-AIC" if p == p_aic else (" <-BIC" if p == p_bic else "")
    print(f"{p:>3} {row['aic']:>10.4f} {row['bic']:>10.4f} {row['portmanteau_pvalue']:>10.4f}  {decision}{flag}")

passing = table_df[~table_df["reject_5pct"]]
if len(passing) == 0:
    print("no p in 1..12 clears the Portmanteau test at 5%")
    best_p = None
else:
    best_p = passing["portmanteau_pvalue"].idxmax()
    print(f"\npassing: {passing.index.tolist()}, cleanest at p={best_p} "
          f"(p-value={passing.loc[best_p, 'portmanteau_pvalue']:.4f})")

table_df.reset_index().to_csv("results/portmanteau_extended.csv", index=False)

p6_row = table_df.loc[6]
print(f"\np=6: portmanteau p={p6_row['portmanteau_pvalue']:.4f} "
      f"({'ok' if not p6_row['reject_5pct'] else 'reject'}), AIC={p6_row['aic']:.4f}")


def aic_phrase(delta):
    if delta < 0:
        return f"improves AIC by {abs(delta):.4f}"
    if delta > 0:
        return f"costs {delta:.4f} in AIC"
    return "same AIC"


if best_p == 6:
    print("p=6 is also the cleanest Portmanteau diagnostic in 1-12, not just "
          "'first that passes' - no better trade-off available.")
elif best_p is not None and not p6_row["reject_5pct"]:
    port_p6   = p6_row["portmanteau_pvalue"]
    port_best = passing.loc[best_p, "portmanteau_pvalue"]
    aic_delta = table_df.loc[best_p, "aic"] - p6_row["aic"]
    print(f"p={best_p} has a much higher Portmanteau p-value ({port_best:.4f} vs "
          f"{port_p6:.4f}) and {aic_phrase(aic_delta)} vs p=6.")
    if port_best > port_p6 and aic_delta <= 0:
        print(f"-> p={best_p} dominates p=6 on both criteria, worth switching to.")
    else:
        print("-> mixed signal, p=6 still defensible on parsimony.")
elif best_p is not None:
    print(f"p=6 fails the Portmanteau test outright; p={best_p} is the best "
          f"diagnosed lag in 1..{MAXLAG} instead.")
else:
    print("nothing in 1..12 passes, p=6 included - genuine caveat for anything "
          "downstream that assumes white-noise residuals.")
