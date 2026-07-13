# Box office and studio stock returns

Code for a project studying whether weekly box office revenue for Disney,
Comcast/Universal, and Sony helps predict their stock returns. Final model
is a VAR(8)-X on log-returns with box office (log level) as exogenous
regressors; see `report/report.pdf` for the write-up.

Run from the project root, in order:

```bash
python src/02_preprocessing.py
python src/03_unit_root_tests.py
python src/04_distributions.py
python src/05_var_lag_selection.py
python src/06_johansen_cointegration.py
python src/07_varx_estimation.py
python src/08_forecast_evaluation.py

python robustness/01_portmanteau_extended.py
python robustness/02_zero_handling_granger.py
python robustness/03_cholesky_ordering.py
python robustness/04_johansen_deterministic_term.py
python robustness/05_lagged_box_office_timing.py
python robustness/06_granger_full_lag_grid.py
```

`src/01_download_data.py` pulls fresh price data from Yahoo Finance and
isn't needed to reproduce the results, `data/` already has its output.
Needs `pandas`, `numpy`, `scipy`, `matplotlib`, `statsmodels`, `arch`.
