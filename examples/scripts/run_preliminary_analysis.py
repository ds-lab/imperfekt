# %%
from pathlib import Path

import polars as pl

from imperfekt import datasets
from imperfekt.analysis.preliminary.preliminary import Preliminary

pl.Config.set_tbl_cols(25)
pl.Config.set_tbl_rows(24)
SAVE_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "preliminary"
RENDERER = None
SAVE_RESULTS = True

# Synthetic MAR data: 60 cases of unequal length
vitals_df = datasets.mar_df(n_cases=60, n_steps=(24, 72), seed=0)
cols = [c for c in vitals_df.columns if c not in ("id", "clock")]

# %%
prelim = Preliminary(df=vitals_df, save_path=SAVE_RESULTS_PATH, renderer=RENDERER, cols=cols)

prelim = prelim.describe_df(save_results=SAVE_RESULTS)
prelim = prelim.multivariate_normality(save_results=SAVE_RESULTS)
prelim = prelim.shapiro_wilk(save_results=SAVE_RESULTS)
prelim = prelim.autocorrelation(save_results=SAVE_RESULTS, lags=20)
prelim = prelim.correlation(save_results=SAVE_RESULTS, use="pairwise")

# %%
prelim.generate_html_report()
