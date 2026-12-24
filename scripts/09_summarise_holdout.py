"""R2 of the random forest under four held-out units, with study bootstrap, and the average skill of 20 algorithms.

Outputs: results/holdout_metrics.csv, holdout_summary.csv, benchmark_summary.csv
Run: python scripts/09_summarise_holdout.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

UNITS = ["record", "control group", "site-year", "study"]


def metrics(R):
    M, B = [], {}
    for ind in INDICATORS:
        d = R[R.indicator == ind]
        g, names = pd.factorize(d.study[d.unit == "record"])
        W = np.random.default_rng(SEED).multinomial(len(names), np.full(len(names), 1 / len(names)), size=1000)
        for u in UNITS:
            s = d[d.unit == u]
            g = pd.Categorical(s.study, categories=names).codes
            S = np.stack([np.bincount(g, w, len(names)) for w in (np.ones(len(s)), s.y, s.y ** 2, (s.y - s.p) ** 2)], 1)
            f = lambda T: 1 - T[..., 3] / (T[..., 2] - T[..., 1] ** 2 / T[..., 0])
            b = f(W @ S)
            B[ind, u] = b
            M.append(dict(indicator=ind, unit=u, n=len(s) // s.rep.nunique(), R2=float(f(S.sum(0))), lo=np.quantile(b, .025), hi=np.quantile(b, .975),
                          MAE=float((s.y - s.p).abs().mean())))
    M = pd.DataFrame(M)
    S = []
    for u in UNITS:
        b = np.median(np.stack([B[i, u] for i in INDICATORS]), 0)
        v = M[M.unit == u].R2
        S.append(dict(unit=u, median_R2=v.median(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), min=v.min(), max=v.max()))
    return M, pd.DataFrame(S)


if __name__ == "__main__":
    M, S = metrics(pd.read_csv(RES / "holdout_rows_forest.csv.gz"))
    M.to_csv(RES / "holdout_metrics.csv", index=False)
    S.to_csv(RES / "holdout_summary.csv", index=False)
    print(M.pivot(index="indicator", columns="unit", values="R2").reindex(INDICATORS)[UNITS].round(2).to_string())
    print(S.round(2).to_string())
    f = RES / "holdout_benchmark.csv"
    if f.exists():
        b = pd.read_csv(f)
        A = b.groupby(["indicator", "unit"]).R2.agg(["mean", "median", "min", "max"]).reset_index()
        A.to_csv(RES / "benchmark_summary.csv", index=False)
        print(A.round(2).to_string())
