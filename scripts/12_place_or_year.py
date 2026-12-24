"""Other site-years of a study: other years at the same place against other places of the study.

Predictions start from the mean response of the training studies.  For either kind of local record, all records that have
it are compared with and without it.
Output: results/check_place_year.csv
Run: python scripts/12_place_or_year.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import Panel, predict, study_folds  # noqa: E402
from _covariates import load  # noqa: E402
from _ladder import fit_prior  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MIN_N, MIN_S = 80, 8


def job(ind):
    d = load(False)
    d = d[(d.part == "dev") & (d.indicator == ind)].reset_index(drop=True)
    out = []
    for rep in range(3):
        for tr, te in study_folds(d.cluster.to_numpy(), 5, SEED + rep):
            a, b = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
            lo, hi = a.lnRR.quantile([0.01, 0.99])
            pte, _, theta, _ = fit_prior("mean", a, b, a.lnRR.clip(lo, hi).to_numpy(), SEED, [])
            y = b.lnRR.clip(lo, hi).to_numpy()
            P = Panel(b, y - pte)
            out.append(pd.DataFrame(dict(study=b.cluster, y=y, none=pte, **{k: pte + predict(P, theta, years=k)[0] for k in ("here", "away")})))
    R, rows, B = pd.concat(out), [], {}
    for k in ("here", "away"):
        q = R[R[k].notna()]
        if len(q) / 3 < MIN_N or q.study.nunique() < MIN_S:
            continue
        g, names = pd.factorize(q.study)
        W = np.random.default_rng(SEED).multinomial(len(names), np.full(len(names), 1 / len(names)), size=1000)
        s = lambda v: np.bincount(g, v, len(names))
        n, sy, syy = s(np.ones(len(q))), s(q.y), s(q.y ** 2)
        for m in ("none", k):
            sse = s((q.y - q[m]) ** 2)
            f = lambda w: 1 - w @ sse / (w @ syy - (w @ sy) ** 2 / (w @ n))
            B[(k, m)] = f(W)
            rows.append(dict(indicator=ind, records=k, tier=m, n=len(q) // 3, studies=len(names), R2=float(f(np.ones(len(names))))))
    return rows, {(ind, *key): v for key, v in B.items()}


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        o = list(ex.map(job, INDICATORS))
    T = pd.DataFrame([r for x in o for r in x[0]])
    T.to_csv(RES / "check_place_year.csv", index=False)
    print(T.pivot(index="indicator", columns=["records", "tier"], values="R2").round(2).to_string())
    B = {k: v for x in o for k, v in x[1].items()}
    S = []
    for (rec, tier), g in T.groupby(["records", "tier"]):
        b = np.median([B[(i, rec, tier)] for i in g.indicator], 0)
        S.append(dict(records=rec, tier=tier, indicators=len(g), median_R2=g.R2.median(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
    S = pd.DataFrame(S)
    S.to_csv(RES / "check_place_year_summary.csv", index=False)
    print(S.round(3).to_string())
