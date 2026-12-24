"""Do the main results depend on the practices included or on the handling of repeated entries?

no agroforestry / cover crops only : subsets of the first release (random forest prior and mean prior, one repeat)
repeats kept                       : repeated entries put back and duplicate studies kept apart
Outputs: results/sensitivity_rows.csv.gz, results/sensitivity.csv
Run: python scripts/10_sensitivity.py [--workers 3]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import r2, study_folds  # noqa: E402
from _covariates import CAT, FULL_NUM, load, one_hot  # noqa: E402
from _ladder import TIERS, model, split  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

USE = {k: TIERS[k] for k in ("prior", "years", "blocks", "arms")}


def subset(name):
    d = load()
    d = d[d.part == "dev"]
    if name == "no agroforestry":
        return d[d.Practice != "Agroforestry"]
    if name == "cover crops only":
        return d[d.Practice == "Cover crop"]
    if name == "repeats kept":
        a = load(file="effects_with_repeats.csv")
        return a[a.part == "dev"]
    return d


def job(a):
    name, ind = a
    d = subset(name)
    d = d[d.indicator == ind].reset_index(drop=True)
    d["row_id"] = np.arange(len(d))
    if len(d) < 100 or d.cluster.nunique() < 10:
        return None
    out = []
    for kind in ("mean", "forest"):
        R = pd.concat([split(kind, d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), SEED + f, FULL_NUM, USE, False)[0]
                       for f, (tr, te) in enumerate(study_folds(d.cluster.to_numpy(), 5, SEED))])
        for panel, need, tiers in (("every", [], ["prior"]), ("years", ["years"], ["prior", "years"]),
                                   ("pair", ["blocks", "arms"], ["prior", "blocks", "arms"])):
            r = R[R[[f"p_{t}" for t in need]].notna().all(axis=1)] if need else R
            if len(r) >= 80:
                out += [dict(data=name, indicator=ind, prior=kind, panel=panel, tier=t, n=len(r), R2=r2(r.y, r[f"p_{t}"])) for t in tiers]
    X = one_hot(d, FULL_NUM, CAT)[0]
    X = X.loc[:, X.nunique(dropna=False) > 1]
    for unit, c in (("record", "row_id"), ("study", "cluster")):
        p, y = np.zeros(len(d)), np.zeros(len(d))
        for tr, te in study_folds(d[c].to_numpy(), 5, SEED):
            lo, hi = d.lnRR.iloc[tr].quantile([0.01, 0.99])
            p[te], y[te] = model("forest", SEED).fit(X.iloc[tr], d.lnRR.iloc[tr].clip(lo, hi)).predict(X.iloc[te]), d.lnRR.iloc[te].clip(lo, hi)
        out.append(dict(data=name, indicator=ind, prior="forest alone", panel="holdout", tier=unit, n=len(d), R2=r2(y, p)))
    return out


if __name__ == "__main__":
    t0 = time.time()
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    jobs = [(n, i) for n in ("all", "no agroforestry", "cover crops only", "repeats kept") for i in INDICATORS]
    with ProcessPoolExecutor(nw) as ex:
        R = pd.DataFrame([r for o in ex.map(job, jobs) if o for r in o])
    R.to_csv(RES / "sensitivity.csv", index=False)
    # the same indicators in every row of a comparison
    S = R.groupby(["prior", "panel", "tier", "data"]).agg(R2=("R2", "median"), n_ind=("R2", "size")).unstack("data")
    print(S.round(2).to_string(), f"{time.time() - t0:.0f} s")
