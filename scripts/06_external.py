"""Models and variance components fitted to all studies of the first release, tested on the studies added in the second.

Each prior gets the same local evidence as in 02_local_evidence.py.  The forest is fitted with five seeds; local
evidence that involves a random draw is redrawn each time.
Outputs: results/ladder_rows_external_<prior>.csv.gz, results/external_theta.csv, results/external_units.csv
Run: python scripts/06_external.py [--workers 3]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import NestedREML  # noqa: E402
from _covariates import FULL_NUM, load  # noqa: E402
from _ladder import split  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MIN_N, MIN_S = 100, 10


def job(a):
    ind, kind, rep = a
    d = load()
    d = d[d.indicator == ind]
    tr, te = d[d.part == "dev"].reset_index(drop=True), d[d.part == "added"].reset_index(drop=True)
    if len(te) < MIN_N or te.cluster.nunique() < MIN_S:
        return None
    o, info = split(kind, tr, te, SEED + 100 + rep, FULL_NUM)
    # variance components of the added studies themselves
    lo, hi = tr.lnRR.quantile([0.01, 0.99])
    m = NestedREML([te.cgroup, te.siteyear, te.cluster]).fit(np.ones((len(te), 1)), te.lnRR.clip(lo, hi).to_numpy())
    info.update({f"added_{k}": v for k, v in zip(("sig2", "om2", "nu2", "tau2"), m.theta)}, added_mean=float(m.beta[0]))
    return o.assign(indicator=ind, rep=rep, fold=0), dict(indicator=ind, prior=kind, rep=rep, **info)


if __name__ == "__main__":
    t0, T = time.time(), []
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    kinds = [a for a in sys.argv[1:] if a in ("mean", "regression", "forest", "lightgbm")] or ["mean", "regression", "forest"]
    for kind in kinds:
        with ProcessPoolExecutor(nw) as ex:
            r = [x for x in ex.map(job, [(i, kind, k) for k in range(5 if kind == "forest" else 3) for i in INDICATORS]) if x]
        pd.concat([x[0] for x in r]).to_csv(RES / f"ladder_rows_external_{kind}.csv.gz", index=False, float_format="%.6g")
        T += [x[1] for x in r]
        print(kind, f"{time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(T).to_csv(RES / f"external_theta{'' if len(kinds) > 1 else '_' + kinds[0]}.csv", index=False)
