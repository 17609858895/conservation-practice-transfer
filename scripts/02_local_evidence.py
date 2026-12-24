"""Held-out studies of the first release: three priors x tiers of local evidence, five study folds, repeated.

Output: results/ladder_rows_<prior>[_reported].csv.gz, results/ladder_theta_<prior>[_reported].csv
Run: python scripts/02_local_evidence.py forest [--reported] [--repeats 3] [--workers 3]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import study_folds  # noqa: E402
from _covariates import BASE_NUM, FULL_NUM, load  # noqa: E402
from _ladder import split  # noqa: E402

import pandas as pd  # noqa: E402


def job(a):
    ind, kind, rep, reported = a
    d = load(not reported)
    d = d[(d.part == "dev") & (d.indicator == ind)].reset_index(drop=True)
    num = BASE_NUM if reported else FULL_NUM
    R, T = [], []
    for f, (tr, te) in enumerate(study_folds(d.cluster.to_numpy(), 5, SEED + rep)):
        o, info = split(kind, d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), SEED + rep * 10 + f, num)
        R.append(o.assign(indicator=ind, rep=rep, fold=f))
        T.append(dict(indicator=ind, rep=rep, fold=f, **info))
    return pd.concat(R), pd.DataFrame(T)


if __name__ == "__main__":
    kind = sys.argv[1]
    rep = "--reported" in sys.argv
    arg = lambda k, v: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else v
    t0, tag = time.time(), kind + ("_reported" if rep else "")
    jobs = [(i, kind, r, rep) for r in range(arg("--repeats", 3)) for i in INDICATORS]
    R, T = [], []
    with ProcessPoolExecutor(arg("--workers", 3)) as ex:
        for a, (r, t) in zip(jobs, ex.map(job, jobs)):
            R.append(r), T.append(t)
            print(a[0], a[2], f"{time.time() - t0:.0f} s", flush=True)
    pd.concat(R).to_csv(RES / f"ladder_rows_{tag}.csv.gz", index=False, float_format="%.6g")
    pd.concat(T).to_csv(RES / f"ladder_theta_{tag}.csv", index=False)
