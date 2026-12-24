"""Variance components with study-bootstrap intervals, and what they imply for the design of a local trial.

A trial with k site-years, c control groups per site-year and a treatments per control estimates the mean response of its
site with reliability  tau2 / (tau2 + nu2/k + om2/(k c) + sig2/(k c a)),  where tau2, nu2, om2 and sig2 are the variances
between studies, site-years, control groups and treatments.
The designs of the published trials (site-years, controls per site-year and treatments per control of every study) are also
evaluated.
Outputs: results/variance_components.csv, variance_boot.csv, design_reliability.csv, design_published.csv
Run: python scripts/08_design.py [--boot 100] [--workers 3]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import NestedREML  # noqa: E402
from _covariates import load  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PARTS = ["treatment", "control group", "site-year", "study"]
DESIGNS = [(k, c, a) for k in (1, 2, 3, 4, 6, 8) for c in (1, 2, 4) for a in (1, 4)]


def fit(d):
    m = NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(np.ones((len(d), 1)), d.y.to_numpy())
    VX, _ = m._solve(np.ones((len(d), 1)), m.theta)
    return m.theta, float(m.beta[0]), float(1 / np.sqrt(VX.sum()))


def job(a):
    ind, nb = a
    d = load(False)
    d = d[(d.part == "dev") & (d.indicator == ind)].reset_index(drop=True)
    d["y"] = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99]))
    th, mu, se = fit(d)
    main = dict(indicator=ind, n=len(d), studies=d.cluster.nunique(), siteyears=d.siteyear.nunique(), groups=d.cgroup.nunique(),
                mean=mu, se=se, total=th.sum(), **dict(zip(PARTS, th / th.sum())))
    rng = np.random.default_rng(SEED)
    idx = d.groupby("cluster").indices
    names, B = list(idx), []
    for b in range(nb):
        pick = rng.choice(names, len(names))
        s = pd.concat([d.iloc[idx[p]][["y", "cgroup", "siteyear", "cluster"]].assign(copy=str(i)) for i, p in enumerate(pick)])
        for c in ("cgroup", "siteyear", "cluster"):
            s[c] = s["copy"] + "|" + s[c].astype(str)
        t = fit(s.reset_index(drop=True))[0]
        B.append(dict(indicator=ind, boot=b, total=t.sum(), **dict(zip(PARTS, t / t.sum()))))
    return main, B


def reliability(row, k, c, a):
    t, g, y, s = (row[p] for p in PARTS)
    return s / (s + y / k + g / (k * c) + t / (k * c * a))


def published(V):
    """Reliability of the design of every study in the first release."""
    d = load(False)
    d = d[d.part == "dev"]
    g = d.groupby(["indicator", "cluster"]).agg(k=("siteyear", "nunique"), c=("cgroup", "nunique"), a=("row_id", "size")).reset_index()
    g["treatments"], g["controls"] = g.a / g.c, g.c / g.k
    v = V.set_index("indicator")
    g["reliability"] = [reliability(v.loc[i], k, c, a) for i, k, c, a in zip(g.indicator, g.k, g.controls, g.treatments)]
    o = g.groupby("indicator").agg(studies=("k", "size"), site_years=("k", "median"), controls=("controls", "median"), treatments=("treatments", "median"),
                                   reliability=("reliability", "median"), share_above=("reliability", lambda x: (x >= 0.7).mean()),
                                   one_siteyear_one_control=("c", lambda x: (x == 1).mean())).reindex(INDICATORS)
    o.to_csv(RES / "design_published.csv")
    print(o.round(2).to_string())
    print(o.median().round(2).to_dict())


if __name__ == "__main__":
    if "--published" in sys.argv:
        published(pd.read_csv(RES / "variance_components.csv"))
        sys.exit()
    arg = lambda k, v: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else v
    t0, nb = time.time(), arg("--boot", 100)
    with ProcessPoolExecutor(arg("--workers", 3)) as ex:
        r = list(ex.map(job, [(i, nb) for i in INDICATORS]))
    V, B = pd.DataFrame([x[0] for x in r]), pd.DataFrame([y for x in r for y in x[1]])
    for p in PARTS:
        q = B.groupby("indicator")[p].quantile([0.025, 0.975]).unstack()
        V[f"{p}_lo"], V[f"{p}_hi"] = V.indicator.map(q[0.025]), V.indicator.map(q[0.975])
    V.to_csv(RES / "variance_components.csv", index=False)
    B.to_csv(RES / "variance_boot.csv", index=False)
    D = pd.DataFrame([dict(indicator=v["indicator"], site_years=k, controls=c, treatments=a, reliability=reliability(v, k, c, a))
                      for _, v in V.iterrows() for k, c, a in DESIGNS])
    D.to_csv(RES / "design_reliability.csv", index=False)
    print(V.round(3).to_string())
    published(V)
    print(D.groupby(["treatments", "controls", "site_years"]).reliability.median().unstack().round(2).to_string())
    print(f"{time.time() - t0:.0f} s")
