"""Checks behind the main comparison.

control   : is the control-group variance the sampling error of the shared control mean?  Records with reported standard
            deviations and replicate numbers give the sampling variance of ln(control); the control-group component is
            compared before and after records are split by depth and sampling date.
distance  : correlation of study effects against the distance between studies, with a permutation band.
curve     : skill in unseen studies against the number of training studies (random forest).
ceiling   : share of variance between studies and site-years, against the skill of covariates in unseen studies.
Outputs: results/check_control.csv, check_distance.csv, check_curve.csv
Run: python scripts/07_checks.py control|distance|curve
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import NestedREML, r2, study_folds  # noqa: E402
from _covariates import CAT, FULL_NUM, load, one_hot  # noqa: E402
from _ladder import model  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")


def dev(ind, full=False):
    d = load(full)
    d = d[(d.part == "dev") & (d.indicator == ind)].reset_index(drop=True)
    d["y"] = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99]))
    return d


def control():
    rows = []
    for ind in INDICATORS:
        d = dev(ind)
        one = np.ones((len(d), 1))
        s = NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(one, d.y).theta
        layer = d.siteyear + "|" + d.DepthTop.astype(str) + "-" + d.DepthBottom.astype(str)
        s4 = NestedREML([d.cgroup, layer, d.siteyear, d.cluster]).fit(one, d.y).theta
        r = dict(indicator=ind, n=len(d), arm=s[0], control_group=s[1], site_year=s[2], study=s[3],
                 control_same_layer=s4[1], layer=s4[2], total_with_layer=float(np.sum(s4)), groups=d.cgroup.nunique(), layers=layer.nunique())
        k = d.var_ctrl.notna() & (d.var_ctrl > 0)
        g = d[k].groupby("cgroup").agg(v=("var_ctrl", "first"), t=("var_trt", "mean"), c=("cluster", "first"))
        r.update(n_groups_sd=len(g), studies_sd=g.c.nunique(), control_sampling_median=g.v.median(), control_sampling_mean=g.v.clip(upper=g.v.quantile(.95)).mean(),
                 treatment_sampling_median=g.t.median())
        rows.append(r)
    C = pd.DataFrame(rows)
    C.to_csv(RES / "check_control.csv", index=False)
    print(C.round(4).to_string())


def haversine(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    a = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def distance():
    bins, Z = [0, 50, 200, 500, 1000, 2000, 5000, 20100], []
    for ind in INDICATORS:
        d = dev(ind)
        y = d.y - NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(np.ones((len(d), 1)), d.y).beta[0]
        g = pd.DataFrame(dict(y=y, s=d.cluster, la=d.Latitude, lo=d.Longitude)).groupby("s").agg(y=("y", "mean"), la=("la", "mean"), lo=("lo", "mean"), n=("y", "size"))
        g = g.dropna()
        z = g.y.clip(*g.y.quantile([.025, .975]))
        z = (z - z.mean()) / z.std(ddof=0)
        D, i = haversine(g.la.to_numpy(), g.lo.to_numpy()), np.triu_indices(len(g), 1)
        Z.append((D[i], np.digitize(D[i], bins) - 1, i, z.to_numpy(), ind))
    rng, nb = np.random.default_rng(SEED), len(bins) - 1

    def corr(shuffle, skip=()):
        num, den = np.zeros(nb), np.zeros(nb)
        for _, b, (i, j), z, ind in Z:
            if ind in skip:
                continue
            z = rng.permutation(z) if shuffle else z
            num += np.bincount(b, z[i] * z[j], nb)
            den += np.bincount(b, minlength=nb)
        return num / den, den
    c, n = corr(False)
    P = np.array([corr(True)[0] for _ in range(1000)])
    R = pd.DataFrame(dict(lo_km=bins[:-1], hi_km=bins[1:], corr=c, pairs=n, corr_no_yield=corr(False, ("Yield",))[0], null_lo=np.quantile(P, .025, 0), null_hi=np.quantile(P, .975, 0),
                          p=[(1 + (P[:, k] >= c[k]).sum()) / 1001 for k in range(nb)]))
    R.to_csv(RES / "check_distance.csv", index=False)
    print(R.round(3).to_string())


def curve_job(a):
    ind, rep = a
    d = dev(ind, True)
    X = one_hot(d, FULL_NUM, CAT)[0]
    X, y, g, out = X.loc[:, X.nunique(dropna=False) > 1], d.y.to_numpy(), d.cluster.to_numpy(), []
    rng = np.random.default_rng(SEED + rep)
    P = {f: np.zeros(len(d)) for f in (0.2, 0.4, 0.6, 0.8, 1.0)}
    for tr, te in study_folds(g, 5, SEED + rep):
        s = rng.permutation(np.unique(g[tr]))
        for f in P:
            k = tr[np.isin(g[tr], s[:max(3, int(round(f * len(s))))])]
            P[f][te] = model("forest", SEED + rep).fit(X.iloc[k], y[k]).predict(X.iloc[te])
    return [dict(indicator=ind, rep=rep, share=f, studies=int(round(f * 0.8 * len(np.unique(g)))), R2=r2(y, p)) for f, p in P.items()]


def curve():
    t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        R = pd.DataFrame([r for o in ex.map(curve_job, [(i, k) for k in range(3) for i in INDICATORS]) for r in o])
    R.to_csv(RES / "check_curve.csv", index=False)
    print(R.groupby(["indicator", "share"]).R2.mean().unstack().round(3).to_string(), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    dict(control=control, distance=distance, curve=curve)[sys.argv[1]]()
