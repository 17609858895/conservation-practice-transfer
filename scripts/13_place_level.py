"""Variance components with places as a further level: study > place > year at the place > control group > treatment.

A place is a pair of coordinates within a study.  The reliability of a trial for the mean response of its place counts the
study and place components as signal.  Output: results/variance_place.csv
Run: python scripts/13_place_level.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES  # noqa: E402
from _blup import NestedREML  # noqa: E402
from _covariates import load  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def need(signal, year, cg, trt, c, a, target=0.7):
    return (year + cg / c + trt / (c * a)) * target / (1 - target) / signal


def job(ind):
    d = load(False)
    d = d[(d.part == "dev") & (d.indicator == ind)]
    y = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99])).to_numpy()
    place = d.cluster.astype(str) + "|" + d["loc"]
    e, w, v, p, u = NestedREML([d.cgroup, d.siteyear, place, d.cluster]).fit(np.ones((len(d), 1)), y).theta
    t = e + w + v + p + u
    n = d.groupby("cluster")["loc"].nunique()
    return dict(indicator=ind, studies=len(n), studies_places=int((n > 1).sum()), treatment=e / t, control_group=w / t, year=v / t, place=p / t, study=u / t,
                need_1_1=need(u + p, v, w, e, 1, 1), need_1_4=need(u + p, v, w, e, 1, 4), need_2_1=need(u + p, v, w, e, 2, 1), need_4_1=need(u + p, v, w, e, 4, 1))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        T = pd.DataFrame(ex.map(job, INDICATORS))
    T.to_csv(RES / "variance_place.csv", index=False)
    print(T.round(2).to_string())
    print(T.median(numeric_only=True).round(2).to_dict())
