"""Mean response of the studies in the first release and of the studies added later.

Random-effects means (study, site-year and control group nested) are given for all practices and for cover crops without
agroforestry, so that a change in the practices studied can be told apart from a change in the response to one practice.
The responses of yield and soil organic C to cover crops are also given for sites below and above 600 mm of annual
precipitation, with the part of the change that follows from the different share of dry sites, and the site conditions of
both sets of studies are compared.
Outputs: results/mean_response.csv, added_shift.csv, added_rainfall.csv, added_rainfall_share.csv, added_adjusted.csv,
         added_sites.csv
Run: python scripts/11_added_shift.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, PROC, RES  # noqa: E402
from _blup import NestedREML  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MIN_S = 10


def pooled(d):
    y = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99])).to_numpy()
    one = np.ones((len(d), 1))
    m = NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(one, y)
    return float(m.beta[0]), float(1 / np.sqrt(m._solve(one, m.theta)[0].sum())), d.cluster.nunique()


if __name__ == "__main__":
    E = pd.read_csv(PROC / "effects.csv", low_memory=False)
    out = []
    for ind in INDICATORS:
        for lab, f in (("all practices", lambda d: d), ("cover crops only", lambda d: d[(d.is_CC == 1) & (d.is_AF != 1)])):
            d = f(E[E.indicator == ind])
            if d.groupby("part").cluster.nunique().reindex(["dev", "added"]).fillna(0).min() < MIN_S:
                continue
            a, sa, ka = pooled(d[d.part == "dev"])
            b, sb, kb = pooled(d[d.part == "added"])
            z = (b - a) / np.hypot(sa, sb)
            out.append(dict(indicator=ind, data=lab, first=a, first_se=sa, first_studies=ka, added=b, added_se=sb, added_studies=kb, diff=b - a, z=z))
    M = []
    for ind in INDICATORS:
        for part in ("dev", "added"):
            d = E[(E.indicator == ind) & (E.part == part)]
            if d.cluster.nunique() >= MIN_S:
                m, se, n = pooled(d)
                M.append(dict(indicator=ind, part=part, n=len(d), studies=n, mean=m, se=se))
    pd.DataFrame(M).to_csv(RES / "mean_response.csv", index=False)
    T = pd.DataFrame(out)
    T.to_csv(RES / "added_shift.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string())
    R = []
    for ind in ("Yield", "SOC"):
        d = E[(E.indicator == ind) & (E.is_CC == 1) & (E.is_AF != 1) & E.MAP.notna()]
        for part in ("dev", "added", "both"):
            for lab, k in (("below 600 mm", d.MAP < 600), ("600 mm and above", d.MAP >= 600)):
                x = d[k & ((d.part == part) | (part == "both"))]
                m, se, n = pooled(x)
                R.append(dict(indicator=ind, part=part, precipitation=lab, n=len(x), studies=n, mean=m, se=se))
    R = pd.DataFrame(R)
    R.to_csv(RES / "added_rainfall.csv", index=False)
    print(R.round(3).to_string())
    # mean of the first release after weighting its two rainfall classes as in the added studies
    C = []
    for ind, g in R.groupby("indicator"):
        g = g.set_index(["part", "precipitation"])
        w = g.studies["added"] / g.studies["added"].sum()
        t = T[(T.indicator == ind) & (T.data == "cover crops only")].iloc[0]
        e = float((g["mean"]["dev"] * w).sum())
        C.append(dict(indicator=ind, first=t["first"], added=t["added"], first_reweighted=e, explained=(t["first"] - e) / (t["first"] - t["added"])))
    C = pd.DataFrame(C)
    C.to_csv(RES / "added_rainfall_share.csv", index=False)
    print(C.round(3).to_string())
    # difference between the two sets after adjustment for one site property at a time
    A = []
    for ind in ("Yield", "SOC"):
        d = E[(E.indicator == ind) & (E.is_CC == 1) & (E.is_AF != 1)].reset_index(drop=True)
        y, add = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99])).to_numpy(), (d.part == "added").to_numpy(float)
        for lab, c in (("none", None), ("precipitation", d.MAP), ("temperature", d.MAT), ("lower soil depth", d.DepthBottom), ("years since adoption", np.log1p(d.YearsSinceAdoption)),
                       ("initial soil organic C", d.BackgroundSOC), ("N rate", d.Nrate), ("share of legumes", d.cc_legume), ("year of publication", d.PubYear)):
            X = [np.ones(len(d)), add]
            if c is not None:
                X.append(((c - c.mean()) / c.std()).fillna(0).to_numpy())
                if c.isna().mean() > 0.02:
                    X.append(c.isna().to_numpy(float))
            X = np.column_stack(X)
            m = NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(X, y)
            V, _ = m._solve(X, m.theta)
            A.append(dict(indicator=ind, adjusted_for=lab, difference=float(m.beta[1]), se=float(np.sqrt(np.linalg.inv(X.T @ V)[1, 1]))))
    A = pd.DataFrame(A)
    A.to_csv(RES / "added_adjusted.csv", index=False)
    print(A.round(3).to_string())
    v = ["PubYear", "MAP", "MAT", "BackgroundSOC", "YearsSinceAdoption"]
    s = E.groupby(["part", "cluster"])[v].median().groupby("part").agg(["median", "count"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    one = E.drop_duplicates(["part", "cluster", "Practice"])
    w = (one.groupby(["part", "Practice"]).cluster.nunique() / E.groupby("part").cluster.nunique()).unstack()
    c = E.drop_duplicates(["part", "cluster"]).assign(China=lambda q: q.Country == "China", USA=lambda q: q.Country == "USA").groupby("part")[["China", "USA"]].mean()
    s = s.join(w).join(c)
    s.to_csv(RES / "added_sites.csv")
    print(s.T.round(2).to_string())
