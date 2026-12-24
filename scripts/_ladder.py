"""One train/test split: three priors, then the same local evidence added to each of them.

Priors for a study that is not in the training data
  mean       random-effects mean
  regression random-effects meta-regression on practice, climate, depth, time and N rate
  forest     random forest (or LightGBM) on all covariates; a second random-effects fit of the training
             effects on out-of-fold predictions gives its intercept, its slope (limited to 0-1, so that an
             uninformative model falls back to the mean) and the variance components of its residuals
Local evidence is the residual of records of the target study itself, combined by best linear unbiased
prediction (_blup.predict).  Prediction intervals: normal, from the model variance; and split-conformal,
from the scaled out-of-fold errors of the training studies, each study given the same total weight.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from _blup import NestedREML, Panel, moderator_matrix, predict, study_folds
from _covariates import CAT, FULL_NUM, one_hot
from _env import SEED

warnings.filterwarnings("ignore")
TIERS = {
    "prior": None,
    "year1": dict(years=1), "years": dict(years="all"), "past": dict(years="past"),
    "block1": dict(blocks="one"), "blocks": dict(blocks="all"),
    "separate": dict(years="all", blocks="all"),
    "arm1": dict(arms="one"), "arms": dict(arms="all"),
    "all": dict(years="all", blocks="all", arms="all"),
}
REG_NUM = ["MAT", "MAP", "YearsSinceAdoption", "DepthBottom", "Nrate"]
REG_CAT = ["ConservationType", "CCGroup"]
LEVELS = (0.8, 0.9)


def model(kind, seed, jobs=3):
    if kind == "lightgbm":
        return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                                 verbose=-1, n_jobs=jobs, random_state=seed)
    return RandomForestRegressor(n_estimators=250, min_samples_leaf=3, max_features=0.33, n_jobs=jobs,
                                 random_state=seed)


def fit_prior(kind, tr, te, y, seed, num, jobs=3):
    """-> prior for te, out-of-fold prior for tr, theta, slope."""
    codes = [tr.cgroup, tr.siteyear, tr.cluster]
    one = np.ones((len(tr), 1))
    if kind == "mean":
        m = NestedREML(codes).fit(one, y)
        return np.full(len(te), m.beta[0]), np.full(len(tr), m.beta[0]), m.theta, np.nan
    if kind == "regression":
        def fp(a, b, ya):
            Xa, Xb, _ = moderator_matrix(a, b, REG_NUM, REG_CAT)
            return NestedREML([a.cgroup, a.siteyear, a.cluster]).fit(Xa, ya), Xb
        raw = np.zeros(len(tr))
        for i, o in study_folds(tr.cluster.to_numpy(), 5, seed + 7):
            m, Xo = fp(tr.iloc[i], tr.iloc[o], y[i])
            raw[o] = Xo @ m.beta
        m, Xte = fp(tr, te, y)
        pte = Xte @ m.beta
    else:
        X, lev = one_hot(tr, num, CAT)
        Xte, _ = one_hot(te, num, CAT, lev)
        raw = np.zeros(len(tr))
        for i, o in study_folds(tr.cluster.to_numpy(), 5, seed + 7):
            raw[o] = model(kind, seed, jobs).fit(X.iloc[i], y[i]).predict(X.iloc[o])
        pte = model(kind, seed, jobs).fit(X, y).predict(Xte)
    lo, hi = raw.min(), raw.max()
    pte = np.clip(pte, min(lo, y.min()), max(hi, y.max()))
    c = raw.mean()
    m = NestedREML(codes).fit(np.column_stack([one, raw - c]), y)
    slope = float(np.clip(m.beta[1], 0, 1))
    if slope != m.beta[1]:                                            # refit the intercept with the slope fixed
        m = NestedREML(codes).fit(one, y - slope * (raw - c))
    return m.beta[0] + slope * (pte - c), m.beta[0] + slope * (raw - c), m.theta, slope


def conformal_q(score, study, level):
    """Quantile of the scores with equal total weight per study."""
    k = np.isfinite(score)
    if k.sum() < 20:
        return np.nan
    s, g = score[k], pd.factorize(study[k])[0]
    w = 1.0 / np.bincount(g)[g]
    o = np.argsort(s)
    cw = np.cumsum(w[o]) / (w.sum() + 1.0)                            # one extra study at infinity
    i = np.searchsorted(cw, level)
    return float(s[o][min(i, len(s) - 1)])


def study_table(d, resid, theta):
    """Mean residual of every study, its non-spatial variance and its coordinates."""
    sig2, om2, nu2, _ = theta
    t = pd.DataFrame(dict(r=resid, s=d.cluster.to_numpy(), y=d.siteyear.to_numpy(), c=d.cgroup.to_numpy(),
                          la=d.Latitude.to_numpy(float), lo=d.Longitude.to_numpy(float)))
    g = t.groupby("s")
    o = g.agg(r=("r", "mean"), n=("r", "size"), la=("la", "mean"), lo=("lo", "mean"))
    share = lambda c: (t.groupby(["s", c]).size() / t.groupby("s").size()).pow(2).groupby(level=0).sum()
    o["v"] = sig2 / o.n + nu2 * share("y") + om2 * share("c")
    return o


def km(a, b):
    la1, lo1, la2, lo2 = (np.radians(x.to_numpy()) for x in (a.la, a.lo, b.la, b.lo))
    h = np.sin((la1[:, None] - la2) / 2) ** 2 + np.cos(la1[:, None]) * np.cos(la2) * np.sin((lo1[:, None] - lo2) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def nearby(tr, te, resid, theta):
    """Kriging of study effects from the training studies.  -> correction per test record, distance to the nearest
    training study, range (km) and spatial share of the between-study variance (both by maximum likelihood)."""
    o = study_table(tr, resid, theta).dropna(subset=["la", "lo"])
    D, tau2, best = km(o, o), theta[3], None
    r = o.r.to_numpy()
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        for rng_km in (50, 100, 200, 400) if share else (50,):
            S = tau2 * share * np.exp(-D / rng_km) + np.diag(tau2 * (1 - share) + o.v.to_numpy() + 1e-10)
            L = np.linalg.cholesky(S)
            a = np.linalg.solve(L, r)
            ll = -np.log(np.diag(L)).sum() - 0.5 * a @ a
            if best is None or ll > best[0]:
                best = (ll, share, rng_km, S)
    _, share, rng_km, S = best
    c = te.groupby("cluster").agg(la=("Latitude", "mean"), lo=("Longitude", "mean")).dropna()
    d = km(c, o)
    f = pd.Series(tau2 * share * np.exp(-d / rng_km) @ np.linalg.solve(S, r), index=c.index)
    return (te.cluster.map(f).fillna(0.0).to_numpy(), te.cluster.map(pd.Series(d.min(1), index=c.index)).to_numpy(), rng_km, share)


def split(kind, tr, te, seed, num=FULL_NUM, tiers=TIERS, conformal=True, jobs=3):
    """Predictions for the test records under every evidence tier."""
    lo, hi = tr.lnRR.quantile([0.01, 0.99])
    ytr, yte = tr.lnRR.clip(lo, hi).to_numpy(), te.lnRR.clip(lo, hi).to_numpy()
    pte, ptr, theta, slope = fit_prior(kind, tr, te, ytr, seed, num, jobs)
    out = dict(row_id=te.row_id.to_numpy(), y=yte)
    Pte, Ptr = Panel(te, yte - pte), Panel(tr, ytr - ptr)
    base = float(sum(theta))
    for name, kw in tiers.items():
        rng = np.random.default_rng(seed + 11)
        corr, var, _ = (np.zeros(len(te)), np.full(len(te), base), 0) if kw is None else predict(Pte, theta, rng=rng, **kw)
        out[f"p_{name}"], out[f"v_{name}"] = pte + corr, var
        if conformal:
            c2, v2, _ = (np.zeros(len(tr)), np.full(len(tr), base), 0) if kw is None else predict(Ptr, theta, rng=rng, **kw)
            sc = np.abs(ytr - ptr - c2) / np.sqrt(v2)
            for lv in LEVELS:
                out[f"q{int(lv * 100)}_{name}"] = conformal_q(sc, tr.cluster.to_numpy(), lv)
    near, out["km"], rng_km, share = nearby(tr, te, ytr - ptr, theta)
    out["p_near"] = pte + near
    info = dict(range_km=rng_km, spatial_share=share)
    info.update(zip(("sig2", "om2", "nu2", "tau2"), theta))
    info.update(slope=slope, mean=float(ptr.mean()))
    return pd.DataFrame(out), info
