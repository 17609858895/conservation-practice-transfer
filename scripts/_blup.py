"""Nested random-effects model and best linear unbiased prediction from subsets of local evidence.

    y = prior(x) + u_study + v_site-year + w_control-group + e_arm
    u ~ N(0, tau2), v ~ N(0, nu2), w ~ N(0, om2), e ~ N(0, sig2)

Sampling variances are reported for about a fifth of the records, so they are not modelled separately:
the sampling error of a shared control mean is part of w, that of a treatment mean part of e.
V is nested, so V^-1 and log|V| follow from one Sherman-Morrison update per level (O(n) per level).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import minimize


# ------------------------------------------------------------------ REML
class NestedREML:
    def __init__(self, codes):
        """codes: integer group codes from the innermost to the outermost level."""
        self.codes = [pd.factorize(np.asarray(c))[0] for c in codes]
        self.n = [int(c.max()) + 1 for c in self.codes]

    def _solve(self, A, theta):
        """V^-1 A and log|V|; theta = (sig2, var_level1, var_level2, ...)."""
        n, p = A.shape
        VA, one = A / theta[0], np.full(n, 1.0 / theta[0])
        logdet = n * np.log(theta[0])
        for c, k, th in zip(self.codes, self.n, theta[1:]):
            a = np.bincount(c, weights=one, minlength=k)
            shrink = th / (1.0 + th * a)
            b = np.stack([np.bincount(c, weights=VA[:, j], minlength=k) for j in range(p)], axis=1)
            VA = VA - (one * shrink[c])[:, None] * b[c]
            one = one / (1.0 + th * a)[c]
            logdet += float(np.sum(np.log1p(th * a)))
        return VA, logdet

    def _profile(self, theta, X, y):
        VA, logdet = self._solve(np.column_stack([X, y]), theta)
        XtVX, XtVy = X.T @ VA[:, :-1], X.T @ VA[:, -1]
        L = np.linalg.cholesky(XtVX + 1e-10 * np.eye(X.shape[1]))
        beta = np.linalg.solve(L.T, np.linalg.solve(L, XtVy))
        quad = float(y @ VA[:, -1] - XtVy @ beta)
        return 0.5 * (logdet + 2 * np.sum(np.log(np.diag(L))) + quad), beta

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        v, k = float(np.var(y)), len(self.codes) + 1
        best = None
        for start in (np.full(k, v / k), np.r_[v / 2, np.full(k - 1, v / (2 * k))]):
            r = minimize(lambda t: self._profile(np.exp(t), X, y)[0], np.log(start), method="L-BFGS-B",
                         bounds=[(np.log(v * 1e-6), np.log(v * 10))] * k)
            best = r if best is None or r.fun < best.fun else best
        self.theta = np.exp(best.x)                                  # sig2, om2, nu2, tau2
        self.beta = self._profile(self.theta, X, y)[1]
        return self

    def gls(self, X, y, theta):
        return self._profile(theta, np.asarray(X, float), np.asarray(y, float))[1]


# ------------------------------------------------------------------ local evidence
class Panel:
    """Records of one set of studies with residuals from a prior, organised by study."""

    def __init__(self, d: pd.DataFrame, resid: np.ndarray):
        self.n = len(d)
        self.res = np.asarray(resid, float)
        self.cg, names = pd.factorize(d.cgroup)
        self.k = len(names)
        self.m = np.bincount(self.cg, minlength=self.k).astype(float)
        self.rsum = np.bincount(self.cg, weights=self.res, minlength=self.k)
        first = pd.Series(np.arange(self.n)).groupby(self.cg).first().to_numpy()
        self.sy = pd.factorize(d.siteyear)[0][first]
        self.year = d.SamplingYear.to_numpy(float)[first]
        self.loc = pd.factorize(d.cluster.astype(str) + "|" + d["loc"])[0][first]
        self.study = pd.factorize(d.cluster)[0][first]
        self.by_study = [g.to_numpy() for _, g in pd.Series(np.arange(self.k)).groupby(self.study)]
        self.rows = [g.to_numpy() for _, g in pd.Series(np.arange(self.n)).groupby(self.cg)]


def _weights(sy_t, sy_e, m_e, arm, theta):
    """BLUP weights for one target; arm = arms available in the target's own control group."""
    sig2, om2, nu2, tau2 = theta
    same = sy_e == sy_t
    S = tau2 + nu2 * (sy_e[:, None] == sy_e[None, :])
    c = tau2 + nu2 * same
    diag = om2 + sig2 / m_e
    if arm > 0:
        S = np.block([[S, c[:, None]], [c[None, :], np.array([[tau2 + nu2]])]])
        c, diag = np.r_[c, tau2 + nu2 + om2], np.r_[diag, om2 + sig2 / arm]
    S = S + np.diag(diag + 1e-12)
    w = np.linalg.solve(S, c)
    return w, tau2 + nu2 + om2 + sig2 - float(w @ c)


def predict(P: Panel, theta, years="none", blocks="none", arms="none", rng=None, need=()):
    """Correction and prediction variance per record from a chosen subset of local evidence.

    years  : none | all | past | here | away | integer k (k randomly drawn other site-years, all their records);
             here = other years at the same place, away = other places of the study
    blocks : none | all | one   (records of the same site-year with another control)
    arms   : none | all | one   (records that share the target's control)
    A record gets NaN when any requested kind of evidence is missing for it.
    """
    corr, var, base = np.full(P.n, np.nan), np.full(P.n, np.nan), sum(theta)
    n_loc = np.full(P.n, 0)
    for sets in P.by_study:
        for t in sets:
            rows = P.rows[t]
            other, same = sets[P.sy[sets] != P.sy[t]], sets[(P.sy[sets] == P.sy[t]) & (sets != t)]
            use, m_use, r_use = [], [], []
            if years != "none":
                if years == "past":
                    other = other[P.year[other] < P.year[t]]
                elif years in ("here", "away"):
                    other = other[(P.loc[other] == P.loc[t]) == (years == "here")]
                elif years != "all":
                    pool = np.unique(P.sy[other])
                    if len(pool) < years:
                        continue
                    other = other[np.isin(P.sy[other], rng.choice(pool, years, replace=False))]
                if len(other) == 0:
                    continue
                use.append(other), m_use.append(P.m[other]), r_use.append(P.rsum[other] / P.m[other])
            if blocks != "none":
                if len(same) == 0:
                    continue
                if blocks == "one":                                  # one randomly drawn record
                    j = rng.choice(same, p=P.m[same] / P.m[same].sum())
                    use.append(np.array([j])), m_use.append(np.array([1.0]))
                    r_use.append(np.array([P.res[rng.choice(P.rows[j])]]))
                else:
                    use.append(same), m_use.append(P.m[same]), r_use.append(P.rsum[same] / P.m[same])
            if arms != "none" and len(rows) < 2:
                continue
            e = np.concatenate(use).astype(int) if use else np.zeros(0, int)
            m = np.concatenate(m_use) if use else np.zeros(0)
            r = np.concatenate(r_use) if use else np.zeros(0)
            a = 0 if arms == "none" else (1 if arms == "one" else len(rows) - 1)
            w, v = _weights(P.sy[t], P.sy[e], m, a, theta)
            fixed = float(w[:len(e)] @ r)
            if a:
                if arms == "one":
                    pick = rng.integers(0, len(rows) - 1, len(rows))
                    pick = pick + (pick >= np.arange(len(rows)))
                    r_arm = P.res[rows[pick]]
                else:
                    r_arm = (P.rsum[t] - P.res[rows]) / a
                corr[rows] = fixed + w[-1] * r_arm
            else:
                corr[rows] = fixed
            var[rows], n_loc[rows] = v, int(m.sum()) + a
    return corr, var, n_loc


def available(P: Panel) -> pd.DataFrame:
    """Which kinds of local evidence exist for each record."""
    o = np.zeros((P.n, 4), int)
    for sets in P.by_study:
        for t in sets:
            other = P.sy[sets] != P.sy[t]
            past = other & (P.year[sets] < P.year[t])
            o[P.rows[t]] = [len(np.unique(P.sy[sets[other]])), int(((~other).sum() - 1)), len(P.rows[t]) - 1,
                            len(np.unique(P.sy[sets[past]]))]
    return pd.DataFrame(o, columns=["other_siteyears", "other_cgroups", "sibling_arms", "past_siteyears"])


# ------------------------------------------------------------------ moderators of the meta-regression
def moderator_matrix(d_tr, d_te, num, cat):
    """Standardised numeric moderators (limited to the training 1st-99th percentile, median-imputed, with
    missingness flags) and dummies; dependent columns are removed by pivoted QR."""
    lim = {c: d_tr[c].astype(float).quantile([0.01, 0.99]).to_numpy() for c in num}

    def build(d, stats=None, levels=None):
        cols, new, stats = {"const": np.ones(len(d))}, stats is None, stats or {}
        for c in num:
            x = d[c].astype(float).clip(*lim[c]) if np.isfinite(lim[c]).all() else d[c].astype(float)
            if new:
                med = x.median() if x.notna().any() else 0.0
                xs = x.fillna(med)
                stats[c] = (med, xs.mean(), xs.std() if xs.std() > 0 else 1.0, bool(x.isna().any()))
            med, mu, sd, has_na = stats[c]
            cols[c] = ((x.fillna(med) - mu) / sd).to_numpy()
            if has_na:
                cols[f"{c}_na"] = x.isna().astype(float).to_numpy()
        levels = levels or {c: sorted(d[c].astype(str).unique())[1:] for c in cat}
        for c in cat:
            for lv in levels[c]:
                cols[f"{c}={lv}"] = (d[c].astype(str) == lv).astype(float).to_numpy()
        return pd.DataFrame(cols), stats, levels
    Xtr, stats, levels = build(d_tr)
    Xte, _, _ = build(d_te, stats, levels)
    keep = [c for c in Xtr.columns if c == "const" or Xtr[c].std(ddof=0) > 1e-9]
    A = Xtr[keep].to_numpy()
    _, R, piv = qr(A, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(R)) > 1e-8 * abs(R[0, 0])))
    cols = [keep[i] for i in sorted(piv[:rank])]
    return Xtr[cols].to_numpy(), Xte[cols].to_numpy(), cols


def study_folds(groups, k, seed):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    fo = {u: i % k for i, u in enumerate(ug)}
    f = np.array([fo[u] for u in groups])
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
