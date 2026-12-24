"""Between-study subgroup contrasts against contrasts made inside one trial.

For a lever (for example legume against grass cover crop) and an indicator:
  within-trial : control groups that contain both lever levels.  Difference of mean lnRR inside the
                 control group (the control cancels), averaged within studies, then over studies;
                 t interval on k - 1 degrees of freedom.
  subgroup     : control groups with one lever level only.  Nested random-effects model with the lever as
                 the only moderator, the usual subgroup meta-analysis.
  double ML    : the same records, partially linear model with study-grouped cross-fitting and study-clustered
                 standard errors; median of nine divisions into folds, with their variation in the standard error.
The two sources are independent samples of trials, so they are compared with
z = (between - within) / sqrt(se_between^2 + se_within^2).

Ranking of arms inside trials: share of pairs ordered correctly by a model that never saw the study.

Outputs: results/h2h_contrasts.csv, h2h_summary.csv, h2h_network_nodes.csv, h2h_network_edges.csv,
         h2h_propensity.csv, h2h_ranking.csv, h2h_ranking_by_size.csv
Run: python scripts/05_head_to_head.py
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, PROC, RES, SEED  # noqa: E402
from _blup import NestedREML, study_folds  # noqa: E402
from _covariates import BASE_NUM, CAT, one_hot  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore")
W_NUM = [c for c in BASE_NUM if c not in ("has_legume", "has_grass", "is_mix", "cc_legume", "cc_grass",
                                         "cc_brassica", "cc_woody", "cc_ncomp", "CC_CN", "CCBiomass", "is_CC")]
W_CAT = ["CashGroup", "TillageT", "ControlClass", "TextureClass"]
REG = dict(n_estimators=200, learning_rate=0.04, num_leaves=6, min_child_samples=20, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=1, deterministic=True, force_row_wise=True, random_state=SEED)
LEVERS = {
    "Legume vs grass": ("CCGroup", ["Legume"], ["Grass"]),
    "Legume vs non-legume": ("cc_legume", [1.0], [0.0]),
    "Mixture vs single species": ("mixture", [1.0], [0.0]),
    "Woody vs herbaceous": ("cc_woody", [1.0], [0.0]),
}
GROUPS = ["Legume", "Grass", "Brassica", "Broadleaf", "LegumeTree", "Mix_LegumeGrass", "Mix_Other"]


def cluster_se(score, groups, denom):
    g = pd.Series(score).groupby(groups).sum().to_numpy()
    return float(np.sqrt(len(g) / max(len(g) - 1, 1) * np.sum(g ** 2)) / abs(denom))


def within_trial(d):
    x = d.groupby(["cluster", "cgroup", "T"]).lnRR.mean().unstack()
    diff = (x[1] - x[0]).dropna()
    st = diff.groupby(level=0).mean()
    k, se = len(st), float(st.std(ddof=1) / np.sqrt(len(st)))
    h = stats.t.ppf(0.975, k - 1) * se
    return dict(within=float(st.mean()), within_se=se, within_lo=float(st.mean()) - h, within_hi=float(st.mean()) + h,
                within_groups=len(diff), within_studies=k)


REPS = 9


def crossfit(d, y, t, g, seed):
    X = one_hot(d, W_NUM, W_CAT)[0]
    my, mt = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in study_folds(g, 5, seed):
        my[te] = lgb.LGBMRegressor(**REG).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        mt[te] = (lgb.LGBMClassifier(**REG).fit(X.iloc[tr], t[tr]).predict_proba(X.iloc[te])[:, 1]
                  if len(np.unique(t[tr])) == 2 else t[tr].mean())
    return my, mt


def between_studies(d):
    lo, hi = d.lnRR.quantile([0.01, 0.99])
    y, t, g = d.lnRR.clip(lo, hi).to_numpy(), d["T"].to_numpy(int), d.cluster.to_numpy()
    X = np.column_stack([np.ones(len(y)), t]).astype(float)
    m = NestedREML([d.cgroup, d.siteyear, d.cluster]).fit(X, y)
    VX, _ = m._solve(X, m.theta)
    out = dict(subgroup=float(m.beta[1]), subgroup_se=float(np.sqrt(np.linalg.inv(X.T @ VX)[1, 1])),
               between_records=len(d), between_studies=int(len(np.unique(g))))
    th, se, E = np.zeros(REPS), np.zeros(REPS), np.zeros((REPS, len(y)))
    for r in range(REPS):
        my, E[r] = crossfit(d, y, t, g, SEED + r)
        ty, tt = y - my, t - np.clip(E[r], 0.02, 0.98)
        th[r] = np.sum(tt * ty) / np.sum(tt ** 2)
        se[r] = cluster_se(tt * (ty - th[r] * tt), g, np.sum(tt ** 2))
    e, m = E.mean(0), float(np.median(th))
    out.update(dml=m, dml_se=float(np.sqrt(np.median(se ** 2 + (th - m) ** 2))), dml_min=float(th.min()), dml_max=float(th.max()),
               overlap=float(((e > 0.1) & (e < 0.9)).mean()))
    return out, e


def one_contrast(a):
    lever, ind, d = a
    col, one, zero = LEVERS[lever]
    d = d[d[col].isin(one + zero)].copy()
    d["T"] = d[col].isin(one).astype(int)
    both = d.groupby("cgroup")["T"].transform("nunique") == 2
    h, o = d[both], d[~both]
    ns = o.groupby("T").cluster.nunique()
    if h.cluster.nunique() < 5 or len(ns) < 2 or ns.min() < 5:
        return None
    b, e = between_studies(o)
    p = pd.DataFrame(dict(indicator=ind, cluster=o.cluster, T=o["T"], e=e)) if lever == "Legume vs grass" and ind in ("Yield", "SOC", "MinN") else None
    return dict(lever=lever, indicator=ind, **within_trial(h), **b), p


def contrasts(A):
    with ProcessPoolExecutor(3) as ex:
        r = [x for x in ex.map(one_contrast, [(v, i, A[A.indicator == i]) for v in LEVERS for i in INDICATORS]) if x]
    rows, prop = [x[0] for x in r], [x[1] for x in r if x[1] is not None]
    C = pd.DataFrame(rows)
    for est in ("subgroup", "dml"):
        C[f"z_{est}"] = (C[est] - C.within) / np.sqrt(C[f"{est}_se"] ** 2 + C.within_se ** 2)
    return C, pd.concat(prop)


def summary(C):
    rows = []
    for est in ("within", "subgroup", "dml"):
        e, se = C[est], C[f"{est}_se"]
        r = dict(estimate=est, n=len(C), mean_abs=float(e.abs().mean()),
                 rms=float(np.sqrt((e ** 2).mean())), rms_noise_corrected=float(np.sqrt(max((e ** 2 - se ** 2).mean(), 0))),
                 significant=int((e.abs() > 1.96 * se).sum()))
        if est != "within":
            r.update(different_from_within=int((C[f"z_{est}"].abs() > 1.96).sum()),
                     outside_within_ci=int(((e < C.within_lo) | (e > C.within_hi)).sum()),
                     mean_abs_gap=float((e - C.within).abs().mean()),
                     same_sign=int((np.sign(e) == np.sign(C.within)).sum()),
                     corr=float(np.corrcoef(e, C.within)[0, 1]))
        rows.append(r)
    return pd.DataFrame(rows)


def network(A):
    m = A[(A.n_arms > 1) & A.CCGroup.isin(GROUPS)]
    nodes = m.groupby("CCGroup").agg(n_arms=("lnRR", "size"), n_study=("cluster", "nunique")).reindex(GROUPS)
    e = [(a, b, s.cluster.iloc[0], k) for k, s in m.groupby(["indicator", "cgroup"])
         for a, b in combinations(sorted(set(s.CCGroup)), 2)]
    e = pd.DataFrame(e, columns=["a", "b", "study", "cg"])
    return nodes.reset_index(), e.groupby(["a", "b"]).agg(n_groups=("cg", "nunique"), n_study=("study", "nunique")
                                                         ).reset_index().sort_values("n_study", ascending=False)


# ------------------------------------------------------------------ ranking of arms
def centred(v, codes):
    return v - (np.bincount(codes, weights=v) / np.bincount(codes))[codes]


def contrast_loss(codes):
    """Squared error of differences inside control groups: gradients are centred within each group."""
    def f(y_true, pred):
        return -centred(y_true - pred, codes), np.ones_like(pred)
    return f


def ranking(A, prior):
    allp = []
    for ind in INDICATORS:
        d = A[(A.indicator == ind) & (A.n_arms > 1)].reset_index(drop=True)
        y = d.lnRR.clip(*d.lnRR.quantile([0.01, 0.99])).to_numpy()
        X = one_hot(d, BASE_NUM, CAT)[0]
        s = dict(contrast=np.zeros(len(d)), group=np.zeros(len(d)))
        for tr, te in study_folds(d.cluster.to_numpy(), 5, SEED):
            codes = pd.factorize(d.cgroup.iloc[tr])[0]
            yc = centred(y[tr], codes)
            s["contrast"][te] = lgb.LGBMRegressor(**{**REG, "objective": contrast_loss(codes)}).fit(X.iloc[tr], yc).predict(X.iloc[te])
            D = pd.get_dummies(d.CCGroup.iloc[tr]).astype(float)
            Dc = D - D.groupby(codes).transform("mean").to_numpy()
            b = dict(zip(D.columns, np.linalg.lstsq(Dc.to_numpy(), yc, rcond=None)[0]))
            s["group"][te] = d.CCGroup.iloc[te].map(b).fillna(0.0)
        s["legume"] = d.cc_legume.fillna(0.5).to_numpy()
        if prior is not None:
            s["prior"] = prior[prior.indicator == ind].set_index("row_id").pred.reindex(d.row_id).to_numpy()
        for _, idx in d.groupby("cgroup").indices.items():
            for i, j in combinations(idx, 2):
                if y[i] == y[j]:
                    continue
                r = dict(indicator=ind, cluster=d.cluster.iat[i], dy=abs(y[i] - y[j]), groups_differ=d.CCGroup.iat[i] != d.CCGroup.iat[j])
                for m, v in s.items():
                    dp = v[i] - v[j]
                    r[m] = np.nan if np.isnan(dp) else 0.5 if abs(dp) < 1e-12 else float((dp > 0) == (y[i] > y[j]))
                allp.append(r)
    P = pd.DataFrame(allp)
    methods = [c for c in ("prior", "contrast", "group", "legume") if c in P]
    rng = np.random.default_rng(SEED)

    def boot(d, m):
        g = d[d[m].notna()].groupby(["indicator", "cluster"])[m].agg(["sum", "size"]).to_numpy()
        W = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=1000)
        a = (W @ g[:, 0]) / (W @ g[:, 1])
        return float(g[:, 0].sum() / g[:, 1].sum()), *np.quantile(a, [0.025, 0.975]), int(g[:, 1].sum()), len(g)
    R = [dict(indicator=i, method=m, **dict(zip(("acc", "lo", "hi", "n_pairs", "n_study"), boot(d, m))))
         for i, d in P.groupby("indicator") for m in methods if d[m].notna().sum() >= 100]
    B = [dict(pairs=lab, threshold=th, method=m, **dict(zip(("acc", "lo", "hi", "n_pairs", "n_study"), boot(Q[Q.dy > th], m))), ties=float((Q[Q.dy > th][m] == 0.5).mean()))
         for lab, Q in (("all", P), ("different cover-crop group", P[P.groups_differ])) for th in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5) for m in methods]
    return pd.DataFrame(R), pd.DataFrame(B)


def main():
    A = pd.read_csv(PROC / "effects.csv", low_memory=False)
    A[CAT] = A[CAT].fillna("Unspecified").astype(str)
    A["mixture"] = (A.cc_ncomp > 1).astype(float).where(A.cc_ncomp.notna())
    C, prop = contrasts(A)
    C.to_csv(RES / "h2h_contrasts.csv", index=False)
    prop.to_csv(RES / "h2h_propensity.csv", index=False)
    S = pd.concat([summary(C).assign(indicators="all"), summary(C[C.indicator != "MinN"]).assign(indicators="without mineral N")])
    S.to_csv(RES / "h2h_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(C.round(3).to_string())
    print(S.round(3).to_string())
    n, e = network(A)
    n.to_csv(RES / "h2h_network_nodes.csv", index=False)
    e.to_csv(RES / "h2h_network_edges.csv", index=False)
    f = RES / "prior_all.csv"
    R, B = ranking(A, pd.read_csv(f) if f.exists() else None)
    R.to_csv(RES / "h2h_ranking.csv", index=False)
    B.to_csv(RES / "h2h_ranking_by_size.csv", index=False)
    print(R.pivot(index="indicator", columns="method", values="acc").round(3).to_string())
    print(B.round(3).to_string())


if __name__ == "__main__":
    main()
