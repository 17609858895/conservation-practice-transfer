"""How the apparent skill of a global model depends on the unit that is held out.

The same folds are drawn four times with a coarser unit each time: record, control group (all treatments that share a
control), site-year, study.  All records are predicted under every scheme, so the R2 values refer to the same data.
  forest      random forest, 15 indicators, 3 repeats
  benchmark   20 regression algorithms, crop yield, soil organic C and soil water
Outputs: results/holdout_rows_<model>.csv.gz, results/holdout_benchmark.csv
Run: python scripts/04_holdout_units.py forest|lightgbm|benchmark [--workers 3]
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import r2, study_folds  # noqa: E402
from _covariates import CAT, FULL_NUM, load, one_hot  # noqa: E402
from _ladder import model  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
UNITS = {"record": "row_id", "control group": "cgroup", "site-year": "siteyear", "study": "cluster"}


def data(ind):
    d = load()
    d = d[(d.part == "dev") & (d.indicator == ind)].reset_index(drop=True)
    X, _ = one_hot(d, FULL_NUM, CAT)
    return d, X.loc[:, X.nunique(dropna=False) > 1]


def forest(a):
    ind, kind, rep = a
    d, X = data(ind)
    out = []
    for u, c in UNITS.items():
        p, yy = np.zeros(len(d)), np.zeros(len(d))
        for tr, te in study_folds(d[c].to_numpy(), 5, SEED + rep):
            lo, hi = d.lnRR.iloc[tr].quantile([0.01, 0.99])
            p[te] = model(kind, SEED + rep).fit(X.iloc[tr], d.lnRR.iloc[tr].clip(lo, hi)).predict(X.iloc[te])
            yy[te] = d.lnRR.iloc[te].clip(lo, hi)
        out.append(pd.DataFrame(dict(indicator=ind, rep=rep, unit=u, row_id=d.row_id, study=d.cluster, y=yy, p=p)))
    return pd.concat(out)


def algorithms():
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor, RandomForestRegressor)
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    s, j = SEED, 3

    def lin(m):
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold(1e-10), StandardScaler(), m)

    def tree(m):
        return make_pipeline(SimpleImputer(strategy="median"), m)
    return {
        "Partial least squares": lin(PLSRegression(n_components=8)),
        "Ridge": lin(Ridge(alpha=30.0)),
        "Lasso": lin(Lasso(alpha=0.01, max_iter=5000)),
        "Elastic net": lin(ElasticNet(alpha=0.02, l1_ratio=0.5, max_iter=5000)),
        "Bayesian ridge": lin(BayesianRidge()),
        "Huber regression": lin(HuberRegressor(alpha=1.0, max_iter=300)),
        "k-nearest neighbours": lin(KNeighborsRegressor(n_neighbors=25, weights="distance")),
        "Support vector regression": lin(SVR(C=1.0, epsilon=0.05)),
        "Gaussian process": lin(GaussianProcessRegressor(1.0 * RBF(8.0) + WhiteKernel(0.5), normalize_y=True, optimizer=None)),
        "Neural network": lin(MLPRegressor((64, 32), alpha=1e-2, early_stopping=True, max_iter=600, random_state=s)),
        "Decision tree": tree(DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=s)),
        "Random forest": tree(RandomForestRegressor(250, min_samples_leaf=3, max_features=0.33, random_state=s, n_jobs=j)),
        "Extra trees": tree(ExtraTreesRegressor(250, min_samples_leaf=3, max_features=0.33, random_state=s, n_jobs=j)),
        "Bagging": tree(BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), 100, max_samples=0.7, random_state=s, n_jobs=j)),
        "AdaBoost": tree(AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=100, learning_rate=0.3, random_state=s)),
        "Gradient boosting": tree(GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
                                                            max_features=0.3, min_samples_leaf=15, random_state=s)),
        "Histogram boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=15,
                                                            l2_regularization=5.0, random_state=s),
        "XGBoost": xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.7,
                                    min_child_weight=10, reg_lambda=5.0, random_state=s, n_jobs=j, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=15, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=s, n_jobs=j, verbose=-1),
        "CatBoost": cb.CatBoostRegressor(iterations=300, learning_rate=0.05, depth=4, l2_leaf_reg=5.0, random_seed=s, verbose=0,
                                         thread_count=j),
    }


def bench(a):
    ind, names = a
    d, X = data(ind)
    Xv, y, out = X.to_numpy(float), d.lnRR.to_numpy(), []
    from sklearn.base import clone
    A = algorithms()
    for u, c in UNITS.items():
        F = study_folds(d[c].to_numpy(), 5, SEED)
        for nm in names:
            p, yy = np.zeros(len(d)), np.zeros(len(d))
            for tr, te in F:
                lo, hi = np.quantile(y[tr], [0.01, 0.99])
                yy[te] = np.clip(y[te], lo, hi)
                p[te] = np.ravel(clone(A[nm]).fit(Xv[tr], np.clip(y[tr], lo, hi)).predict(Xv[te]))
            out.append(dict(indicator=ind, algorithm=nm, unit=u, R2=r2(yy, p), MAE=float(np.abs(yy - p).mean())))
    return out


if __name__ == "__main__":
    kind, t0 = sys.argv[1], time.time()
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    with ProcessPoolExecutor(nw) as ex:
        if kind == "benchmark":
            nm = list(algorithms())
            jobs = [(i, nm[k::4]) for i in ("Yield", "SOC", "SWC") for k in range(4)]
            R = pd.DataFrame([r for o in ex.map(bench, jobs) for r in o])
            R.to_csv(RES / "holdout_benchmark.csv", index=False)
            T = R.pivot_table(index="algorithm", columns=["indicator", "unit"], values="R2")
            print(T.round(2).to_string())
        else:
            jobs = [(i, kind, r) for r in range(3) for i in INDICATORS]
            O = []
            for a, o in zip(jobs, ex.map(forest, jobs)):
                O.append(o)
                print(a[0], a[2], f"{time.time() - t0:.0f} s", {u: round(r2(g.y, g.p), 2) for u, g in o.groupby("unit", sort=False)}, flush=True)
            pd.concat(O).to_csv(RES / f"holdout_rows_{kind}.csv.gz", index=False, float_format="%.6g")
    print(f"{time.time() - t0:.0f} s")
