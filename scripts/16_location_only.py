"""Can a random forest reach its random-split accuracy from the identity of the trial alone?

The forest is refitted with latitude, longitude and sampling year as the only covariates; they carry no information on
soil, climate or management beyond the place and date of the trial.
Output: results/location_only.csv
Run: python scripts/16_location_only.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, RES, SEED  # noqa: E402
from _blup import r2, study_folds  # noqa: E402
from _covariates import load  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

if __name__ == "__main__":
    D = load()
    D = D[D.part == "dev"]
    out = []
    for ind in INDICATORS:
        d = D[D.indicator == ind].reset_index(drop=True)
        X = d[["Latitude", "Longitude", "SamplingYear"]].apply(lambda s: s.fillna(s.median()))
        for unit, c in (("record", "row_id"), ("study", "cluster")):
            y, p = [], []
            for rep in range(3):
                for tr, te in study_folds(d[c].to_numpy(), 5, SEED + rep):
                    lo, hi = d.lnRR.iloc[tr].quantile([0.01, 0.99])
                    m = RandomForestRegressor(250, min_samples_leaf=3, max_features=1.0, random_state=SEED + rep, n_jobs=2)
                    p.append(m.fit(X.iloc[tr], d.lnRR.iloc[tr].clip(lo, hi)).predict(X.iloc[te]))
                    y.append(d.lnRR.iloc[te].clip(lo, hi))
            out.append(dict(indicator=ind, unit=unit, n=len(d), R2=r2(np.concatenate(y), np.concatenate(p))))
    R = pd.DataFrame(out)
    R.to_csv(RES / "location_only.csv", index=False)
    P = R.pivot(index="indicator", columns="unit", values="R2").reindex(INDICATORS)
    print(P.round(2).to_string(), P.median().round(3).to_dict())
