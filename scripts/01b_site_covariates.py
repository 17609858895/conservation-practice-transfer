"""Gridded soil and weather for every site and sampling year -> data/site_covariates.csv

Soil: SoilGrids 2.0 means of 0-5, 5-15 and 15-30 cm weighted by thickness.
Weather (NASA POWER, monthly): mean temperature (deg C) and precipitation (mm) of the sampling year, the 1991-2020
means, the anomalies of the sampling year, precipitation of the six warmest months and the coefficient of variation of
annual precipitation.  Records without a sampling year get the 1991-2020 means and no anomalies.
Run: python scripts/01b_site_covariates.py
"""
from __future__ import annotations

import json
import sys
from calendar import monthrange
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import PROC, RAW  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THICK = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}


def soil(f: Path) -> dict:
    out = {}
    for lay in json.loads(f.read_text(encoding="utf-8"))["properties"]["layers"]:
        v = [(d["values"]["mean"], THICK[d["label"]]) for d in lay["depths"]]
        if all(x is not None for x, _ in v):
            out[f"sg_{lay['name']}"] = sum(x * w for x, w in v) / 30 / lay["unit_measure"]["d_factor"]
    return out


def weather(f: Path) -> pd.DataFrame:
    p = json.loads(f.read_text(encoding="utf-8"))["properties"]["parameter"]
    m = pd.DataFrame({k: pd.Series(v, dtype=float) for k, v in p.items()})
    m = m[[k[4:] != "13" for k in m.index]].replace(-999, np.nan)
    m["year"], m["month"] = m.index.str[:4].astype(int), m.index.str[4:].astype(int)
    m["rain"] = m.PRECTOTCORR * [monthrange(y, k)[1] for y, k in zip(m.year, m.month)]
    warm = m.groupby("month").T2M.mean().nlargest(6).index
    y = m.groupby("year").agg(pw_T=("T2M", "mean"), pw_P=("rain", "sum"))
    y["pw_Pwarm"] = m[m.month.isin(warm)].groupby("year").rain.sum()
    n = y.loc[1991:2020]
    y["pw_Tnorm"], y["pw_Pnorm"], y["pw_Pcv"] = n.pw_T.mean(), n.pw_P.mean(), n.pw_P.std() / n.pw_P.mean()
    y["pw_Tanom"], y["pw_Panom"] = y.pw_T - n.pw_T.mean(), y.pw_P / n.pw_P.mean() - 1
    y.loc[-1] = dict(pw_T=n.pw_T.mean(), pw_P=n.pw_P.mean(), pw_Pwarm=n.pw_Pwarm.mean(), pw_Tnorm=n.pw_T.mean(),
                     pw_Pnorm=n.pw_P.mean(), pw_Pcv=n.pw_P.std() / n.pw_P.mean(), pw_Tanom=np.nan, pw_Panom=np.nan)
    return y


if __name__ == "__main__":
    A = pd.read_csv(PROC / "effects.csv", usecols=["Latitude", "Longitude", "SamplingYear"], low_memory=False)
    A["lat2"], A["lon2"] = A.Latitude.round(2), A.Longitude.round(2)
    K = A[["lat2", "lon2", "SamplingYear"]].dropna(subset=["lat2", "lon2"]).drop_duplicates()
    rows, missing = [], dict(soil=0, weather=0)
    for (la, lo), g in K.groupby(["lat2", "lon2"]):
        f = f"{la:.2f}_{lo:.2f}.json"
        s, w = RAW / "site" / "soil" / f, RAW / "site" / "weather" / f
        so = soil(s) if s.exists() else {}
        we = weather(w) if w.exists() else None
        missing["soil"] += not so
        missing["weather"] += we is None
        for yr in g.SamplingYear:
            k = int(yr) if pd.notna(yr) and we is not None and int(yr) in we.index else -1
            rows.append(dict(lat2=la, lon2=lo, SamplingYear=yr, **so, **(we.loc[k].to_dict() if we is not None else {})))
    S = pd.DataFrame(rows)
    S.to_csv(PROC / "site_covariates.csv", index=False, float_format="%.5g")
    print(len(S), "site-years;", K.groupby(["lat2", "lon2"]).ngroups, "sites; without data:", missing)
    print(S.describe().T.round(2).to_string())
