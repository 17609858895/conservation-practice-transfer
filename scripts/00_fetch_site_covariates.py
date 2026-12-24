"""Gridded soil (SoilGrids 2.0) and monthly weather (NASA POWER) at the study coordinates.

Output: data/raw/site/{soil,weather}/<lat>_<lon>.json.  Existing files are kept, so a stopped run resumes.
Run: python scripts/00_fetch_site_covariates.py weather; python scripts/00_fetch_site_covariates.py soil
The SoilGrids service allows five calls per minute, so the soil run takes about two hours.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import PROC, RAW  # noqa: E402

if __name__ == "__main__":
    which = sys.argv[1]
    out = RAW / "site" / which
    out.mkdir(parents=True, exist_ok=True)
    C = pd.read_csv(PROC / "effects.csv", usecols=["Latitude", "Longitude"]).dropna().round(2).drop_duplicates()
    s = requests.Session()
    for la, lo in C.to_numpy():
        f = out / f"{la:.2f}_{lo:.2f}.json"
        if f.exists():
            continue
        if which == "soil":
            url, wait = "https://rest.isric.org/soilgrids/v2.0/properties/query", 12.5
            p = [("lon", lo), ("lat", la), ("value", "mean")]
            p += [("property", x) for x in ("phh2o", "soc", "clay", "sand", "bdod", "nitrogen", "cec")]
            p += [("depth", x) for x in ("0-5cm", "5-15cm", "15-30cm")]
        else:
            url, wait = "https://power.larc.nasa.gov/api/temporal/monthly/point", 0.6
            p = dict(parameters="T2M,PRECTOTCORR", community="AG", longitude=lo, latitude=la, format="JSON", start=1981, end=2023)
        for _ in range(4):
            try:
                r = s.get(url, params=p, timeout=90)
                if r.status_code == 200:
                    f.write_text(r.text, encoding="utf-8")
                    break
                time.sleep(30 if r.status_code == 429 else 8)
            except requests.RequestException:
                time.sleep(10)
        time.sleep(wait)
