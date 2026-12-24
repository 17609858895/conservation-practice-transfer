"""Paths and seeds shared by all scripts.

Raw data (not redistributed here) are expected in data/raw:
  SoilHealthDB_V1.csv                     https://doi.org/10.6084/m9.figshare.8292176.v8
  SoilHealthDB-V2-v20251110.zip           https://doi.org/10.5281/zenodo.17565204
"""
from __future__ import annotations

import os
import site
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
site.addsitedir(site.getusersitepackages())
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SHDB_RAW", ROOT / "data" / "raw"))
PROC = ROOT / "data"
RES = ROOT / "results"
FIG = ROOT / "figures"
for _p in (PROC, RES, FIG):
    _p.mkdir(exist_ok=True)
SEED = 20261210
N_DEV = 321          # studies 1-321 were in the first release

INDICATORS = ["Yield", "Biomass", "SOC", "TN", "MinN", "P", "K", "pH", "BD", "Aggregation", "SWC", "MBC",
              "Erosion", "Runoff", "Nleaching"]
LABEL = {"Yield": "Crop yield", "Biomass": "Crop biomass", "SOC": "Soil organic C", "TN": "Total N",
         "MinN": "Mineral N", "P": "Extractable P", "K": "Extractable K", "pH": "Soil pH", "BD": "Bulk density",
         "Aggregation": "Aggregate stability", "SWC": "Soil water", "MBC": "Microbial C", "Erosion": "Soil loss",
         "Runoff": "Runoff", "Nleaching": "N leaching"}
