"""What distinguishes two controls of one site-year?

For every site-year with several control groups, the management fields of the control (crop, rotation, tillage, fertilisation,
control practice) and the soil layer are compared between its control groups.  The share of the control-group variance that
remains once each field is given its own level is estimated for crop yield and soil organic C.
Outputs: results/control_differences.csv
Run: python scripts/14_control_differences.py
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, PROC, RAW, RES  # noqa: E402

import pandas as pd  # noqa: E402

FIELDS = {"cash crop": "GrainCrop", "rotation": "Rotation_C", "tillage": "Tillage_C", "fertilisation": "Fertilization_C", "control practice": "Conservation_c"}

if __name__ == "__main__":
    with zipfile.ZipFile(RAW / "SoilHealthDB-V2-v20251110.zip") as z:
        n = next(x for x in z.namelist() if x.endswith("SoilHealthDB_V2.csv"))
        v = pd.read_csv(io.BytesIO(z.read(n)), encoding="latin-1", low_memory=False)
    v = v[v.StudyID.notna()].reset_index(drop=True)
    F = pd.DataFrame({k: v[c].astype(str).str.strip().str.lower() for k, c in FIELDS.items()})
    A = pd.read_csv(PROC / "effects.csv", low_memory=False)
    A = A[A.part == "dev"].join(F, on="row_id")
    A["soil layer"] = A.DepthTop.astype(str) + "-" + A.DepthBottom.astype(str)
    out = []
    for ind in INDICATORS:
        d = A[A.indicator == ind]
        g = d.groupby(["siteyear", "cgroup"])[list(FIELDS) + ["soil layer"]].first()
        k = g.groupby("siteyear").size()
        g = g[g.index.get_level_values(0).isin(k[k > 1].index)]
        u = g.groupby("siteyear").nunique() > 1
        out.append(dict(indicator=ind, siteyears=len(u), **u.mean().to_dict(), any_field=u.any(axis=1).mean(), none=1 - u.any(axis=1).mean()))
    T = pd.DataFrame(out)
    T.to_csv(RES / "control_differences.csv", index=False)
    print(T.round(2).to_string())
    print(T.median(numeric_only=True).round(2).to_dict())
