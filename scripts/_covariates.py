"""Covariate sets of the global models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _env import PROC

LOCATION = ["AbsLat", "Latitude", "Longitude", "Elevation"]
CLIMATE = ["MAT", "MAP", "Aridity"]
SOIL = ["Sand", "Silt", "Clay", "SoilpH", "BackgroundSOC", "SoilBD"]
MANAGEMENT = ["is_CC", "is_NT", "is_AF", "is_OF", "is_SR", "is_RT", "TillageDiff", "FertDiff", "RotationDiff", "Nrate"]
COVER = ["has_legume", "has_grass", "is_mix", "CCBiomass", "CC_CN", "cc_legume", "cc_grass", "cc_brassica",
         "cc_woody", "cc_ncomp"]
DESIGN = ["DepthTop", "DepthBottom", "YearsSinceAdoption", "Duration", "SamplingYear"]
BASE_NUM = LOCATION + CLIMATE + SOIL + MANAGEMENT + COVER + DESIGN
CAT = ["CCGroup", "CashGroup", "TillageT", "ControlClass", "TextureClass"]
GRID_SOIL = ["sg_phh2o", "sg_soc", "sg_clay", "sg_sand", "sg_bdod", "sg_nitrogen", "sg_cec"]
WEATHER = ["pw_T", "pw_P", "pw_Tnorm", "pw_Pnorm", "pw_Tanom", "pw_Panom", "pw_Pwarm", "pw_Pcv"]
FULL_NUM = BASE_NUM + GRID_SOIL + WEATHER
GROUPS = {
    "Location": LOCATION, "Climate and weather": CLIMATE + WEATHER,
    "Soil": SOIL + GRID_SOIL + ["TextureClass"],
    "Management": MANAGEMENT + ["TillageT", "CashGroup", "ControlClass"],
    "Cover crop": COVER + ["CCGroup"], "Design and time": DESIGN,
}


def one_hot(d: pd.DataFrame, num, cat, levels=None):
    """Numeric columns (missing values kept) and dummies with fixed levels."""
    X = d[num].astype(float).copy()
    levels = levels or {c: sorted(d[c].unique()) for c in cat}
    extra = {f"{c}={lv}": (d[c] == lv).astype(float) for c in cat for lv in levels[c]}
    return pd.concat([X, pd.DataFrame(extra, index=d.index)], axis=1), levels


def load(full: bool = True, file: str = "effects.csv") -> pd.DataFrame:
    A = pd.read_csv(PROC / file, low_memory=False)
    A[CAT] = A[CAT].fillna("Unspecified").astype(str)
    if full:
        S = pd.read_csv(PROC / "site_covariates.csv")
        A["lat2"], A["lon2"] = A.Latitude.round(2), A.Longitude.round(2)
        A = A.merge(S, on=["lat2", "lon2", "SamplingYear"], how="left")
        for c in FULL_NUM:
            if c not in A:
                A[c] = np.nan
    return A
