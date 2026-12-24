"""Supplementary tables as one workbook.  All values are copied from results/*.csv or counted in data/effects.csv.

Run: python scripts/15_tables.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, LABEL, PROC, RES, ROOT  # noqa: E402
from _covariates import BASE_NUM, CAT, CLIMATE, COVER, DESIGN, GRID_SOIL, LOCATION, MANAGEMENT, SOIL, WEATHER, load  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.cell.rich_text import CellRichText, TextBlock  # noqa: E402
from openpyxl.cell.text import InlineFont  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

OUT = ROOT / "tables"
OUT.mkdir(exist_ok=True)
rd = lambda n: pd.read_csv(RES / n)  # noqa: E731

DEFINITION = {
    "Yield": ("Yield of the cash crop", "Mass per area"),
    "Biomass": ("Above-ground biomass of the cash crop", "Mass per area, per plant or per pot"),
    "SOC": ("Soil organic carbon", "Concentration or stock of the sampled layer"),
    "TN": ("Total soil nitrogen", "Concentration or stock of the sampled layer"),
    "MinN": ("Nitrate or total mineral nitrogen in soil", "Concentration or stock of the sampled layer"),
    "P": ("Extractable (plant-available) phosphorus", "Concentration or stock of the sampled layer"),
    "K": ("Extractable (plant-available) potassium", "Concentration or stock of the sampled layer"),
    "pH": ("Soil pH", "pH units"), "BD": ("Bulk density", "Mass per volume"),
    "Aggregation": ("Water-stable aggregates or mean weight diameter", "Mass fraction or diameter"),
    "SWC": ("Soil water content", "Gravimetric or volumetric content or depth of water"),
    "MBC": ("Microbial biomass carbon", "Concentration or stock of the sampled layer"),
    "Erosion": ("Soil loss by erosion", "Mass per area and time"), "Runoff": ("Surface runoff", "Depth of water per time"),
    "Nleaching": ("Nitrate or total nitrogen leached", "Mass per area and time or concentration in leachate")}
EXCLUDED = {"Biomass": "Plant population, plant height, net primary production, grain", "TN": "Available, alkali-hydrolysable, dissolved organic and ammonium N",
            "MinN": "Ammonium alone", "P": "Total P, particulate P", "K": "Total K", "Aggregation": "Wind-erodible, dry-sieved and micro-aggregate fractions",
            "SWC": "Water-filled pore space, field capacity", "MBC": "Phospholipid fatty acids", "Erosion": "Ratios and nutrient contents of sediment",
            "Runoff": "Runoff fraction, total water loss", "Nleaching": "Organic C, ammonium, phosphorus, drainage volume"}
COV = {
    "AbsLat": ("Absolute latitude", "°"), "Latitude": ("Latitude", "°"), "Longitude": ("Longitude", "°"), "Elevation": ("Elevation", "m"),
    "MAT": ("Mean annual temperature, reported or 0.5° grid", "°C"), "MAP": ("Mean annual precipitation, reported or 0.5° grid", "mm"),
    "Aridity": ("De Martonne index, precipitation/(temperature + 10)", "mm °C−1"), "Sand": ("Sand content", "%"), "Silt": ("Silt content", "%"),
    "Clay": ("Clay content", "%"), "SoilpH": ("Initial soil pH", ""), "BackgroundSOC": ("Initial soil organic C", "%"), "SoilBD": ("Initial bulk density", "g cm−3"),
    "is_CC": ("Practice includes a cover crop", "0/1"), "is_NT": ("Practice includes no-tillage", "0/1"), "is_AF": ("Practice includes agroforestry", "0/1"),
    "is_OF": ("Practice includes organic farming", "0/1"), "is_SR": ("Practice includes residue return", "0/1"), "is_RT": ("Practice includes reduced tillage", "0/1"),
    "TillageDiff": ("Tillage differs between control and treatment", "0/1"), "FertDiff": ("Fertilisation differs between control and treatment", "0/1"),
    "RotationDiff": ("Rotation differs between control and treatment", "0/1"), "Nrate": ("N fertiliser rate of the treatment", "kg N ha−1"),
    "has_legume": ("Cover-crop group with a legume", "0/1"), "has_grass": ("Cover-crop group with a grass", "0/1"), "is_mix": ("Cover-crop mixture", "0/1"),
    "CCBiomass": ("Cover-crop dry biomass", "Mg ha−1"), "CC_CN": ("C:N ratio of the cover crop", ""), "cc_legume": ("Share of legumes among the species", "0–1"),
    "cc_grass": ("Share of grasses among the species", "0–1"), "cc_brassica": ("Share of brassicas among the species", "0–1"),
    "cc_woody": ("Share of woody species", "0–1"), "cc_ncomp": ("Number of cover-crop species", ""), "DepthTop": ("Upper limit of the sampled layer", "cm"),
    "DepthBottom": ("Lower limit of the sampled layer", "cm"), "YearsSinceAdoption": ("Years since the practice was adopted", "yr"),
    "Duration": ("Duration of the experiment", "yr"), "SamplingYear": ("Sampling year", ""), "CCGroup": ("Cover-crop group", "category"),
    "CashGroup": ("Cash-crop group", "category"), "TillageT": ("Tillage of the treatment", "category"), "ControlClass": ("Type of control", "category"),
    "TextureClass": ("Soil texture class", "category"), "sg_phh2o": ("Soil pH, gridded", ""), "sg_soc": ("Soil organic C, gridded", "g kg−1"),
    "sg_clay": ("Clay content, gridded", "%"), "sg_sand": ("Sand content, gridded", "%"), "sg_bdod": ("Bulk density, gridded", "kg dm−3"),
    "sg_nitrogen": ("Total N, gridded", "g kg−1"), "sg_cec": ("Cation exchange capacity, gridded", "cmol(c) kg−1"),
    "pw_T": ("Mean temperature of the sampling year", "°C"), "pw_P": ("Precipitation of the sampling year", "mm"),
    "pw_Tnorm": ("Mean temperature 1991–2020", "°C"), "pw_Pnorm": ("Mean annual precipitation 1991–2020", "mm"),
    "pw_Tanom": ("Temperature anomaly of the sampling year", "°C"), "pw_Panom": ("Relative precipitation anomaly of the sampling year", ""),
    "pw_Pwarm": ("Precipitation of the six warmest months", "mm"), "pw_Pcv": ("Coefficient of variation of annual precipitation", "")}
REG = {"MAT", "MAP", "YearsSinceAdoption", "DepthBottom", "Nrate", "CCGroup"}
PRIOR = {"mean": "Mean response", "regression": "Meta-regression", "forest": "Random forest", "forest_reported": "Random forest, reported covariates only", "lightgbm": "LightGBM"}
PANEL = {"every": "All records", "years": "Records with other site-years", "pair": "Records with other controls and other treatments on their control", "full": "Records with all kinds of local records"}
TIER = {"prior": "None", "year1": "One other site-year", "past": "Earlier site-years", "years": "All other site-years", "block1": "One record, other control",
        "blocks": "All records, other controls", "separate": "All other site-years and controls", "arm1": "One record, same control", "arms": "All records, same control", "all": "All local records"}
UNIT = {"record": "Record", "control group": "Control group", "site-year": "Site-year", "study": "Study"}


def order(d, *cols):
    d = d.copy()
    d["_i"] = d.indicator.map({k: i for i, k in enumerate(INDICATORS)})
    return d.sort_values(["_i", *cols], kind="stable").drop(columns="_i").assign(indicator=lambda q: q.indicator.map(LABEL))


def t1():
    A = pd.read_csv(PROC / "effects.csv", low_memory=False)
    M = rd("mean_response.csv").set_index(["indicator", "part"])
    rows = []
    for i in INDICATORS:
        r = {"Indicator": LABEL[i], "Definition": DEFINITION[i][0], "Unit": DEFINITION[i][1], "Quantities not included": EXCLUDED.get(i, "")}
        for part, lab in (("dev", "first release"), ("added", "added studies")):
            d = A[(A.indicator == i) & (A.part == part)]
            r.update({f"Records, {lab}": len(d), f"Studies, {lab}": d.cluster.nunique(), f"Site-years, {lab}": d.siteyear.nunique(), f"Control groups, {lab}": d.cgroup.nunique(),
                      f"Mean response, {lab}": M["mean"].get((i, part), np.nan), f"Standard error, {lab}": M["se"].get((i, part), np.nan)})
        r["Share of records with reported standard deviation"] = float(A[A.indicator == i].var_ctrl.notna().mean())
        rows.append(r)
    return pd.DataFrame(rows)


def t2():
    A = pd.read_csv(PROC / "effects.csv", low_memory=False)
    g = A.groupby("cluster")
    o = g.agg(numbers=("StudyID", lambda s: ", ".join(str(int(v)) for v in sorted(s.unique()))), a=("Author", "first"), y=("PubYear", "first"), c=("Country", lambda s: ", ".join(sorted(s.dropna().unique()))),
              part=("part", "first"), la=("Latitude", "mean"), lo=("Longitude", "mean"), n=("row_id", "size"),
              ind=("indicator", lambda s: ", ".join(LABEL[i] for i in INDICATORS if i in set(s))), pr=("Practice", lambda s: ", ".join(sorted(s.unique())))).reset_index(drop=True)
    o["a"] = o.a.str.replace(r"\s+", " ", regex=True).replace("nan", "")
    o["part"] = o.part.map({"dev": "First release", "added": "Added"})
    o["y"] = o.y.map(lambda v: int(v) if pd.notna(v) else None)
    o.columns = ["Study number in SoilHealthDB", "First author", "Year of publication", "Country", "Data set", "Latitude (°)", "Longitude (°)", "Response ratios", "Indicators", "Practices"]
    return o.round(3)


def t3():
    T = order(rd("control_differences.csv"))
    return T[["indicator", "siteyears", "soil layer", "fertilisation", "cash crop", "rotation", "tillage", "control practice", "any_field"]].rename(columns={
        "indicator": "Indicator", "siteyears": "Site-years with several control groups", "soil layer": "Soil layer", "fertilisation": "Fertilisation", "cash crop": "Cash crop",
        "rotation": "Rotation", "tillage": "Tillage", "control practice": "Control practice", "any_field": "Any of these"})


def t4():
    D = load().drop_duplicates("row_id")
    grp = [("Location", LOCATION), ("Climate", CLIMATE), ("Weather", WEATHER), ("Soil", SOIL + ["TextureClass"] + GRID_SOIL),
           ("Management", MANAGEMENT + ["CashGroup", "TillageT", "ControlClass"]), ("Cover crop", COVER + ["CCGroup"]), ("Sampling and time", DESIGN)]
    src = lambda v: "SoilGrids 2.0" if v in GRID_SOIL else "NASA POWER" if v in WEATHER else "SoilHealthDB"  # noqa: E731
    rows = []
    for g, vs in grp:
        for v in vs:
            miss = D[v].isin(["Unspecified", "unknown", "Unknown", "nan"]) if v in CAT else D[v].isna()
            rows.append({"Group": g, "Covariate": COV[v][0], "Unit": COV[v][1], "Source": src(v), "Share of records with a value": float(1 - miss.mean()), "In the meta-regression": "Yes" if v in REG or v.startswith("is_") else "No"})
    assert len(rows) == len(BASE_NUM) + len(CAT) + len(GRID_SOIL) + len(WEATHER)
    return pd.DataFrame(rows)


def t5a():
    M = order(rd("holdout_metrics.csv"))
    M["unit"] = pd.Categorical(M.unit, list(UNIT))
    M = M.sort_values(["unit"], kind="stable")
    M["k"] = M.indicator.map({LABEL[i]: j for j, i in enumerate(INDICATORS)})
    M = M.sort_values(["k", "unit"]).drop(columns="k")
    M["unit"] = M.unit.map(UNIT)
    return M.rename(columns={"indicator": "Indicator", "unit": "Unit withheld", "n": "Records", "R2": "R2", "lo": "R2, 2.5%", "hi": "R2, 97.5%", "MAE": "Mean absolute error"})


def t5b():
    B = rd("holdout_benchmark.csv")
    B = order(B[B.indicator.isin(INDICATORS)])
    P = B.pivot_table(index=["indicator", "algorithm"], columns="unit", values="R2", sort=False)[list(UNIT)].reset_index()
    return P.rename(columns={"indicator": "Indicator", "algorithm": "Algorithm", **{k: f"R2, {v.lower()} withheld" for k, v in UNIT.items()}})


def t5c():
    P = order(rd("location_only.csv")).pivot_table(index=["indicator", "n"], columns="unit", values="R2", sort=False).reset_index()
    M = rd("holdout_metrics.csv").pivot(index="indicator", columns="unit", values="R2")
    M.index = M.index.map(LABEL)
    for u in ("record", "study"):
        P[f"All covariates, R2, {u} withheld"] = P.indicator.map(M[u])
    P = P[["indicator", "n", "All covariates, R2, record withheld", "record", "All covariates, R2, study withheld", "study"]]
    return P.rename(columns={"indicator": "Indicator", "n": "Records", "record": "Coordinates and year, R2, record withheld", "study": "Coordinates and year, R2, study withheld"})


SETTINGS = [
    ("Partial least squares", "8 components"), ("Ridge", "Penalty 30"), ("Lasso", "Penalty 0.01"), ("Elastic net", "Penalty 0.02, share of the L1 penalty 0.5"),
    ("Bayesian ridge", "Default priors"), ("Huber regression", "Penalty 1"), ("k-nearest neighbours", "25 neighbours, weighted by inverse distance"),
    ("Support vector regression", "Radial kernel, C = 1, epsilon = 0.05"), ("Gaussian process", "Radial kernel with length scale 8, noise variance 0.5, normalised response"),
    ("Neural network", "Two hidden layers with 64 and 32 units, penalty 0.01, early stopping"), ("Decision tree", "Maximum depth 5, at least 20 records per leaf"),
    ("Random forest", "250 trees, at least 3 records per leaf, one third of the covariates per split"), ("Extra trees", "250 trees, at least 3 records per leaf, one third of the covariates per split"),
    ("Bagging", "100 trees, at least 5 records per leaf, 70% of the records per tree"), ("AdaBoost", "100 trees with maximum depth 4, learning rate 0.3"),
    ("Gradient boosting", "200 trees with maximum depth 3, learning rate 0.05, 80% of the records and 30% of the covariates, at least 15 records per leaf"),
    ("Histogram boosting", "200 trees with 8 leaves, learning rate 0.05, L2 penalty 5, at least 15 records per leaf"),
    ("XGBoost", "300 trees with maximum depth 3, learning rate 0.03, 80% of the records and 70% of the covariates per tree, minimum child weight 10, L2 penalty 5"),
    ("LightGBM", "300 trees with 8 leaves, learning rate 0.03, 80% of the records and 70% of the covariates per tree, at least 15 records per leaf, L2 penalty 5"),
    ("CatBoost", "300 trees with depth 4, learning rate 0.05, L2 penalty 5")]


def t5d():
    accept = {"Histogram boosting", "XGBoost", "LightGBM", "CatBoost"}
    linear = [a for a, _ in SETTINGS[:10]]
    assert {a for a, _ in SETTINGS} == set(rd("holdout_benchmark.csv").algorithm)
    prep = lambda a: ("Missing values accepted" if a in accept else "Median imputation, indicators of missing values, standardisation" if a in linear else "Median imputation")  # noqa: E731
    return pd.DataFrame([{"Algorithm": a, "Settings": t, "Missing values and scaling": prep(a)} for a, t in SETTINGS])


def t6a():
    V = order(rd("variance_components.csv"))
    P = rd("variance_place.csv").set_index("indicator")
    P.index = P.index.map(LABEL)
    o = V[["indicator", "n", "studies", "total"]].copy()
    for c, n in (("study", "Study"), ("site-year", "Site-year"), ("control group", "Control group"), ("treatment", "Treatment")):
        o[f"Share {n.lower()}"], o[f"Share {n.lower()}, 2.5%"], o[f"Share {n.lower()}, 97.5%"] = V[c], V[f"{c}_lo"], V[f"{c}_hi"]
    for c, n in (("study", "study"), ("place", "site within study"), ("year", "year"), ("control_group", "control group"), ("treatment", "treatment")):
        o[f"Five components: {n}"] = o.indicator.map(P[c])
    return o.rename(columns={"indicator": "Indicator", "n": "Records", "studies": "Studies", "total": "Total variance"})


def t6b():
    D = order(rd("design_siteyears_needed.csv"))
    P = rd("variance_place.csv").set_index("indicator")
    P.index = P.index.map(LABEL)
    Q = rd("design_published.csv").set_index("indicator")
    Q.index = Q.index.map(LABEL)
    cap = lambda s: s.map(lambda v: "> 100" if v > 100 else round(float(v), 1))  # noqa: E731
    o = pd.DataFrame({"Indicator": D.indicator, "Years, 1 control, 1 treatment": D.one_control, "2.5%": D.one_control_lo, "97.5%": cap(D.one_control_hi),
                      "Years, 1 control, 4 treatments": D.one_control_four_treatments, "Years, 2 controls": D.two_controls, "Years, 4 controls": D.four_controls})
    for c, n in (("need_1_1", "1 control, 1 treatment"), ("need_1_4", "1 control, 4 treatments"), ("need_2_1", "2 controls"), ("need_4_1", "4 controls")):
        o[f"With sites within studies: {n}"] = o.Indicator.map(P[c])
    for c, n in (("site_years", "Median site-years of published studies"), ("controls", "Median controls per site-year"), ("treatments", "Median treatments per control"),
                 ("reliability", "Median reliability of published studies"), ("share_above", "Share of studies with reliability of at least 0.7")):
        o[n] = o.Indicator.map(Q[c])
    return o


def ladder(f, tags):
    M = rd(f)
    M = M[M.tag.isin(tags)].copy()
    M["_t"], M["_p"], M["_e"] = M.tag.map({k: i for i, k in enumerate(tags)}), M.panel.map({k: i for i, k in enumerate(PANEL)}), M.tier.map({k: i for i, k in enumerate(TIER)})
    M = order(M.sort_values(["_t", "_p"]), "_t", "_p", "_e")
    M = M.assign(tag=M.tag.str.replace("external_", "").map(PRIOR), panel=M.panel.map(PANEL), tier=M.tier.map(TIER))
    return M[["indicator", "tag", "panel", "tier", "n", "studies", "R2", "lo", "hi", "MAE", "cov_norm80", "cov_norm90", "cov_conf80", "cov_conf90", "sd_pred", "called", "called_right"]].rename(columns={
        "indicator": "Indicator", "tag": "Prediction without local records", "panel": "Records tested", "tier": "Local records used", "n": "Records", "studies": "Studies", "lo": "R2, 2.5%", "hi": "R2, 97.5%",
        "MAE": "Mean absolute error", "cov_norm80": "Coverage, 80% interval", "cov_norm90": "Coverage, 90% interval", "cov_conf80": "Coverage, 80% conformal interval",
        "cov_conf90": "Coverage, 90% conformal interval", "sd_pred": "Median standard deviation of prediction", "called": "Share of 80% intervals excluding zero", "called_right": "Share of these with the predicted sign"})


def t8():
    T = order(rd("check_place_year.csv"))
    T["records"] = T.records.map({"here": "Other years at the same site", "away": "Other sites of the study"})
    P = T.assign(tier=np.where(T.tier == "none", "R2 without local records", "R2 with these records")).pivot_table(index=["records", "indicator", "n", "studies"], columns="tier", values="R2", sort=False).reset_index()
    P = P[["indicator", "records", "n", "studies", "R2 without local records", "R2 with these records"]].sort_values("records", kind="stable")
    return P.rename(columns={"indicator": "Indicator", "records": "Local records", "n": "Records", "studies": "Studies"})


def t9a():
    S = order(rd("added_shift.csv"))
    S["data"] = S.data.map({"all practices": "All practices", "cover crops only": "Cover crops"})
    return S.rename(columns={"indicator": "Indicator", "data": "Practices", "first": "Mean, first release", "first_se": "Standard error, first release", "first_studies": "Studies, first release",
                             "added": "Mean, added studies", "added_se": "Standard error, added studies", "added_studies": "Studies, added", "diff": "Difference", "z": "Difference/standard error"})


def summary():
    M = pd.concat([rd("ladder_summary.csv").assign(data="Cross-validation, first release"), rd("external_summary.csv").assign(data="Added studies")])
    M = M[M.panel.isin(["every", "years", "pair"])]
    M["_t"], M["_p"], M["_e"] = M.tag.str.replace("external_", "").map({k: i for i, k in enumerate(PRIOR)}), M.panel.map({k: i for i, k in enumerate(PANEL)}), M.tier.map({k: i for i, k in enumerate(TIER)})
    M = M.sort_values(["data", "_t", "_p", "_e"], ascending=[False, True, True, True], kind="stable")
    M = M.assign(tag=M.tag.str.replace("external_", "").map(PRIOR), panel=M.panel.map(PANEL), tier=M.tier.map(TIER))
    return M[["data", "tag", "panel", "tier", "n_ind", "median_R2", "lo", "hi", "R2_expected", "MAE", "cov_norm80", "cov_norm90", "cov_conf80", "cov_conf90"]].rename(columns={
        "data": "Data", "tag": "Prediction without local records", "panel": "Records tested", "tier": "Local records used", "n_ind": "Indicators", "median_R2": "Median R2", "lo": "Median R2, 2.5%", "hi": "Median R2, 97.5%",
        "R2_expected": "Median R2 expected from the variance components", "MAE": "Median mean absolute error", "cov_norm80": "Median coverage, 80% interval", "cov_norm90": "Median coverage, 90% interval",
        "cov_conf80": "Median coverage, 80% conformal interval", "cov_conf90": "Median coverage, 90% conformal interval"})


def t6c():
    D = order(rd("shared_control_error.csv"))
    return D.rename(columns={"indicator": "Indicator", "studies_sd": "Studies with standard deviations", "control_groups_sd": "Control groups with standard deviations", "sampling_share": "Sampling variance/variance between control groups",
                             "measured_other": "Expected R2, measured response, other control", "measured_same": "Expected R2, measured response, same control",
                             "error_free_other": "Expected R2, response without control error, other control", "error_free_same": "Expected R2, response without control error, same control",
                             "gain_measured": "Gain, measured response", "gain_error_free": "Gain, response without control error"})


def t8b():
    D = rd("check_distance.csv")
    D["Distance between studies (km)"] = [f"{int(a):,}–{int(b):,}" if b < 20000 else f"> {int(a):,}" for a, b in zip(D.lo_km, D.hi_km)]
    return D[["Distance between studies (km)", "pairs", "corr", "corr_no_yield", "null_lo", "null_hi", "p"]].rename(columns={
        "pairs": "Pairs of studies", "corr": "Correlation of study effects", "corr_no_yield": "Correlation without crop yield", "null_lo": "Random relocation, 2.5%", "null_hi": "Random relocation, 97.5%", "p": "One-sided probability"}).astype({"Pairs of studies": int})


def t8c():
    D = order(rd("nearby_metrics.csv"))
    return D.rename(columns={"indicator": "Indicator", "n": "Records", "studies": "Studies", "prior": "R2, mean response", "near": "R2, interpolated study effects", "gain": "Gain in R2", "gain_lo": "Gain, 2.5%", "gain_hi": "Gain, 97.5%"})


def t9d():
    D = rd("added_sites.csv").set_index("part")
    L = {"PubYear_median": "Year of publication, median", "MAP_median": "Annual precipitation (mm), median", "MAT_median": "Mean annual temperature (°C), median", "BackgroundSOC_median": "Initial soil organic C (%), median of reported values",
         "YearsSinceAdoption_median": "Years since adoption, median", "China": "Studies in China, share", "USA": "Studies in the USA, share", "Cover crop": "Studies of cover crops, share", "Organic": "Studies of organic farming, share",
         "No/reduced tillage": "Studies of no or reduced tillage, share", "Residue return": "Studies of residue return, share", "Agroforestry": "Studies of agroforestry, share", "Other": "Studies of other practices, share"}
    return pd.DataFrame([{"Property of the studies": v, "First release": float(np.nan_to_num(D.loc["dev", k])), "Added studies": float(np.nan_to_num(D.loc["added", k]))} for k, v in L.items()])


def t9e():
    D = order(rd("added_adjusted.csv"))
    D["adjusted_for"] = D.adjusted_for.map(lambda v: v[0].upper() + v[1:])
    return D.rename(columns={"indicator": "Indicator", "adjusted_for": "Adjusted for", "difference": "Added studies minus first release", "se": "Standard error"})


def t9b():
    R = rd("added_rainfall.csv")
    R = order(R)
    R["part"] = R.part.map({"dev": "First release", "added": "Added studies", "both": "All studies"})
    R["precipitation"] = R.precipitation.map({"below 600 mm": "Below 600 mm", "600 mm and above": "600 mm and above"})
    return R.rename(columns={"indicator": "Indicator", "part": "Data set", "precipitation": "Annual precipitation", "n": "Records", "studies": "Studies", "mean": "Mean response", "se": "Standard error"})


def t10a():
    H = rd("h2h_contrasts.csv")
    H["indicator"] = H.indicator.map(LABEL)
    H["lever"] = H.lever.str.replace(" vs ", " against ")
    return H.rename(columns={"lever": "Contrast", "indicator": "Indicator", "within": "Same control", "within_se": "Same control, standard error", "within_lo": "Same control, 2.5%", "within_hi": "Same control, 97.5%",
                             "within_groups": "Control groups with both types", "within_studies": "Studies with both types", "subgroup": "Subgroup analysis", "subgroup_se": "Subgroup analysis, standard error",
                             "between_records": "Records with one type", "between_studies": "Studies with one type", "dml": "Double machine learning", "dml_se": "Double machine learning, standard error",
                             "dml_min": "Double machine learning, lowest of nine divisions", "dml_max": "Double machine learning, highest of nine divisions", "overlap": "Share of records with probability 0.1–0.9", "z_subgroup": "z, subgroup against same control", "z_dml": "z, double machine learning against same control"})


def t10b():
    R = rd("h2h_ranking_by_size.csv")
    R["method"] = R.method.map({"contrast": "Gradient boosting on differences within controls", "group": "Regression on cover-crop group", "legume": "Higher share of legumes"})
    R["pairs"] = R.pairs.map({"all": "All pairs", "different cover-crop group": "Pairs with different cover-crop groups"})
    return R.rename(columns={"pairs": "Treatments compared", "ties": "Share of pairs with equal prediction", "threshold": "Minimum difference in log response ratio", "method": "Rule", "acc": "Share ordered correctly", "lo": "2.5%", "hi": "97.5%", "n_pairs": "Pairs", "n_study": "Combinations of study and indicator"})


def t11():
    S = rd("sensitivity.csv")
    S = order(S)
    S["data"] = S.data.map({"all": "All records", "no agroforestry": "Without agroforestry", "cover crops only": "Cover crops only", "repeats kept": "Repeated entries kept"})
    S["test"] = [("Random forest, " + {"record": "records withheld", "study": "studies withheld"}[t]) if p == "holdout" else f"Mean response, {TIER[t][0].lower() + TIER[t][1:]}" for p, t in zip(S.panel, S.tier)]
    P = S.pivot_table(index=["indicator", "test"], columns="data", values="R2", sort=False).reset_index()
    return P[["indicator", "test"] + [c for c in ("All records", "Without agroforestry", "Cover crops only", "Repeated entries kept") if c in P]].rename(columns={"indicator": "Indicator", "test": "Prediction and local records"})


SHEETS = [
    ("Table S1", "Indicators, measured quantities and numbers of records.", t1),
    ("Table S2", "Field studies used in the analysis.", t2),
    ("Table S3", "Share of site-years in which control groups differ in management.", t3),
    ("Table S4", "Covariates of the global models.", t4),
    ("Table S5a", "Accuracy of the random forest for four units withheld.", t5a),
    ("Table S5b", "Accuracy of 20 algorithms for four units withheld.", t5b),
    ("Table S5c", "Accuracy of the forest with coordinates and sampling year only.", t5c),
    ("Table S5d", "Settings of the 20 algorithms.", t5d),
    ("Table S6a", "Variance components of the log response ratio.", t6a),
    ("Table S6b", "Years needed for a reliability of 0.7 and published designs.", t6b),
    ("Table S6c", "Sampling error of the control and value of one record.", t6c),
    ("Table S7a", "Median accuracy and interval coverage over the indicators.", summary),
    ("Table S7b", "Accuracy and interval coverage for each indicator.", lambda: ladder("ladder_metrics.csv", list(PRIOR))),
    ("Table S8a", "Value of other years at the same site and other sites.", t8),
    ("Table S8b", "Correlation between study effects by distance.", t8b),
    ("Table S8c", "Interpolation of study effects within 200 km.", t8c),
    ("Table S9a", "Mean responses in the first release and the added studies.", t9a),
    ("Table S9b", "Responses to cover crops by annual precipitation.", t9b),
    ("Table S9c", "Accuracy and interval coverage in the added studies.", lambda: ladder("external_metrics.csv", ["external_mean", "external_regression", "external_forest"])),
    ("Table S9d", "Conditions of the studies in the two sets.", t9d),
    ("Table S9e", "Difference between the two sets after adjustment for one property.", t9e),
    ("Table S10a", "Contrasts under the same control and between studies.", t10a),
    ("Table S10b", "Share of treatment pairs ordered correctly in withheld studies.", t10b),
    ("Table S11", "Accuracy for subsets of the data.", t11),
]
F = "Times New Roman"
THIN, MED = Side(style="thin", color="000000"), Side(style="medium", color="000000")


def rich(t, bold=False):
    parts = re.split(r"(\bR2\b|−1|−3)", t) if re.search(r"\bR2\b|[A-Za-z)]−[13]", t) else [t]
    if len(parts) == 1:
        return t
    f = lambda **k: InlineFont(rFont=F, sz=11, b=bold, color="000000", **k)  # noqa: E731
    out = []
    for x in filter(None, parts):
        if x == "R2":
            out += [TextBlock(f(i=True), "R"), TextBlock(f(vertAlign="superscript"), "2")]
        else:
            out.append(TextBlock(f(vertAlign="superscript") if x in ("−1", "−3") else f(), x))
    return CellRichText(*out)


def write(sheets, path):
    wb = Workbook()
    wb.remove(wb.active)
    for name, cap, fn in sheets:
        d = fn()
        w = wb.create_sheet(name)
        w["A1"] = rich(f"{name}. {cap}", True)
        w["A1"].font = Font(name=F, size=11, bold=True, color="000000")
        for j, h in enumerate(d.columns, 1):
            c = w.cell(3, j, rich(str(h), True))
            c.font, c.border = Font(name=F, size=11, bold=True, color="000000"), Border(top=MED, bottom=THIN)
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for i, row in enumerate(d.itertuples(index=False), 4):
            for j, v in enumerate(row, 1):
                v = None if (not isinstance(v, str) and pd.isna(v)) else v.item() if isinstance(v, np.generic) else v
                c = w.cell(i, j, rich(v) if isinstance(v, str) else v)
                c.font = Font(name=F, size=11, color="000000")
                if isinstance(v, float):
                    c.number_format = "0.000" if abs(v) < 20 else "0.0"
                if i == len(d) + 3:
                    c.border = Border(bottom=MED)
        for j, h in enumerate(d.columns, 1):
            L = max([len(str(h)) / (2.4 if len(str(h)) > 18 else 1)] + [len(v) for v in d.iloc[:, j - 1].head(500) if isinstance(v, str)] + [9])
            w.column_dimensions[get_column_letter(j)].width = min(70, L * 1.0 + 2)
        w.row_dimensions[3].height = 62 if any(len(str(h)) > 30 for h in d.columns) else 32
        w.freeze_panes = "B4"
        print(name, d.shape)
    wb.properties.creator = wb.properties.lastModifiedBy = "Chong Liu"
    wb.properties.title = "Supplementary tables"
    wb.save(path)


if __name__ == "__main__":
    ok = []
    for s in SHEETS:
        try:
            s[2]()
            ok.append(s)
        except FileNotFoundError as e:
            print("missing input:", s[0], Path(str(e.filename)).name)
    write(ok, OUT / "Supplementary_Tables.xlsx")
