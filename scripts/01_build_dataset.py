"""Build one analysis table from the two public releases of SoilHealthDB.

Source of records : SoilHealthDB-V2 (453 studies); studies 1-321 were already in the first release
                    ("development"), studies 322-567 were added later ("added", external test).
Precision         : V2 stores values to two decimals.  Where a V1 record agrees with the V2 record to
                    that rounding, the unrounded V1 value is used.
Indicators        : assigned from the measured quantity and unit given in the comment columns, not
                    from the column name alone (the nitrogen columns, for example, hold total N,
                    nitrate, ammonium and alkali-hydrolysable N).
Duplicates        : (i) studies entered twice under two numbers are found by shared control-treatment
                    pairs and joined into one study cluster; (ii) repeated entries of one measurement
                    are kept once.
Hierarchy         : study cluster > site-year (coordinates x sampling year) > control group (records
                    that share one control value in one soil layer) > treatment arm.

Outputs: data/effects.csv, data/indicator_summary.csv, results/data_flow.csv,
         results/duplicate_studies.csv, results/quantity_classes.csv
Run: python scripts/01_build_dataset.py
"""
from __future__ import annotations

import io
import re
import sys
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, N_DEV, PROC, RAW, RES  # noqa: E402
import _parse as ps  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ZIP = RAW / "SoilHealthDB-V2-v20251110.zip"
PREFIX = "jianjinshi-SoilHealthDB-V2-09e6810/data/"
V1_TO_V2 = {319: 321, 320: 319, 321: 320}      # three studies were renumbered between releases

# column group -> control, treatment, SD control, SD treatment, unit column, comment column, V1 names
COLS = {
    "Biomass": ("BiomassCash_C", "BiomassCash_T", "BiomCash_C_SD", "BiomCash_T_SD", "1BiomassCash"),
    "Yield": ("Yield_C", "Yield_T", "Yield_C_SD", "Yield_T_SD", "2Yield"),
    "BD": ("BD_C", "BD_T", "BD_C_SD", "BD_T_SD", "3BD"),
    "SOC": ("OC_C", "OC_T", "OC_C_SD", "OC_T_SD", "4OC"),
    "N": ("N_C", "N_T", "N_C_SD", "N_T_SD", "10N"),
    "P": ("P_C", "P_T", "P_C_SD", "P_T_SD", "11P"),
    "K": ("K_C", "K_T", "K_C_SD", "K_T_SD", "12K"),
    "pH": ("pH_C", "pH_T", "pH_C_SD", "pH_T_SD", "13pH"),
    "Aggregation": ("Aggregate_C", "Aggregate_T", "Aggregate_C_SD", "Aggregate_T_SD", "17Aggregate"),
    "Erosion": ("Erosion_C", "Erosion_T", "Erosion_C_SD", "Erosion_T_SD", "22Erosion"),
    "Runoff": ("Runoff_C", "Runoff_T", "Runoff_C_SD", "Runoff_T_SD", "23Runoff"),
    "Leaching": ("Leaching_C", "Leaching_T", "Leaching_C_SD", "Leaching_T_SD", "24Leaching"),
    "SWC": ("SWC_C", "SWC_T", "SWC_C_SD", "SWC_T_SD", "26SWC"),
    "MBC": ("MBC_C", "MBC_T", "MBC_C_SD", "MBC_T_SD", "42MBC"),
}
V1_NAME = {"Aggregate_C": "Aggre_C", "Aggregate_T": "Aggre_T"}
CC_GROUP = {**ps.CC_GROUP, "Brassicaceae": "Brassica", "Lgume": "Legume", "LGB": "Mix_Other"}
CASH_GROUP = {**ps.CASH_GROUP, "ROT": "Rotation", "Wheat-corn": "Rotation", "Corn-soyben": "Rotation",
              "Canola-wheat": "Rotation", "Rotation of more than three": "Rotation", "wheat": "Wheat",
              "Rice": "OtherArable"}


def quantity(group: str, comment, unit, ctrl: float) -> str | None:
    """Indicator name for one record, or None if another quantity was measured."""
    t = comment.strip().lower() if isinstance(comment, str) else ""
    u = unit.strip().lower() if isinstance(unit, str) else ""
    if group == "Biomass":
        bad = u in {"plants_ha", "mm", "nota"} or any(k in t for k in ("population", "height", "npp", "grain"))
        return None if bad else "Biomass"
    if group == "N":
        if any(k in t for k in ("available", "alkali", "dissolved organic")) or t.startswith("an,"):
            return None
        if t.startswith("nh4"):
            return None
        if re.match(r"(no3|nitrate|tin|inorganic|in,|mineral)", t):
            return "MinN"
        return "TN"
    if group == "P":
        total = t.startswith("tp") or "macroorganic" in t or re.match(r"p,\s*(%|g_kg|mg_g)", t)
        return None if total else "P"
    if group == "K":
        total = t.startswith("tk") or re.match(r"k,\s*%", t) or ctrl > 2000
        return None if total else "K"
    if group == "Aggregation":
        bad = any(k in t for k in ("wind erodible", "dsa", "mechanical", "<0.25", "<0.05", "0.25-0.05"))
        return None if bad else "Aggregation"
    if group == "Erosion":
        bad = "fraction" in u or u == "g_kg" or any(k in t for k in ("ratio", "fracion", "fraction"))
        return None if bad else "Erosion"
    if group == "Runoff":
        return None if (u == "fraction" or "total water losses" in t) else "Runoff"
    if group == "Leaching":
        return "Nleaching" if re.match(r"(no3|tn)", t) else None
    if group == "SWC":
        return None if any(k in t for k in ("wfps", "field capacity")) else "SWC"
    if group == "MBC":
        return None if "nmol" in t else "MBC"           # phospholipid fatty acids, not microbial C
    return group


def num(df, c):
    return pd.to_numeric(df[c], errors="coerce")


def restore_precision(v2: pd.DataFrame, v1: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace two-decimal V2 values by the V1 values they were rounded from."""
    v1 = v1.assign(StudyID=v1.StudyID.replace(V1_TO_V2))
    out = {}
    n_restored = 0
    by1 = {s: d for s, d in v1.groupby("StudyID")}
    for g, (c, t, *_rest) in COLS.items():
        C, T = num(v2, c).to_numpy().copy(), num(v2, t).to_numpy().copy()
        c1, t1 = V1_NAME.get(c, c), V1_NAME.get(t, t)
        for s, d2 in v2[v2.StudyID <= N_DEV].groupby("StudyID"):
            if s not in by1:
                continue
            d1 = by1[s]
            a = np.column_stack([num(d1, c1), num(d1, t1)])
            idx = d2.index.to_numpy()
            same = len(d1) == len(d2)
            used = np.zeros(len(a), bool)
            for j, i in enumerate(idx):
                if not np.isfinite(C[i]) or not np.isfinite(T[i]):
                    continue
                cand = [j] if same else np.flatnonzero(~used)
                for k in cand:
                    if abs(a[k, 0] - C[i]) <= 0.00501 and abs(a[k, 1] - T[i]) <= 0.00501:
                        if (a[k, 0], a[k, 1]) != (C[i], T[i]):
                            n_restored += 1
                        C[i], T[i] = a[k]
                        used[k] = True
                        break
        out[c], out[t] = C, T
    return pd.DataFrame(out, index=v2.index), n_restored


def tillage_top(s) -> str:
    if not isinstance(s, str):
        return "Unknown"
    t = s.strip().lower()
    if t in {"nt", "zero tillage"} or t.startswith(("no-till", "no till")):
        return "NT"
    if t == "rt" or any(k in t for k in ("subsoil", "deep till", "chisel", "strip", "reduced", "minimum")):
        return "RT"
    if t == "ct" or any(k in t for k in ("plow", "plough", "conventional", "disk", "ridg", "harrow")):
        return "CT"
    return "Unknown"


def yes_no(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip().str.lower()
    return pd.Series(np.select([t.isin(["no", "n"]), t.isin(["yes", "yse", "y"])], [0.0, 1.0], np.nan), index=s.index)


def context(df: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame({"row_id": np.arange(len(df)), "StudyID": df.StudyID.astype(int)}, index=df.index)
    o["Author"], o["PubYear"] = df.Author_F.astype(str).str.strip(), num(df, "YearPublication")
    o["Country"] = df.Country.replace({"Mlawi": "Malawi"})
    o["Latitude"], o["Longitude"] = num(df, "Latitude"), num(df, "Longitude")
    o["AbsLat"], o["Elevation"] = o.Latitude.abs(), num(df, "Elevation")
    o["SamplingYear"] = num(df, "Sampling_year")
    gt = {(a, b): t for a, b, t in zip(grid.Latitude, grid.Longitude, grid.MAT)}
    gp = {(a, b): p for a, b, p in zip(grid.Latitude, grid.Longitude, grid.MAP)}
    k = list(zip(np.floor(o.Latitude * 2) / 2 + 0.25, np.floor(o.Longitude * 2) / 2 + 0.25))
    o["MAT"] = num(df, "MAT").fillna(num(df, "Tannual")).fillna(pd.Series([gt.get(x, np.nan) for x in k], index=df.index))
    o["MAP"] = num(df, "MAP").fillna(num(df, "Pannual")).fillna(pd.Series([gp.get(x, np.nan) for x in k], index=df.index))
    o["Aridity"] = o.MAP / (o.MAT + 10.0)
    tex = df.Texture.astype(str).str.strip().str.lower()
    cen = tex.map(ps.TEXTURE_CENTROID)
    pick = lambda i: cen.map(lambda v: v[i] if isinstance(v, tuple) else np.nan)  # noqa: E731
    sand, silt = num(df, "SandPerc"), num(df, "SiltPerc")
    clay = num(df, "ClayPerc").fillna((100 - sand - silt).where((100 - sand - silt).between(0, 100)))
    o["Sand"], o["Silt"], o["Clay"] = sand.fillna(pick(0)), silt.fillna(pick(1)), clay.fillna(pick(2))
    o["TextureClass"] = tex.where(tex.isin(list(ps.TEXTURE_CENTROID)), "unknown").replace({"sandy": "sand"})
    o["SoilpH"], o["BackgroundSOC"], o["SoilBD"] = num(df, "SoilpH"), num(df, "BG_SOC"), num(df, "SoilBD")
    dep = df.SamplingDepth.map(ps.parse_depth)
    o["DepthTop"], o["DepthBottom"] = dep.map(lambda v: v[0]), dep.map(lambda v: v[1])
    start, end = num(df, "Start_year"), num(df, "End_Year")
    o["YearsSinceAdoption"] = (o.SamplingYear - start + 1).clip(lower=1)
    o["Duration"] = (end - start + 1).clip(lower=1)
    ct = df.Conservation_t.astype(str).str.replace("_", "-")
    parts = ct.str.split("-")
    for code in ("CC", "NT", "AF", "OF", "SR", "RT"):
        o[f"is_{code}"] = parts.map(lambda p, c=code: float(c in p))
    o["ConservationType"] = ct
    o["Practice"] = np.select([o.is_AF == 1, o.is_OF == 1, o.is_CC == 1, (o.is_NT == 1) | (o.is_RT == 1), o.is_SR == 1],
                              ["Agroforestry", "Organic", "Cover crop", "No/reduced tillage", "Residue return"], "Other")
    o["CCGroup"] = df.CCMiddleGroup.map(CC_GROUP).fillna("Unspecified")
    sp = pd.DataFrame([ps.parse_species(v) for v in df.CoverCrop], index=df.index)
    o = pd.concat([o, sp], axis=1)
    o["Nrate"] = df.Fertilization_T.map(ps.parse_nrate).clip(upper=600)
    o["has_legume"] = o.CCGroup.isin(["Legume", "Mix_LegumeGrass", "LegumeTree"]).astype(float)
    o["has_grass"] = o.CCGroup.isin(["Grass", "Mix_LegumeGrass"]).astype(float)
    o["is_mix"] = o.CCGroup.str.startswith("Mix").astype(float)
    cash = df.GrainMiddleGroup.map(CASH_GROUP)
    o["CashGroup"] = cash.where(cash.notna() | df.GrainMiddleGroup.isna(), "Other").fillna("Unspecified")
    o["TillageT"] = df.Tillage_T.map(tillage_top)
    o["TillageDiff"], o["FertDiff"], o["RotationDiff"] = (yes_no(df[c]) for c in
                                                          ("Tillage_note", "Fertilization_note", "Rotation_note"))
    o["ControlClass"] = df.Conservation_c.map(ps.control_class)
    o["CCBiomass"], o["CC_CN"] = num(df, "CCDryBiomass"), num(df, "CNOfCoverCrop")
    o["nC"], o["nT"] = num(df, "No_C"), num(df, "No_T")
    return o


def sig_digits(v: float) -> int:
    s = f"{v:.6g}".lower().split("e")[0].replace(".", "").replace("-", "").strip("0")
    return len(s)


def study_clusters(L: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Join studies that share distinctive control-treatment pairs (same experiment entered twice)."""
    D = L[~L.indicator.isin(["pH", "BD"]) & (L.ctrl != L.trt)]
    pairs, n = Counter(), Counter()
    # compare at full precision and at the two-decimal precision common to both releases
    for c, t in (("ctrl", "trt"), ("c2", "t2")):
        d = D.assign(c2=D.ctrl.round(2), t2=D.trt.round(2))
        d = d[(d[c].map(sig_digits) >= 3) & (d[t].map(sig_digits) >= 3)]
        m, found = d.drop_duplicates(["StudyID", "indicator", c, t]).groupby("StudyID").size(), Counter()
        for u in d.groupby(["indicator", c, t]).StudyID.unique():
            for a, b in combinations(sorted(u), 2):
                found[(a, b)] += 1
        for k, v in found.items():
            if v > pairs[k]:
                pairs[k] = v
                n[k] = min(m[k[0]], m[k[1]])
    parent = {s: s for s in L.StudyID.unique()}

    def root(s):
        while parent[s] != s:
            s = parent[s]
        return s
    rows = []
    for (a, b), m in sorted(pairs.items(), key=lambda x: -x[1]):
        share = m / n[(a, b)]
        joined = m >= 3 and share >= 0.10
        rows.append(dict(study_a=a, study_b=b, shared_pairs=m, share_of_smaller=round(share, 3), joined=joined))
        if joined:
            ra, rb = root(a), root(b)
            parent[max(ra, rb)] = min(ra, rb)
    return {s: root(s) for s in parent}, pd.DataFrame(rows)


def units(A: pd.DataFrame) -> pd.DataFrame:
    """Site-year (study, place, sampling year) and control group (site-year, soil layer, control value)."""
    A = A.copy()
    yr = A.SamplingYear.fillna(-1).astype(int).astype(str)
    A["siteyear"] = A.cluster.astype(str) + "|" + A["loc"] + "|" + yr
    A["cgroup"] = (A.siteyear + "|" + A.DepthTop.astype(str) + "-" + A.DepthBottom.astype(str) + "|"
                   + A.ctrl.map(lambda v: f"{v:.6g}"))
    A["n_arms"] = A.groupby(["indicator", "cgroup"]).row_id.transform("size")
    return A


def main() -> None:
    v1 = pd.read_csv(RAW / "SoilHealthDB_V1.csv", encoding="latin-1", low_memory=False)
    with zipfile.ZipFile(ZIP) as z:
        v2 = pd.read_csv(io.BytesIO(z.read(PREFIX + "SoilHealthDB_V2.csv")), encoding="latin-1", low_memory=False)
        grid = pd.read_csv(io.BytesIO(z.read(PREFIX + "other_data/summarized_climate.csv")))
    v2 = v2[v2.StudyID.notna()].reset_index(drop=True)
    flow = [dict(step="Records in the second release", dev=int((v2.StudyID <= N_DEV).sum()),
                 added=int((v2.StudyID > N_DEV).sum()), dev_studies=int(v2.StudyID[v2.StudyID <= N_DEV].nunique()),
                 added_studies=int(v2.StudyID[v2.StudyID > N_DEV].nunique()))]
    val, n_rest = restore_precision(v2, v1)
    print("values restored to first-release precision:", n_rest)
    ctx = context(v2, grid)
    rows, classes = [], []
    for g, (c, t, sc, st, p) in COLS.items():
        cu = p + "_units"
        cc = next(x for x in v2.columns if x.startswith(p + "_") and x.lower().endswith("comments"))
        C, T = val[c], val[t]
        ok = (C > 0) & (T > 0)
        q = pd.Series([quantity(g, a, b, x) for a, b, x in zip(v2[cc], v2[cu], C)], index=v2.index)
        classes.append(pd.DataFrame({"group": g, "indicator": q.where(q.notna(), "(excluded)"),
                                     "added": v2.StudyID > N_DEV})[ok])
        d = pd.DataFrame({"row_id": np.arange(len(v2)), "indicator": q, "ctrl": C, "trt": T, "unit": v2[cu]})
        nC, nT = num(v2, "No_C"), num(v2, "No_T")
        d["var_ctrl"] = (num(v2, sc) ** 2 / (nC.where(nC > 0) * C ** 2))
        d["var_trt"] = (num(v2, st) ** 2 / (nT.where(nT > 0) * T ** 2))
        d["pair_all"] = ok
        rows.append(d[ok])
    A = pd.concat(rows, ignore_index=True)
    cl = pd.concat(classes).groupby(["group", "indicator"]).agg(n=("added", "size"), n_added=("added", "sum"))
    cl.to_csv(RES / "quantity_classes.csv")
    print(cl.to_string())

    def count(L, step, study="StudyID"):
        dv = L.StudyID <= N_DEV
        flow.append(dict(step=step, dev=int(dv.sum()), added=int((~dv).sum()),
                         dev_studies=int(L[study][dv].nunique()), added_studies=int(L[study][~dv].nunique())))
    A = A.merge(ctx, on="row_id", how="left")
    count(A, "Control-treatment pairs with positive means, 14 variable groups")
    A = A[A.indicator.notna()]
    count(A, "Pairs whose measured quantity matches one of 15 indicators")
    A["lnRR"] = np.log(A.trt / A.ctrl)
    # a twenty-fold change signals a unit or entry error in a yield or a soil property, whereas losses
    # by runoff, erosion and leaching can fall by more than 95%
    limit = np.where(A.indicator.isin(["Erosion", "Runoff", "Nleaching"]), np.log(1000), np.log(20))
    big = A.lnRR.abs() > limit
    print("outside the plausible range:", A[big].groupby("indicator").StudyID.agg(["size", "unique"]))
    A = A[~big]
    count(A, "Response ratios within the plausible range")
    cluster, dup = study_clusters(A)
    dup.to_csv(RES / "duplicate_studies.csv", index=False)
    print(dup[dup.shared_pairs >= 2].to_string())
    A["cluster"] = A.StudyID.map(cluster)
    A["part"] = np.where(A.StudyID <= N_DEV, "dev", "added")
    # an added study that repeats a development study is not an external test case
    dev_clusters = set(A.cluster[A.part == "dev"])
    ov = A[(A.part == "added") & A.cluster.isin(dev_clusters)]
    print("added studies joined to a development study:", sorted(ov.StudyID.unique()))
    A = A.drop(ov.index)
    # repeated entries of one measurement
    A["loc"] = A.Latitude.round(2).astype(str) + "_" + A.Longitude.round(2).astype(str)
    A["c2"], A["t2"] = A.ctrl.round(2), A.trt.round(2)
    A = A.sort_values("row_id")
    before = len(A)
    rep = A.duplicated(["cluster", "indicator", "ctrl", "trt"]) | A.duplicated(["cluster", "indicator", "c2", "t2"]) \
        & (A.cluster != A.StudyID)
    print("repeated entries by indicator:", rep.groupby(A.indicator).sum().to_dict(), "of", before)
    A["repeat_entry"] = rep
    keep_all = A.copy()                                   # only for the sensitivity analysis: repeats kept, studies apart
    keep_all["cluster"] = keep_all.StudyID
    units(keep_all).drop(columns=["pair_all", "c2", "t2"]).to_csv(PROC / "effects_with_repeats.csv", index=False, encoding="utf-8")
    A = A[~rep]
    count(A, "After joining duplicate studies and removing repeated entries", "cluster")
    A = units(A)
    A = A.drop(columns=["pair_all", "c2", "t2", "repeat_entry"])
    A.to_csv(PROC / "effects.csv", index=False, encoding="utf-8")
    s = A.groupby(["indicator", "part"]).agg(n=("lnRR", "size"), studies=("cluster", "nunique"),
                                             siteyears=("siteyear", "nunique"), cgroups=("cgroup", "nunique"),
                                             mean=("lnRR", "mean"), sd=("lnRR", "std")).unstack()
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reindex(INDICATORS)
    s["share_sd_reported"] = A.groupby("indicator").var_ctrl.apply(lambda x: x.notna().mean())
    s["share_shared_control"] = A.groupby("indicator").n_arms.apply(lambda x: (x > 1).mean())
    s.to_csv(PROC / "indicator_summary.csv")
    pd.DataFrame(flow).to_csv(RES / "data_flow.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(flow).to_string())
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
