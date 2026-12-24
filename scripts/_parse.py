"""Text parsers for texture, cover-crop species, fertiliser rate, depth and control type."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# USDA texture-class centroids (sand, silt, clay %)
TEXTURE_CENTROID = {
    "sand": (92, 5, 3), "sandy": (92, 5, 3), "loamy sand": (82, 12, 6),
    "sandy loam": (65, 25, 10), "loam": (40, 40, 20), "silt loam": (20, 65, 15),
    "silt": (8, 87, 5), "sandy clay loam": (60, 13, 27), "clay loam": (32, 34, 34),
    "silty clay loam": (10, 56, 34), "sandy clay": (52, 6, 42),
    "silty clay": (6, 47, 47), "clay": (20, 20, 60),
}

CC_GROUP = {  # database group -> functional group used here
    "Legume": "Legume", "Rye": "Grass", "Grass": "Grass", "GG": "Grass",
    "Brassica": "Brassica", "Broadleaf": "Broadleaf", "Broadleaf/Brassica": "Brassica",
    "LG": "Mix_LegumeGrass", "LL": "Legume", "BG": "Mix_Other", "LB": "Mix_Other",
    "Mixed": "Mix_Other", "MMT": "Mix_Other", "MOT": "Mix_Other", "MTT": "Mix_Other",
    "Legume_Tree": "LegumeTree", "Legume tree": "LegumeTree", "BroadleafTree": "OtherTree",
    "AVG": "Unspecified", "No": "None", "Weeds": "Weeds", "Not_available": "Unspecified",
}
CASH_GROUP = {
    "Corn": "Maize", "Maize": "Maize", "Soybean": "Soybean", "Wheat": "Wheat",
    "Vegetable": "Vegetable", "Arable": "OtherArable", "Sorghum": "OtherArable",
    "Orchard": "Orchard", "Pasture": "Pasture", "Other": "Other", "AVG": "Rotation",
    "CS": "Rotation", "CSW": "Rotation", "CO": "Rotation", "CW": "Rotation",
    "CWO": "Rotation", "CVO": "Rotation", "CSO": "Rotation", "CV": "Rotation",
    "WO": "Rotation", "WV": "Rotation", "MTT": "Rotation", "MOT": "Rotation",
}


# cover-crop component dictionary: keyword -> (canonical name, family, woody)
SPECIES = [
    ("ryegrass", "Ryegrass", "grass", 0), ("raigrass", "Ryegrass", "grass", 0),
    ("lolium", "Ryegrass", "grass", 0), ("rye", "Rye", "grass", 0),
    ("centeno", "Rye", "grass", 0), ("secale", "Rye", "grass", 0),
    ("triticale", "Triticale", "grass", 0), ("triticosecale", "Triticale", "grass", 0),
    ("wheat", "Wheat", "grass", 0), ("oat", "Oat", "grass", 0), ("barley", "Barley", "grass", 0),
    ("sweetcorn", "Maize", "grass", 0), ("corn", "Maize", "grass", 0), ("maize", "Maize", "grass", 0),
    ("millet", "Millet", "grass", 0), ("sudan", "Sorghum", "grass", 0), ("trudan", "Sorghum", "grass", 0),
    ("sorghum", "Sorghum", "grass", 0), ("brachiaria", "TropicalGrass", "grass", 0),
    ("cynodon", "TropicalGrass", "grass", 0), ("paspalum", "TropicalGrass", "grass", 0),
    ("rhodes", "TropicalGrass", "grass", 0), ("brome", "CoolGrass", "grass", 0),
    ("bluegrass", "CoolGrass", "grass", 0), ("brachypodium", "CoolGrass", "grass", 0),
    ("cereal", "Cereal", "grass", 0), ("grass", "Grass", "grass", 0),
    ("hairy vetch", "HairyVetch", "legume", 0), ("hairy_vetch", "HairyVetch", "legume", 0),
    ("villosa", "HairyVetch", "legume", 0), ("milk vetch", "MilkVetch", "legume", 0),
    ("astragalus", "MilkVetch", "legume", 0), ("crown", "CrownVetch", "legume", 0),
    ("vetch", "Vetch", "legume", 0), ("vtech", "Vetch", "legume", 0), ("vicia", "Vetch", "legume", 0),
    ("crimson", "CrimsonClover", "legume", 0), ("red_clover", "RedClover", "legume", 0),
    ("red clover", "RedClover", "legume", 0), ("sweetclover", "Sweetclover", "legume", 0),
    ("clover", "Clover", "legume", 0), ("trifolium", "Clover", "legume", 0),
    ("alfalfa", "Alfalfa", "legume", 0), ("medicago", "Alfalfa", "legume", 0),
    ("sesbania", "Sesbania", "legume", 1), ("gliricidia", "Gliricidia", "legume", 1),
    ("leucaena", "Leucaena", "legume", 1), ("tephrosia", "Tephrosia", "legume", 1),
    ("acacia", "Acacia", "legume", 1), ("calliandra", "Calliandra", "legume", 1),
    ("senna", "Senna", "legume", 1), ("pigeon", "PigeonPea", "legume", 1),
    ("pigon", "PigeonPea", "legume", 1), ("cajanus", "PigeonPea", "legume", 1),
    ("sunn", "Crotalaria", "legume", 0), ("crotalaria", "Crotalaria", "legume", 0),
    ("mucuna", "Mucuna", "legume", 0), ("stizolobium", "Mucuna", "legume", 0),
    ("velvet", "Mucuna", "legume", 0), ("pueraria", "Pueraria", "legume", 0),
    ("lablab", "Lablab", "legume", 0), ("dolichos", "Lablab", "legume", 0),
    ("cowpea", "Cowpea", "legume", 0), ("soybean", "Soybean", "legume", 0),
    ("mung", "MungBean", "legume", 0), ("lentil", "Lentil", "legume", 0),
    ("faba", "FabaBean", "legume", 0), ("huai", "HuaiBean", "legume", 0),
    ("stylo", "Stylo", "legume", 0), ("centrosema", "Centrosema", "legume", 0),
    ("desmodium", "Desmodium", "legume", 0), ("canavalia", "Canavalia", "legume", 0),
    ("psophocarpus", "Psophocarpus", "legume", 0), ("silverleaf", "Desmodium", "legume", 0),
    ("lupin", "Lupin", "legume", 0), ("pea", "Pea", "legume", 0), ("bean", "Bean", "legume", 0),
    ("legume", "Legume", "legume", 0),
    ("radish", "Radish", "brassica", 0), ("mustard", "Mustard", "brassica", 0),
    ("sinapis", "Mustard", "brassica", 0), ("rapeseed", "Rapeseed", "brassica", 0),
    ("rape", "Rapeseed", "brassica", 0), ("canola", "Rapeseed", "brassica", 0),
    ("colza", "Rapeseed", "brassica", 0), ("turnip", "Turnip", "brassica", 0),
    ("brassica", "Brassica", "brassica", 0),
    ("phacelia", "Phacelia", "forb", 0), ("buckwheat", "Buckwheat", "forb", 0),
    ("sunflower", "Sunflower", "forb", 0), ("chickweed", "Weed", "forb", 0),
    ("weed", "Weed", "forb", 0), ("tree", "Tree", "forb", 1),
]


def parse_species(s) -> dict:
    """Canonical cover-crop composition and functional traits from the free-text label."""
    empty = dict(CCSpeciesClean="Unspecified", cc_legume=np.nan, cc_grass=np.nan,
                 cc_brassica=np.nan, cc_woody=np.nan, cc_ncomp=np.nan)
    if not isinstance(s, str) or s.strip().lower() in {"", "no", "nan", "mixed"}:
        return empty
    t = s.lower()
    found = []
    # one keyword (the first in dictionary order) per mixture component
    for comp in re.split(r"[/+,;]|and|or|-(?=[a-z])", t):
        for kw, canon, fam, woody in SPECIES:
            if kw in comp:
                found.append((canon, fam, woody))
                break
    if not found:
        return {**empty, "CCSpeciesClean": "Other"}
    canon = sorted({f[0] for f in found})
    fams = {f[1] for f in found}
    return dict(CCSpeciesClean="+".join(canon), cc_legume=float("legume" in fams),
                cc_grass=float("grass" in fams), cc_brassica=float("brassica" in fams),
                cc_woody=float(any(f[2] for f in found)), cc_ncomp=float(len(canon)))


def parse_nrate(s) -> float:
    """Mineral N rate (kg N/ha) of the treatment arm from the free-text fertiliser field."""
    if not isinstance(s, str):
        return np.nan
    t = s.strip().lower()
    if t in {"0", "no", "no fertilizer", "no fertilizer applied", "no fertilisation", "none"}:
        return 0.0
    m = re.search(r"c-[\d.]+-n-([\d.]+)-oc", t)            # coded C-x-N-y-OC-z
    if m:
        return float(m.group(1))
    m = re.search(r"([\d.]+)\s*kg\s*(?:of\s*)?n(?![a-z-])", t)   # "150 kg N per ha"
    if m:
        return float(m.group(1))
    m = re.search(r"^([\d.]+)-[\d.]+-[\d.]+\s*kg", t)       # "208-117-74 kg N-P-K"
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"[\d.]+", t)
    if m:
        return float(t)
    return np.nan


def parse_depth(s: str) -> tuple[float, float]:
    if not isinstance(s, str):
        return np.nan, np.nan
    m = re.match(r"^\s*([\d.]+)\s*(?:-to-|-|to)\s*([\d.]+)\s*$", s.replace(" ", ""))
    if not m:
        return np.nan, np.nan
    a, b = float(m.group(1)), float(m.group(2))
    return (a, b) if b >= a else (b, a)


def yes_no(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index)
    out[t.eq("no")] = 0.0
    out[t.eq("yes")] = 1.0
    return out


def control_class(s: str) -> str:
    if not isinstance(s, str):
        return "Unspecified"
    t = s.lower()
    if "natural" in t or "weed" in t or "bush" in t or "grass" in t or "traditional" in t:
        return "NaturalFallow"
    if "bare" in t or "herbicide" in t:
        return "BareFallow"
    if "fallow" in t:
        return "Fallow"
    if "no cover" in t or "no-cover" in t:
        return "NoCover"
    if "maize" in t or "sorghum" in t or "cassava" in t or "woodlot" in t:
        return "SoleCrop"
    return "Other"


