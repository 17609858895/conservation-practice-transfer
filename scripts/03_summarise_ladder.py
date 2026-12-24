"""R2, error, interval coverage and confident calls of every prior x evidence tier, with study bootstrap.

Panels (each compares tiers on exactly the same records):
  years  : records with at least one other site-year in their study
  pair   : records with another control group in the same site-year and a further arm on their own control
  full   : records with all three kinds of local evidence
  every  : all records (prior only)
Outputs: results/ladder_metrics.csv, ladder_summary.csv, nearby_metrics.csv; external_metrics.csv and external_summary.csv
         when every tag is an external one
Run: python scripts/03_summarise_ladder.py [tags of the rows files ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import INDICATORS, PROC, RES, SEED  # noqa: E402
from _ladder import TIERS  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PANELS = {"every": ["prior"], "years": ["prior", "year1", "past", "years"],
          "pair": ["prior", "block1", "blocks", "arm1", "arms"],
          "full": ["prior", "years", "blocks", "separate", "arm1", "arms", "all"]}
NEED = {"every": [], "years": ["years"], "pair": ["blocks", "arms"], "full": ["years", "blocks", "arms"]}
MIN_N, MIN_S, NB = 80, 8, 1000


def boot_weights(k, rng):
    return rng.multinomial(k, np.full(k, 1 / k), size=NB).astype(float)


def stats_by_study(y, p, g, k):
    return np.stack([np.bincount(g, w, k) for w in (np.ones_like(y), y, y * y, (y - p) ** 2, np.abs(y - p))], 1)


def r2_from(S):
    n, sy, syy, sse, _ = np.moveaxis(S, -1, 0)
    return 1 - sse / (syy - sy ** 2 / n)


def run(tag, id_study):
    R = pd.read_csv(RES / f"ladder_rows_{tag}.csv.gz")
    R["study"] = R.row_id.map(id_study) if "study" not in R else R.study
    M, D = [], {}
    for ind in INDICATORS:
        d0 = R[R.indicator == ind]
        for panel, tiers in PANELS.items():
            d = d0[np.logical_and.reduce([d0[f"p_{t}"].notna() for t in NEED[panel]] + [np.ones(len(d0), bool)])]
            n1, s1 = len(d) // max(d.rep.nunique(), 1), d.study.nunique()
            if n1 < MIN_N or s1 < MIN_S:
                continue
            g, names = pd.factorize(d.study)
            W = boot_weights(len(names), np.random.default_rng(SEED))
            for t in tiers:
                e = d[f"p_{t}"].notna().to_numpy()                       # 'past' exists for fewer records
                dd, gg = d[e], g[e]
                if len(dd) < MIN_N * d.rep.nunique():
                    continue
                S = stats_by_study(dd.y.to_numpy(), dd[f"p_{t}"].to_numpy(), gg, len(names))
                B = r2_from(W @ S)
                D[(tag, ind, panel, t)] = B
                sd = np.sqrt(dd[f"v_{t}"])
                err = (dd.y - dd[f"p_{t}"]).abs()
                r = dict(tag=tag, indicator=ind, panel=panel, tier=t, n=len(dd) // d.rep.nunique(), studies=dd.study.nunique(),
                         R2=float(r2_from(S.sum(0))), lo=np.quantile(B, .025), hi=np.quantile(B, .975),
                         MAE=float(err.mean()), corr=float(np.corrcoef(dd.y, dd[f"p_{t}"])[0, 1]) if t != "prior" or "mean" not in tag else np.nan)
                for lv, z in ((80, 1.2816), (90, 1.6449)):
                    r[f"cov_norm{lv}"] = float((err <= z * sd).mean())
                    r[f"cov_conf{lv}"] = float((err <= dd[f"q{lv}_{t}"] * sd).mean())
                    r[f"half{lv}"] = float((dd[f"q{lv}_{t}"] * sd).median())
                w = 1 / dd.groupby(["rep", "study"]).y.transform("size")
                r["R2_expected"] = float(1 - dd[f"v_{t}"].mean() / dd.y.var())
                r["sd_pred"] = float(sd.median())
                call = (dd[f"p_{t}"].abs() > 1.2816 * sd) & (dd.y != 0)
                r["called"] = float(call.mean())
                r["called_right"] = float((np.sign(dd.y) == np.sign(dd[f"p_{t}"]))[call].mean()) if call.sum() >= 30 else np.nan
                r["cov_conf90_study"] = float(np.average(err <= dd[f"q90_{t}"] * sd, weights=w))
                r["sign_right"] = float((np.sign(dd.y) == np.sign(dd[f"p_{t}"]))[dd.y != 0].mean())
                M.append(r)
    M = pd.DataFrame(M)
    # medians over indicators with intervals from the study bootstrap
    S = []
    for (panel, t), m in M.groupby(["panel", "tier"]):
        B = np.stack([D[(tag, i, panel, t)] for i in m.indicator])
        md = np.median(B, 0)
        S.append(dict(tag=tag, panel=panel, tier=t, n_ind=len(m), median_R2=m.R2.median(), lo=np.quantile(md, .025), hi=np.quantile(md, .975),
                      min_R2=m.R2.min(), max_R2=m.R2.max(), positive=int((m.lo > 0).sum()),
                      **{c: m[c].median() for c in ("MAE", "R2_expected", "sd_pred", "cov_norm80", "cov_norm90", "cov_conf80", "cov_conf90", "cov_conf90_study", "half90", "called", "called_right", "sign_right")}))
    return M, pd.DataFrame(S), D


def nearby(tag, id_study):
    """Mean response against mean response plus kriged effects of nearby studies, where one lies within 200 km."""
    R = pd.read_csv(RES / f"ladder_rows_{tag}.csv.gz")
    R["study"] = R.row_id.map(id_study)
    out = []
    for ind in INDICATORS:
        d = R[(R.indicator == ind) & (R.km < 200)]
        if d.empty:
            continue
        g, names = pd.factorize(d.study)
        W = boot_weights(len(names), np.random.default_rng(SEED))
        a, b = (stats_by_study(d.y.to_numpy(), d[c].to_numpy(), g, len(names)) for c in ("p_prior", "p_near"))
        k = r2_from(W @ b) - r2_from(W @ a)
        out.append(dict(indicator=ind, n=len(d) // d.rep.nunique(), studies=len(names), prior=float(r2_from(a.sum(0))), near=float(r2_from(b.sum(0))),
                        gain=float(r2_from(b.sum(0)) - r2_from(a.sum(0))), gain_lo=np.quantile(k, .025), gain_hi=np.quantile(k, .975)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    E = pd.read_csv(PROC / "effects.csv", usecols=["row_id", "indicator", "cluster"], low_memory=False).drop_duplicates("row_id")
    ids = E.set_index("row_id").cluster
    tags = sys.argv[1:] or ["mean", "regression", "forest"]
    out = [run(t, ids) for t in tags]
    stem = "external" if all(t.startswith("external") for t in tags) else "ladder"
    pd.concat([o[0] for o in out]).to_csv(RES / f"{stem}_metrics.csv", index=False)
    S = pd.concat([o[1] for o in out])
    S.to_csv(RES / f"{stem}_summary.csv", index=False)
    if "mean" in tags:
        nearby("mean", ids).to_csv(RES / "nearby_metrics.csv", index=False)
    pd.set_option("display.width", 280), pd.set_option("display.max_columns", 40)
    print(S.round(2).to_string())
    M = out[-1][0]
    for p in ("every", "years", "pair", "full"):
        print(p); print(M[M.panel == p].pivot(index="indicator", columns="tier", values="R2").reindex(columns=PANELS[p]).round(2).to_string())
