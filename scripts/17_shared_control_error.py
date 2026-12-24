"""How much of the advantage of a shared control is the shared sampling error of the control mean?

Records under one control contain the same error of the measured control mean, so that one of them predicts part of the
error of another and not only its response.  For the indicators with standard deviations from at least five studies, the
sampling variance of ln(control mean) is subtracted from the variance between control groups, and the R2 expected from
one local record is calculated for the measured response and for the response without the error of the control.
Outputs: results/shared_control_error.csv
Run: python scripts/17_shared_control_error.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import RES  # noqa: E402

import pandas as pd  # noqa: E402

if __name__ == "__main__":
    C = pd.read_csv(RES / "check_control.csv")
    C = C[C.studies_sd >= 5]
    out = []
    for _, r in C.iterrows():
        tot = r.arm + r.control_group + r.site_year + r.study
        e = min(r.control_sampling_mean, r.control_group)
        o, s = r.study + r.site_year, r.study + r.site_year + r.control_group
        out.append(dict(indicator=r.indicator, studies_sd=int(r.studies_sd), control_groups_sd=int(r.n_groups_sd), sampling_share=r.control_sampling_mean / r.control_group,
                        measured_other=(o / tot) ** 2, measured_same=(s / tot) ** 2,
                        error_free_other=o ** 2 / (tot * (tot - e)), error_free_same=(s - e) ** 2 / (tot * (tot - e))))
    D = pd.DataFrame(out)
    D["gain_measured"], D["gain_error_free"] = D.measured_same - D.measured_other, D.error_free_same - D.error_free_other
    D.to_csv(RES / "shared_control_error.csv", index=False)
    print(D.round(3).to_string())
    print(D.drop(columns="indicator").median().round(3).to_dict())
