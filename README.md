# Transfer of field-trial responses to conservation practices

Code and result tables for

> **Local records under a shared control predict crop and soil responses to conservation practices better than global models**

The study asks what makes the response to cover crops, organic farming, reduced tillage, residue return and agroforestry predictable in a field study that a model has not seen. Site covariates are compared with local records from other years, from other controls and under the same control, for 15 crop and soil indicators.

## Data

The field data are not redistributed here. Download them from the original repositories into `data/raw/`.

| Source | File |
|---|---|
| SoilHealthDB, first release, https://doi.org/10.6084/m9.figshare.8292176.v8 | `SoilHealthDB_V1.csv` |
| SoilHealthDB, second release, https://doi.org/10.5281/zenodo.17565204 | `SoilHealthDB-V2-v20251110.zip` |

Gridded soil properties (SoilGrids 2.0) and monthly weather (NASA POWER) are requested for the study coordinates by `00_fetch_site_covariates.py`. The soil service allows five calls per minute, so this step takes about two hours.
The map in Fig. 1 needs the Natural Earth 1:50m land polygons (`ne_50m_land.geojson`) in `figures/basemap/`.

## Run order

Run all scripts from the repository root with Python 3.12 and the packages in `requirements.txt`.

| Step | Script | Content |
|---|---|---|
| 1 | `01_build_dataset.py` | Response ratios, indicators, duplicates, site-years and control groups |
| 2 | `00_fetch_site_covariates.py weather`, `00_fetch_site_covariates.py soil`, `01b_site_covariates.py` | Site covariates |
| 3 | `04_holdout_units.py forest`, `04_holdout_units.py benchmark`, `09_summarise_holdout.py`, `16_location_only.py` | Accuracy with records, control groups, site-years or studies withheld |
| 4 | `02_local_evidence.py <mean, regression, forest_reported, forest, lightgbm>`, `03_summarise_ladder.py` | Prediction in withheld studies with and without local records |
| 5 | `07_checks.py`, `12_place_or_year.py`, `13_place_level.py`, `14_control_differences.py`, `17_shared_control_error.py`, `10_sensitivity.py` | Learning curve, distance, sampling error, sites and years, differences between controls, part of the value of a shared control that is its error, subsets |
| 6 | `08_design.py`, `08_design.py --published` | Variance components, reliability and years needed in a trial |
| 7 | `06_external.py <mean, regression, forest>`, `03_summarise_ladder.py external_mean external_regression external_forest`, `11_added_shift.py` | Test on the studies added in the second release |
| 8 | `05_head_to_head.py` | Contrasts between practices within trials and between studies |
| 9 | `fig1.py` to `fig7.py`, `figS.py`, `15_tables.py` | Figures and supplementary tables |

## Contents

- `scripts/` analysis and figure code. `_blup.py` holds the nested random-effects model (restricted maximum likelihood, best linear unbiased prediction from local records), `_ladder.py` the validation, `_covariates.py` the covariates and `_parse.py` the assignment of measured quantities to indicators
- `results/` accuracy tables, variance components and effect estimates

## Main result files

- `results/holdout_metrics.csv`, `holdout_benchmark.csv`, `location_only.csv` accuracy by the unit withheld
- `results/ladder_metrics.csv`, `ladder_summary.csv` accuracy and interval coverage by prediction without local records and kind of local record
- `results/variance_components.csv`, `design_siteyears_needed.csv` variance shares and years needed for a reliability of 0.7
- `results/shared_control_error.csv` expected value of one local record with and without the error of the shared control
- `results/external_metrics.csv`, `added_shift.csv`, `added_rainfall_share.csv`, `added_adjusted.csv` test on the added studies
- `results/h2h_contrasts.csv`, `h2h_ranking_by_size.csv` contrasts between practices and order of treatments

## Licence

The code is released under the MIT licence. SoilHealthDB is subject to the licences of its two releases.
