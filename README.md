# PHL 2025 Departure Delay Final Analysis

This folder contains the analysis behind the revised ESE 5420 paper. The earlier
`PHL_checkpoint_auto.py` and notebook in the repository describe the preliminary
checkpoint and should remain clearly labeled as such.

## Input

Place the repository's `PHL_2025_raw_departures.csv` beside `analyze_phl.py`.
The script also accepts the original directory of twelve monthly CSV files with
`--data PATH`. It retains non-cancelled, PHL-origin 2025 flights with valid
scheduled departure time and `DEP_DEL15`.

## Environment

Tested with Python 3.13.7 and the package versions in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Reproduce

Run these commands **in order** from the folder containing the input CSV:

```bash
python analyze_phl.py tune --data PHL_2025_raw_departures.csv
python analyze_phl.py test --data PHL_2025_raw_departures.csv
python make_figure.py
```

The first command tunes all hyperparameters on five expanding chronological
folds within January–August and computes September–October validation scores.
It saves `analysis_output/tuning.json`, which freezes model settings and the
validation-selected operating threshold. The second command scores the
November–December test period after those settings are frozen. Both periods
receive 1,500 whole-day bootstrap resamples and paired AP contrasts. The figure
command writes `analysis_output/ap_comparison.png`.

The expected outputs are included in `analysis_output/`. Key values to check:

| Quantity | Expected value |
| --- | ---: |
| Usable PHL flights in 2025 | 95,480 |
| Validation AP, hour-binned M1 | 0.2902 |
| Validation AP, M4 logistic | 0.2994 |
| Test AP, hour-binned M1 | 0.3301 |
| Test AP, M4 logistic | 0.3409 |
| Test AP, random forest | 0.3460 |

The kNN fit uses a fixed-seed stratified subsample capped at 10,000 training
flights per fold for computational feasibility. Results can vary slightly with
different library versions or platform-specific numerical behavior.

The old README and checkpoint outputs refer to a different procedure: they
choose logistic `C` using September–October and use 400 bootstrap resamples.
Do not mix those checkpoint numbers with the revised paper's results.
