# ESE 5420 — PHL Departure Delay Prediction (final reproducibility revision)

This is the canonical implementation and result set for the revised final paper by 5420 Group (Yuxi, Jiayi, Xinyu). The earlier checkpoint (linear scheduled-minute baseline and different CV windows) is historical and is not the final paper's code.

## Research question and protocol

Predict departure delay of at least 15 minutes among non-cancelled PHL domestic departures in 2025 using schedule-only information, then measure the incremental predictive association of carrier and destination. The intended prediction time is before the local day of departure; the retrospective BTS extract is a proxy for the schedule available at that time. It cannot establish an actual schedule snapshot or cancellation status at issuance.

- Data: `PHL_2025_raw_departures.csv` from [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/ontime/). 97,519 PHL-origin rows; 2,039 cancelled rows removed; 95,480 usable flights. The CSV preserves the original row order; its SHA-256 is `906ebdf4ba5aad8fc5213a46b7d7e438f64bd9d5be66ad14501acefde33578d7`.
- Training: January–August, 63,393 flights. Five expanding-window folds validate on April, May, June, July, and August, respectively, each using all preceding months. No shuffled folds. Preprocessing is fitted only on each fold's training subset.
- Validation: September–October, 17,446 flights. Model ranking and the illustrative 5:1 missed-delay:false-alarm thresholds use only this period. All hyperparameters use training-fold mean AP.
- Test: November–December, 14,641 flights. The current run freezes the chosen settings, leading model and thresholds before computing test predictions. The test period was already evaluated in the group's earlier Analysis Complete version. This is a reproducibility revision of those results, not a newly untouched or independently confirmatory test. The new implementation was not selected to improve test scores.
- M1-linear: standardized scheduled minute and one-hot weekday. Main M1: one-hot hour and weekday. M2 adds carrier; M3 adds destination; M4 adds both. Calendar month and realized operational outcomes are not predictors.
- Logistic C grid: 0.001, 0.01, 0.1, 1, 10, 100. kNN uses M4 one-hot inputs, Euclidean distance, uniform voting, k in 5, 15, 31, 61, 101 and a seed-42 stratified preceding-training subsample capped at 10,000. All categorical coordinates are binary; no continuous kNN inputs require rescaling. Forest uses M4, 80 trees, depth 8/16/unrestricted, leaf size 20/100. All models are compared on identical validation/test flights.
- Uncertainty: 1,500 complete-day bootstrap resamples per evaluation period, seed 42, shared draws for paired comparisons. AP is threshold-free; prevalence is the constant-score AP. Operating-point costs are exploratory, not a validated operational policy.

## Run the final pipeline

Tested locally with Python 3.13.5 and the pinned dependencies in `requirements.txt`. Use a clean environment and preserve the source CSV order, especially for kNN distance ties. From the repository root:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python reproduce_final.py --data PHL_2025_raw_departures.csv --out rerun_final --bootstrap 1500 --score-test
python plot_results.py --results rerun_final --output rerun_final/ap_comparison.pdf
```

Omit `--score-test` and use a fresh output directory for validation-only work. Use the test-scoring command only for reproducing the already-reported results, not for selecting another model. On Windows, set the three thread-count environment variables separately or use the notebook. `PHL_Reproduce_Results.ipynb` supports Google Colab and a local checkout; it installs the pinned dependencies and runs both scripts as subprocesses.

## Recorded output

The results in `final_results/` are the recorded output of the final pipeline. `counts.csv`, `folds.csv`, `grid.csv`, `selected.csv`, and `frozen.json` describe the population, split, tuning, and choices. `validation_*` and `test_*` CSVs contain individual AP, paired AP differences, fixed-threshold metrics, and paired cost differences. `ap_comparison.pdf` and `.png` can be regenerated with the plotting command. Use the final reproduction workflow to regenerate the full set.

| Model | Selected setting | CV mean AP | Validation AP | Test AP |
|---|---|---:|---:|---:|
| M1-linear | C=0.01 | 0.3903 | 0.2778 | 0.3245 |
| M1 | C=100 | 0.3986 | 0.2902 | 0.3301 |
| M2 | C=100 | 0.4103 | 0.2975 | 0.3392 |
| M3 | C=0.1 | 0.4051 | 0.2991 | 0.3432 |
| M4 | C=0.1 | 0.4109 | 0.2994 | 0.3409 |
| kNN | k=101 | 0.3792 | 0.2689 | 0.3207 |
| Forest | unrestricted depth, leaf=20 | 0.4152 | 0.3050 | 0.3464 |

Primary result: test M4 minus M1 AP is +0.0108 (paired 95% interval +0.0010 to +0.0210). Forest minus M4 is +0.0054 (−0.0021 to +0.0132), inconclusive. kNN minus M1 is −0.0094 (−0.0226 to +0.0043), also inconclusive; kNN is below M4 in this implementation. The exploratory M4 versus M1 cost difference is +0.0043 (−0.0089 to +0.0200) per flight, so there is no demonstrated cost reduction. Results are predictive associations, not causal effects. The final numerical results replace older team/AI-generated versions that could not all be reproduced.

The supplied source retains the actual model grid and fitting logic used in the recorded run. Minor differences in floating-point arithmetic across platforms are possible; pinned versions, original data order and fixed seeds are provided to minimize such differences.
