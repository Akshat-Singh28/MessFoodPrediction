# Synthetic prediction range audit

> Synthetic-data analysis only. These generated examples do not establish real university attendance or model accuracy.

## Why the previous interface stopped at 730

The inference safeguard reads the `expected_students` interval stored in `models/synthetic/metadata.json`. Before the generator change, this interval was 57–730 because it was the minimum and maximum expected attendance observed in the rows used to fit the selected pipeline (train plus validation). It was not a verified university capacity. The generator used fixed meal baselines (420 breakfast, 650 lunch, 300 snacks, 570 dinner), calendar modifiers, and only ±3% variation in the expected-attendance estimate. The largest train-plus-validation value happened to be 730.

The generator now uses one shared per-date demand scenario multiplier sampled uniformly from 0.65 to 1.45, applied to meal baselines and calendar factors. This widens the synthetic scenarios without changing the CSV schema. The resulting expected-attendance values are 44–988 across the dataset. The fitted model's support range is 44–986, derived from train plus validation only. The inference guard continues to withhold estimates outside that metadata-derived range; no fixed user-input maximum was substituted for model support.

## Chronological partitions

All four meal records for a date remain in the same chronological partition:

| Partition | Dates | Rows | Boundaries |
|---|---:|---:|---|
| Train (70%) | 255 | 1,020 | 2025-01-01 to 2025-09-12 |
| Validation (15%) | 55 | 220 | 2025-09-13 to 2025-11-06 |
| Test (15%) | 55 | 220 | 2025-11-07 to 2025-12-31 |

Candidates are selected using validation MAE only. The selected RandomForestRegressor is refit on train plus validation, and the test period is evaluated afterward. Test scores do not affect model selection or preprocessing.

## Held-out support by expected-attendance band

| Expected attendance | Test records | Within fitted interval | Out of fitted interval | Test MAE kg | In-range MAE kg | In-range R² |
|---|---:|---:|---:|---:|---:|---:|
| 0–250 | 25 | 25 | 0 | 4.037 | 4.037 | 0.881 |
| 251–500 | 108 | 108 | 0 | 11.065 | 11.065 | 0.932 |
| 501–750 | 67 | 67 | 0 | 21.409 | 21.409 | 0.810 |
| 751–1000 | 20 | 19 | 1 | 36.363 | 35.619 | 0.408 |

The 751–1000 band has higher error and only 19 in-range test cases. Thus the model has some held-out examples at high attendance, but this run does not support a claim of dependable high-attendance accuracy. Within-range metrics for those 19 observations are MAE 35.619 kg, RMSE 41.455 kg, and R² 0.408. One test observation (988) is just above the fitted maximum (986); its output is included only in the retrospective test diagnostics, while the live prediction safeguard rejects it. The one-row difference comes from chronological splitting, not from expanding the supported range.

## Interpretation and limitations

Expected and actual attendance share a generated daily demand scenario. Actual attendance is still excluded from model input because it is not available before the meal. The model can learn the generator's relationship, which explains its generally strong aggregate scores; it cannot establish real-world performance. The widest attendance scenarios are generated assumptions, not measured campus capacity. The limited high-band sample and lower in-range R² indicate weaker generalization there. Real support requires representative records across the institution's actual attendance range and prospective time-based validation.
