# Synthetic Model Run Results

> **Synthetic-data results only.** These numbers do not describe university operations or establish real-world accuracy.

## Run and split details

- Dataset: `data/synthetic/mess_food_synthetic.csv` (1,460 synthetic rows, 365 dates)
- Target: continuous `consumed_kg`
- Seed: 395
- Generator: shared per-date synthetic demand multiplier 0.65–1.45 applied to meal baselines and calendar factors
- Expected-attendance range: 44–988 across all rows; 44–986 across fitted train-plus-validation rows
- Split: chronological by whole date, 70% / 15% / 15%
- Features: pre-meal expected attendance and meal period, weekday/month, exam/holiday/event indicators, and synthetic weather context
- Prediction form excludes `menu_category` after a validation-only ablation found only 0.297 kg difference in Random Forest validation MAE; the field remains in source data and target generation
- Forbidden prediction fields: actual attendance, prepared quantity, target consumption, leftovers, discarded waste

| Partition | Dates | Rows | Boundaries |
|---|---:|---:|---|
| Train | 255 | 1,020 | 2025-01-01 to 2025-09-12 |
| Validation | 55 | 220 | 2025-09-13 to 2025-11-06 |
| Test | 55 | 220 | 2025-11-07 to 2025-12-31 |

Every meal row from a date remains in that date's partition. Preprocessing is fitted only on training rows. Validation MAE selected the candidate; test data were not used until after selection.

## Training and validation comparison

| Model | Train MAE kg | Train RMSE kg | Validation MAE kg | Validation RMSE kg | Validation R² |
|---|---:|---:|---:|---:|---:|
| RandomForestRegressor (selected) | 6.950 | 10.269 | **13.388** | 18.244 | 0.975 |
| HistGradientBoostingRegressor | 8.418 | 12.010 | 13.899 | 18.995 | 0.972 |
| DecisionTreeRegressor | 8.791 | 12.744 | 15.644 | 21.226 | 0.966 |
| LinearRegression | 17.615 | 22.549 | 16.834 | 20.578 | 0.968 |
| DummyRegressor (mean baseline) | 97.754 | 115.061 | 97.793 | 114.365 | -0.000 |

RandomForestRegressor wins on the primary selection metric by validation MAE, though its 6.438 kg training-to-validation MAE increase is a gap worth monitoring. The boosted model is relatively close on validation MAE; the result supports a split-specific selection, not general superiority.

## Final held-out test evaluation

The selected pipeline was refit on training plus validation dates after selection. On the untouched synthetic test period, it achieved **MAE 15.717 kg, RMSE 21.984 kg, and R² 0.963**.

Residual is defined as actual minus predicted consumption. There were 104 underpredictions and 116 overpredictions, with mean signed residual +0.377 kg. The high expected-attendance test band (751–1000) contains 20 records; 19 are within the fitted interval and 1 is outside. Overall band error was MAE 36.363 kg, RMSE 41.954 kg, R² 0.455; within-range error for those 19 rows was MAE 35.619 kg, RMSE 41.455 kg, R² 0.408. The separate within-range metrics are saved in `models/synthetic/metadata.json` and `outputs/synthetic/selected_test_error_analysis.json`; the dashboard identifies the out-of-range observation. This small band has materially higher errors than lower bands and should not be described as reliably supported at the same accuracy.

Error by meal was: Breakfast MAE 11.020 kg, Lunch 25.063 kg, Snacks 5.609 kg, Dinner 21.174 kg. Different meal scales affect absolute errors; comparisons should consider the intended operational cost, not MAE alone.

## Interpretation limits

Expected attendance and simulated actual attendance share a generated daily demand scenario, while actual attendance is withheld from model inputs. Strong scores therefore show that the pipeline learns assumptions built into the generator, not that it will predict a real mess accurately. Simulated weather also lacks forecast error and operational variation. The high-attendance test error shows that coverage does not ensure equal accuracy across bands.

Random Forest feature importance is dominated by `expected_students` (about 0.911 impurity importance in this run). Importance is model-specific, can be distorted by correlated predictors, and is not evidence of causal effect.

## Artifacts

- `outputs/synthetic/validation_model_comparison.csv`: candidate training/validation metrics and hyperparameters.
- `outputs/synthetic/selected_test_predictions.csv`: held-out predictions and signed residuals.
- `outputs/synthetic/selected_test_error_analysis.json`: error summaries by meal/month and under/over counts.
- `outputs/synthetic/selected_feature_importance.csv`: selected estimator feature importance with caveat.
- `outputs/synthetic/mess_food_synthetic_pre_attendance_expansion.csv` and `outputs/synthetic/pre_attendance_expansion/`: preserved pre-expansion synthetic data and model outputs for comparison.
- `outputs/experiments/`: isolated, user-triggered experiments; no run is promoted automatically.
