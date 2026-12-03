# University Mess Food Demand & Waste Prediction System

An educational regression project about estimating meal consumption and interpreting food preparation and waste records. The included 1,460-row dataset is **synthetic demonstration data** generated from assumptions; it is not a university's measured operation and cannot establish real-world model accuracy.

## Learning objectives and workflow

The project follows an evidence-based ML workflow:

1. Define the problem and prediction target.
2. Inspect and validate the dataset and food accounting.
3. Explore distributions, quality checks, outliers, and feature relationships.
4. Build features available before a meal; block target leakage.
5. Split complete dates chronologically into train, validation, and test.
6. Establish a mean-prediction baseline.
7. Train candidate regressors with training-only preprocessing.
8. Select on validation MAE, then evaluate the chosen model once on untouched test dates.
9. Inspect residuals by size, meal, and month; review feature importance cautiously.
10. Make a pre-meal prediction and discuss a preparation planning assumption.
11. Explain limitations and the evidence required before operational use.

The Overview's **Dataset inspection and learning notes** expander shows quality checks and descriptive summaries. **Model Selection & Experiments** presents candidate results and an explicit-run Experiment Lab. **Model Evaluation** presents held-out results and error analysis. Experiments use the existing training/validation partitions, never access test data, and save separately to `outputs/experiments/`; they do not change the selected model.

## Setup and launch (Windows PowerShell)

Run from the project directory with Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar pages are Overview, Demand Prediction, Waste Analytics, Data Management, Model Selection & Experiments, Model Evaluation, and Reports. Choose the active data source in the sidebar. Valid uploads remain in the browser session and do not overwrite source files. Synthetic and real labels remain explicit.

## Dataset, target, and leakage controls

The target is continuous `consumed_kg`, so regression is appropriate. Prediction inputs are `expected_students`, `meal_period`, date-derived weekday/month, `exam_day`, `holiday`, `special_event`, and `temperature_c`/`rainfall_mm` assumed to be forecasts available before service. Categorical meal period is one-hot encoded. A validation-only ablation found that `menu_category` changed Random Forest validation MAE by only 0.297 kg (13.091 kg with it, 13.388 kg without), so it was removed from the prediction form and model contract. The column remains in the source dataset for descriptive analysis; its 4% generator effect is now unobserved by the model and contributes uncertainty. The current validated dataset has no missing values, so preprocessing does not impute them.

`actual_students`, `prepared_kg`, `consumed_kg`, `edible_leftover_kg`, and `discarded_waste_kg` are measurements or outcomes unavailable before the meal and are forbidden prediction features. `menu_category` remains in the generator's data schema but is not a prediction input; no menu-management page or separate menu dataset is used.

Food quantities keep distinct meanings. Each record must satisfy `prepared_kg = consumed_kg + edible_leftover_kg + discarded_waste_kg` within absolute tolerance `1e-6 kg`. Expected attendance is a pre-meal estimate; actual attendance is simulated and used only by the synthetic target formula, never as a feature. Synthetic weather and attendance are illustrative assumptions, not observations or forecasts. The generator samples a shared daily demand scenario multiplier from 0.65 to 1.45. The resulting expected-attendance range is 44–988 across all 365 synthetic days and 44–986 across the train-plus-validation rows used to fit the saved model. This broad teaching range is not a verified student capacity or a claim about the university.

| Column | Meaning |
|---|---|
| `date`, `meal_period` | Meal date and Breakfast, Lunch, Snacks, or Dinner |
| `menu_category` | Synthetic meal-style context, retained for descriptive analysis but excluded from prediction after ablation |
| `expected_students` | Pre-meal attendance estimate |
| `actual_students` | Simulated attendance; excluded from prediction |
| `exam_day`, `holiday`, `special_event` | Boolean context fields |
| `temperature_c`, `rainfall_mm` | Synthetic illustrative weather inputs |
| `prepared_kg`, `consumed_kg` | Simulated food quantities |
| `edible_leftover_kg`, `discarded_waste_kg` | Separate post-meal quantities |
| `dataset_type` | `synthetic` for generated development records |

`data/real/` is reserved for user-supplied files. The project does not generate fake real records.

## Evaluation design and current synthetic results

Distinct dates are sorted chronologically and assigned as follows; all meal rows from any date remain in one partition.

| Partition | Dates | Rows | Boundaries |
|---|---:|---:|---|
| Train (70%) | 255 | 1,020 | 2025-01-01 to 2025-09-12 |
| Validation (15%) | 55 | 220 | 2025-09-13 to 2025-11-06 |
| Test (15%) | 55 | 220 | 2025-11-07 to 2025-12-31 |

MAE is the primary selection measure because its units are kilograms. RMSE also uses kilograms and weights large misses more heavily. R² summarizes relative fit and is not an error amount. The mean DummyRegressor is the baseline; other candidates are LinearRegression, DecisionTreeRegressor, RandomForestRegressor, and HistGradientBoostingRegressor. Their training and validation metrics and hyperparameters are saved in `outputs/synthetic/validation_model_comparison.csv`.

| Model | Train MAE kg | Validation MAE kg | Validation RMSE kg | Validation R² |
|---|---:|---:|---:|---:|
| RandomForestRegressor | 6.950 | **13.388** | 18.244 | 0.975 |
| HistGradientBoostingRegressor | 8.418 | 13.899 | 18.995 | 0.972 |
| DecisionTreeRegressor | 8.791 | 15.644 | 21.226 | 0.966 |
| LinearRegression | 17.615 | 16.834 | 20.578 | 0.968 |
| DummyRegressor | 97.754 | 97.793 | 114.365 | -0.000 |

RandomForestRegressor was selected because it had the lowest validation MAE. Its 6.438 kg train/validation MAE gap is an overfit warning to monitor, not proof of failure. The selected pipeline was refit using train plus validation, then evaluated on test: **MAE 15.717 kg, RMSE 21.984 kg, R² 0.963**. Test performance did not select the model. The test period contains 20 records in the 751–1000 expected-attendance band; 19 are inside the fitted range and one is outside it. Within-range MAE for those 19 is 35.619 kg (R² 0.408), demonstrating weaker support at high attendance despite overall good synthetic scores.

These metrics measure agreement with this synthetic generator only. Expected attendance and actual attendance share a generated daily demand scenario, while actual attendance remains withheld from model inputs. This relationship explains why generated results can be strong. The high-attendance band has higher errors and limited sample support, so broad coverage does not imply uniform reliability. No score demonstrates real-world accuracy. See [methodology](docs/ml_methodology.md) and [full synthetic run results](docs/ml_synthetic_results.md).

## Prediction and preparation planning

The form accepts pre-meal inputs only and rejects expected attendance outside the selected model's train-plus-validation interval stored in metadata. It reports predicted consumption in kilograms, then shows a separate planning reference equal to predicted consumption plus a user-selected reserve (default 10%). This reserve is an explicit, unvalidated operational assumption; staff must account for serving sizes, shortage risk, and local policy. Predicted consumption is not actual consumption and is not automatically the amount to prepare.

## Reproduce and test

```powershell
.\.venv\Scripts\python.exe -m src.data_generator --output data/synthetic/mess_food_synthetic.csv --days 365 --seed 395
.\.venv\Scripts\python.exe -m src.data_validation data/synthetic/mess_food_synthetic.csv --expected-days 365
.\.venv\Scripts\python.exe -m src.explore_data data/synthetic/mess_food_synthetic.csv --output docs/eda_synthetic_report.md
.\.venv\Scripts\python.exe -m src.train data/synthetic/mess_food_synthetic.csv
.\.venv\Scripts\python.exe -m pytest -q
```

Training explicitly writes to `models/synthetic/` and `outputs/synthetic/`; review/backup those artifacts before choosing to retrain. The dashboard never retrains on refresh. A prediction can be reproduced with:

```powershell
.\.venv\Scripts\python.exe -m src.predict --model models/synthetic/selected_model.joblib --input-json '{"date":"2026-01-15","expected_students":420,"meal_period":"Lunch","exam_day":false,"holiday":false,"special_event":false,"temperature_c":27.0,"rainfall_mm":0.0}'
```

## Project layout

- `src/data_generator.py`, `data_validation.py`, `explore_data.py`: synthetic data, schema/accounting validation, EDA report.
- `src/features.py`, `train.py`, `experiments.py`, `predict.py`: feature safety, evaluation, isolated experiments, prediction.
- `src/dashboard_utils.py`, `dataset_inspection.py`, `dashboard_pages.py`, `app.py`: analytics, learning interface, UI.
- `data/synthetic/`: labeled development records; `data/real/`: empty real-data destination.
- `models/synthetic/`: selected demonstration pipeline and metadata.
- `outputs/synthetic/mess_food_synthetic_pre_attendance_expansion.csv` and `outputs/synthetic/pre_attendance_expansion/`: preserved prior synthetic data and saved model/results before widening the attendance scenario.
- `outputs/synthetic/`: model comparison, held-out predictions, error analysis, feature importance.
- `outputs/experiments/`: separately saved experiment records and pipelines.
- `tests/`, `docs/`: regression tests and educational documentation.

## Limitations and next steps

The target is generated from assumed meal-specific consumption and simulated attendance. A single synthetic year cannot represent actual enrollment, menu changes, portions, measurement error, weather forecast error, holidays, or policy changes. Feature importance and correlations are associations, not causes. Before operational claims, collect representative real records, verify measurement definitions and food accounting, run prospective time-based validation, and monitor shortage and waste costs separately.
