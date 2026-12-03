# Supervised Learning Methodology

> All current experiments use **synthetic development data**. Their scores demonstrate the software pipeline only; they are not estimates of real-world performance.

## Target and prediction-time inputs

The target is `consumed_kg`, a continuous quantity, so this is a regression task. The prediction interface accepts `date`, `expected_students`, `meal_period`, `exam_day`, `holiday`, `special_event`, `temperature_c`, and `rainfall_mm`. Date becomes weekday and month. A validation-only ablation showed 13.091 kg Random Forest MAE with `menu_category` and 13.388 kg without it, a small 0.297 kg difference, so the selector was removed. The field remains in the synthetic CSV for descriptive analysis and its 4% effect in the target formula becomes unobserved variation. Weather values are assumed to represent forecasts available before the meal; in the CSV they are synthetic examples and must be replaced by forecast inputs for a real evaluation.

The feature builder does not use `actual_students`, `prepared_kg`, `consumed_kg`, `edible_leftover_kg`, or `discarded_waste_kg`. These are outcomes or post-meal measurements unavailable to a pre-meal forecast. Automated tests protect the feature allowlist and reject unsupported prediction inputs. Numeric features pass through unchanged and categorical features use one-hot encoding, which ignores categories absent from training. No imputation is used because the current validator and prediction interface require complete inputs and the starter data has no missing values.

The prediction input validator also rejects unsupported meal names, non-finite numbers, negative weather values, non-whole student counts, and temperature values outside the data validator's broad physical bounds. The prediction interface does not request menu category. If the model returns a negative estimate, prediction emits the raw value in a warning and returns a physical floor of 0 kg. A non-finite model output raises an error instead of being hidden.

The generator samples a shared daily attendance scenario multiplier from 0.65 to 1.45 around each meal baseline and calendar effects. This is a synthetic teaching scenario, not a measured enrollment range or verified campus capacity. In the current run, `expected_students` spans 44–988 over the dataset; the fitted model's train-plus-validation range is 44–986. Inference checks the metadata interval and withholds estimates outside it. The final test includes high-attendance rows; its 751–1000 band contains 20 records, one just above the fitted maximum. Within the fitted range, the 19 high-band examples had MAE 35.344 kg and R² 0.417. This limited, weaker band evidence does not support a claim of reliable high-attendance accuracy. See [prediction range audit](prediction_range_audit.md).

## Chronological evaluation

Rows are grouped by distinct date and sorted chronologically before splitting, so all meal records from one date stay together. The split proportions are 70% train, 15% validation, and 15% test by distinct dates; exact boundaries are saved to `models/synthetic/metadata.json`. Candidate estimators fit only on training dates. The model with the lowest validation MAE is selected. That selected pipeline is then refit on train plus validation dates and evaluated once on the later, untouched test dates.

Candidates:

- `DummyRegressor`: mean-prediction baseline.
- `LinearRegression`: simple linear baseline with one-hot categorical inputs.
- `DecisionTreeRegressor`: non-linear decision rules, with a minimum leaf size.
- `RandomForestRegressor`: average of randomized trees.
- `HistGradientBoostingRegressor`: boosted trees for non-linear patterns.

All candidates use the same preprocessing. Randomized estimators use seed 395 by default. MAE and RMSE are in kg; R² is unitless. Lower MAE/RMSE is better. R² can be negative when performance is worse than predicting a constant mean.

Each comparison reports training and validation metrics. The difference between training and validation MAE is a useful overfitting diagnostic: a much lower training error may indicate that the estimator has fit peculiarities of its training records. It is not a standalone statistical test. Hyperparameters are saved beside the scores so the result can be discussed and reproduced.

## Candidate-model reasoning

- **DummyRegressor** predicts the training mean. It is the minimum useful reference point; a more complex model should improve validation errors.
- **LinearRegression** is a simple, fast additive baseline. It helps show whether a nonlinear model materially improves over a compact linear relationship.
- **DecisionTreeRegressor** can learn nonlinear splits and interactions, but a single tree can have high variance and overfit.
- **RandomForestRegressor** averages randomized trees. It often reduces single-tree variance, but is less interpretable and can be more computationally expensive.
- **HistGradientBoostingRegressor** builds trees sequentially to correct earlier errors. It can fit nonlinear structure but depends on regularization and learning settings.

On the current synthetic split, RandomForestRegressor achieved the lowest validation MAE (13.388 kg) and was selected. It had a 6.438 kg gap between training MAE (6.950) and validation MAE (13.388), which is a fit/generalization gap to inspect. The relatively close Random Forest and HistGradientBoosting scores do not establish that one will be superior on real data. The higher error in the highest expected-attendance test band also shows that a broad synthetic range does not guarantee equally strong prediction at every scale.

## Controlled experiments

The Model Selection & Experiments page reads the fixed saved comparison without fitting models during normal page loads. A submitted form runs one selected candidate on the existing train/validation split using its preprocessing fitted only on training records. The lab exposes a bounded set of hyperparameters, a fixed random seed, the resulting configuration, partition dates, and training/validation scores. It does not load or evaluate test targets. Each run saves a separate JSON record and pipeline in `outputs/experiments/`; it never overwrites `models/synthetic/selected_model.joblib` or promotes a candidate. Changes to model selection require a separate training/release workflow and a final test evaluation after the choices are frozen.

MAE and RMSE compare typical error in kilograms; a high RMSE relative to MAE suggests some larger misses. Residuals are defined as actual minus predicted: positive values are underpredictions, which may create shortage risk, and negative values are overpredictions, which may contribute to excess preparation. The evaluation page breaks errors down by meal and test month. Tree impurity feature importance is model-specific, can favor some feature types, and can split or redistribute importance among correlated variables. It is association, not causation.

## Artifacts

- `models/synthetic/<Estimator>.joblib`: each complete estimator and preprocessing pipeline, fitted on training dates for comparison.
- `models/synthetic/selected_model.joblib`: selected pipeline refit on train plus validation dates.
- `models/synthetic/metadata.json`: target, safe feature list, dataset label, date boundaries, model selection, metrics, and limitations.
- `outputs/synthetic/validation_model_comparison.csv`: candidate validation scores.
- `outputs/synthetic/selected_test_predictions.csv`: held-out selected-model predictions.
- `outputs/synthetic/selected_test_error_analysis.json`: test error by meal and month plus under/overprediction counts.
- `outputs/synthetic/selected_feature_importance.csv`: selected model's feature-importance values and interpretation caveat.
- `outputs/experiments/`: explicitly requested validation-only experiment records and isolated pipelines.

Load Joblib artifacts only from trusted sources and use a compatible Python/scikit-learn environment.

## Limitations

The target is generated from simulated actual attendance and meal-specific assumptions. Actual attendance is intentionally excluded from prediction, leaving expected attendance as a proxy. One generated year and simulated weather do not represent operational variation, measurement error, policy changes, or seasonal differences. Scores on this data cannot establish operational accuracy. Real performance requires representative historical data, temporal evaluation, and monitoring.

## Reproduce (Windows PowerShell)

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.train data/synthetic/mess_food_synthetic.csv
.\.venv\Scripts\python.exe -m src.predict --model models/synthetic/selected_model.joblib --input-json '{"date":"2026-01-15","expected_students":420,"meal_period":"Lunch","exam_day":false,"holiday":false,"special_event":false,"temperature_c":27.0,"rainfall_mm":0.0}'
```
