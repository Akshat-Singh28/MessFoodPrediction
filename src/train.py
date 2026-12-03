"""Train, compare, select, evaluate, and save synthetic consumption models."""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.data_validation import read_csv, validate_rows
from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, TARGET, assert_leakage_safe, build_features

RANDOM_SEED = 395
TRAIN_PROPORTION = 0.70
VALIDATION_PROPORTION = 0.15
MINIMUM_DATES = 20
MODEL_NAMES = ("DummyRegressor", "LinearRegression", "DecisionTreeRegressor", "RandomForestRegressor", "HistGradientBoostingRegressor")
ATTENDANCE_BANDS = ((0, 250, "0-250"), (251, 500, "251-500"), (501, 750, "501-750"), (751, 1000, "751-1000"), (1001, None, "1001+"))


def expected_attendance_band(value: float) -> str:
    """Assign a transparent, fixed band for descriptive test-set error analysis."""
    for minimum, maximum, label in ATTENDANCE_BANDS:
        if value >= minimum and (maximum is None or value <= maximum):
            return label
    raise ValueError(f"Expected attendance cannot be negative: {value}")


@dataclass
class DateSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: dict[str, dict[str, str]]


def chronological_date_split(frame: pd.DataFrame) -> DateSplits:
    """Split whole dates into chronological 70/15/15 partitions."""
    if "date" not in frame:
        raise ValueError("Training data must contain a date column")
    dated = frame.copy()
    dated["_split_date"] = pd.to_datetime(dated["date"], errors="coerce")
    if dated["_split_date"].isna().any():
        raise ValueError("Training data contains invalid dates")
    unique_dates = sorted(dated["_split_date"].dt.normalize().unique())
    if len(unique_dates) < MINIMUM_DATES:
        raise ValueError(f"At least {MINIMUM_DATES} distinct dates are required; found {len(unique_dates)}")
    train_end = int(len(unique_dates) * TRAIN_PROPORTION)
    validation_end = int(len(unique_dates) * (TRAIN_PROPORTION + VALIDATION_PROPORTION))
    train_dates = set(unique_dates[:train_end])
    validation_dates = set(unique_dates[train_end:validation_end])
    test_dates = set(unique_dates[validation_end:])
    if min(map(len, (train_dates, validation_dates, test_dates))) == 0:
        raise ValueError("Not enough dates to create non-empty train, validation, and test sets")

    dated_days = dated["_split_date"].dt.normalize()
    partitions = [dated.loc[dated_days.isin(day_set)].drop(columns="_split_date").copy() for day_set in (train_dates, validation_dates, test_dates)]
    names = ("train", "validation", "test")
    boundaries = {
        name: {
            "start": pd.Timestamp(min(day_set)).date().isoformat(),
            "end": pd.Timestamp(max(day_set)).date().isoformat(),
            "dates": len(day_set),
            "rows": len(partition),
        }
        for name, day_set, partition in zip(names, (train_dates, validation_dates, test_dates), partitions)
    }
    return DateSplits(*partitions, boundaries)


def _make_preprocessor() -> ColumnTransformer:
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        ("categorical", categorical, list(CATEGORICAL_FEATURES)),
    ], remainder="drop", verbose_feature_names_out=False)


def build_model_pipelines(seed: int = RANDOM_SEED, random_forest_trees: int = 200) -> dict[str, Pipeline]:
    """Return all required estimators wrapped with their own preprocessing."""
    assert_leakage_safe(FEATURE_COLUMNS)
    estimators = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=seed, min_samples_leaf=4),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=random_forest_trees, random_state=seed, n_jobs=-1, min_samples_leaf=2),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08, l2_regularization=1.0, random_state=seed),
    }
    return {
        name: Pipeline([("preprocessor", _make_preprocessor()), ("model", estimator)])
        for name, estimator in estimators.items()
    }


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(
    csv_path: Path,
    *,
    models_dir: Path = Path("models/synthetic"),
    output_dir: Path = Path("outputs/synthetic"),
    seed: int = RANDOM_SEED,
    random_forest_trees: int = 200,
) -> dict[str, Any]:
    """Fit all candidates, select on validation MAE, then evaluate on test once."""
    columns, raw_rows = read_csv(csv_path)
    validation = validate_rows(columns, raw_rows, expected_dataset_type="synthetic")
    if not validation.is_valid:
        raise ValueError("Training CSV failed validation: " + "; ".join(validation.errors[:8]))
    frame = pd.DataFrame(raw_rows)
    if TARGET not in frame:
        raise ValueError(f"Training CSV is missing target '{TARGET}'")
    # Target and future-only measurements are read for supervision/validation only.
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy()).all() or (target < 0).any():
        raise ValueError("Target consumed_kg must contain finite non-negative numbers")
    features = build_features(frame)
    safe_model_frame = features.copy()
    safe_model_frame["date"] = frame["date"].to_numpy()
    safe_model_frame[TARGET] = target.to_numpy()
    splits = chronological_date_split(safe_model_frame)
    if min(len(splits.train), len(splits.validation), len(splits.test)) < 2:
        raise ValueError("Each partition must contain at least two observations")

    x_train, y_train = splits.train.loc[:, FEATURE_COLUMNS], splits.train[TARGET]
    x_validation, y_validation = splits.validation.loc[:, FEATURE_COLUMNS], splits.validation[TARGET]
    x_test, y_test = splits.test.loc[:, FEATURE_COLUMNS], splits.test[TARGET]
    candidate_pipelines = build_model_pipelines(seed, random_forest_trees)
    comparison: list[dict[str, Any]] = []
    validation_predictions: dict[str, np.ndarray] = {}
    for model_name, pipeline in candidate_pipelines.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            pipeline.fit(x_train, y_train)
        train_prediction = pipeline.predict(x_train)
        prediction = pipeline.predict(x_validation)
        validation_predictions[model_name] = prediction
        metric_row: dict[str, Any] = {
            "model": model_name,
            **{f"train_{key}": value for key, value in _metrics(y_train, train_prediction).items()},
            **{f"validation_{key}": value for key, value in _metrics(y_validation, prediction).items()},
            "hyperparameters": json.dumps(pipeline.named_steps["model"].get_params(deep=False), sort_keys=True, default=str),
        }
        comparison.append(metric_row)
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, models_dir / f"{model_name}.joblib")

    selected_name = min(comparison, key=lambda item: (item["validation_mae"], item["model"]))["model"]
    # Refit selected pipeline on train+validation only after model selection.
    selected_pipeline = build_model_pipelines(seed, random_forest_trees)[selected_name]
    x_train_validation = pd.concat([x_train, x_validation], axis=0)
    y_train_validation = pd.concat([y_train, y_validation], axis=0)
    expected_students_training_range = {
        "min": int(x_train_validation["expected_students"].min()),
        "max": int(x_train_validation["expected_students"].max()),
    }
    selected_pipeline.fit(x_train_validation, y_train_validation)
    test_prediction = selected_pipeline.predict(x_test)
    test_metrics = _metrics(y_test, test_prediction)
    models_dir.mkdir(parents=True, exist_ok=True)
    selected_artifact = models_dir / "selected_model.joblib"
    joblib.dump(selected_pipeline, selected_artifact)

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "validation_model_comparison.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "model", "train_mae", "train_rmse", "train_r2",
            "validation_mae", "validation_rmse", "validation_r2", "hyperparameters",
        ))
        writer.writeheader()
        writer.writerows(sorted(comparison, key=lambda row: row["validation_mae"]))
    test_predictions_path = output_dir / "selected_test_predictions.csv"
    test_export = pd.DataFrame({
        "date": splits.test["date"].to_numpy(),
        "meal_period": frame.loc[splits.test.index, "meal_period"].to_numpy(),
        "expected_students": x_test["expected_students"].to_numpy(),
        "actual_consumed_kg": y_test.to_numpy(),
        "predicted_consumed_kg": test_prediction,
        "dataset_type": "synthetic",
    })
    test_export["residual_kg"] = test_export["actual_consumed_kg"] - test_export["predicted_consumed_kg"]
    test_export.to_csv(test_predictions_path, index=False)

    def grouped_test_metrics(group_column: str) -> list[dict[str, Any]]:
        grouped: list[dict[str, Any]] = []
        for value, group in test_export.groupby(group_column, sort=True):
            supported = group["expected_students"].between(
                expected_students_training_range["min"], expected_students_training_range["max"]
            )
            supported_rows = group.loc[supported]
            supported_metrics = (
                _metrics(supported_rows["actual_consumed_kg"], supported_rows["predicted_consumed_kg"])
                if len(supported_rows) >= 2
                else {"mae": None, "rmse": None, "r2": None}
            )
            grouped.append({
                group_column: str(value),
                "records": len(group),
                "within_training_range_records": int(supported.sum()),
                "outside_training_range_records": int((~supported).sum()),
                "within_training_range_metrics": supported_metrics,
                **_metrics(group["actual_consumed_kg"], group["predicted_consumed_kg"]),
            })
        return grouped

    by_meal = grouped_test_metrics("meal_period")
    test_export["expected_students_band"] = test_export["expected_students"].map(expected_attendance_band)
    by_expected_students_band = grouped_test_metrics("expected_students_band")
    by_month_frame = test_export.assign(month=pd.to_datetime(test_export["date"]).dt.to_period("M").astype(str))
    by_month: list[dict[str, Any]] = []
    for value, group in by_month_frame.groupby("month", sort=True):
        by_month.append({"month": str(value), **_metrics(group["actual_consumed_kg"], group["predicted_consumed_kg"])})
    signed_error = test_export["residual_kg"]
    error_summary = {
        "dataset_status": "synthetic",
        "residual_definition": "actual_consumed_kg - predicted_consumed_kg; positive means underprediction",
        "mean_signed_error_kg": float(signed_error.mean()),
        "mean_absolute_error_kg": float(signed_error.abs().mean()),
        "underprediction_count": int((signed_error > 0).sum()),
        "overprediction_count": int((signed_error < 0).sum()),
        "exact_prediction_count": int((signed_error == 0).sum()),
        "by_meal": by_meal,
        "by_expected_students_band": by_expected_students_band,
        "by_month": by_month,
    }
    (output_dir / "selected_test_error_analysis.json").write_text(json.dumps(error_summary, indent=2), encoding="utf-8")

    selected_estimator = selected_pipeline.named_steps["model"]
    if hasattr(selected_estimator, "feature_importances_"):
        importance_values = np.asarray(selected_estimator.feature_importances_, dtype=float)
        importance_note = "tree impurity importance; association only, not causation"
    elif hasattr(selected_estimator, "coef_"):
        importance_values = np.abs(np.asarray(selected_estimator.coef_, dtype=float).ravel())
        importance_note = "absolute linear coefficient magnitude; scale-sensitive association, not causation"
    else:
        importance_values = np.full(len(selected_pipeline.named_steps["preprocessor"].get_feature_names_out()), np.nan)
        importance_note = "not available for selected estimator"
    feature_names = selected_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importance_path = output_dir / "selected_feature_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("feature", "importance", "dataset_type", "interpretation"))
        writer.writeheader()
        writer.writerows({"feature": name, "importance": float(value), "dataset_type": "synthetic", "interpretation": importance_note} for name, value in sorted(zip(feature_names, importance_values), key=lambda item: item[1], reverse=True))

    first_test_model_date = min(pd.to_datetime(splits.test["date"]).dt.date)
    metadata = {
        "result_label": "synthetic-data model results; not real-world accuracy",
        "target_variable": TARGET,
        "target_type": "continuous regression",
        "feature_list": list(FEATURE_COLUMNS),
        "raw_prediction_inputs": list(RAW_INPUT_COLUMNS),
        "supported_input_ranges": {"expected_students": expected_students_training_range},
        "attendance_range_note": "The supported expected_students interval is observed in the model fit rows (train + validation); it is derived from synthetic data and is not a real campus capacity. Test error by attendance band is descriptive only; within/outside counts distinguish observed support from test-set extrapolation.",
        "forbidden_features": sorted({"actual_students", "prepared_kg", "consumed_kg", "edible_leftover_kg", "discarded_waste_kg"}),
        "dataset_source": str(csv_path),
        "dataset_status": "synthetic",
        "random_seed": seed,
        "split_proportions_by_distinct_date": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "split_boundaries": splits.boundaries,
        "selection_metric": "validation MAE (lower is better)",
        "validation_model_comparison": sorted(comparison, key=lambda row: row["validation_mae"]),
        "selected_model": selected_name,
        "selected_model_refit": "train + validation dates only; test dates excluded",
        "test_evaluation_started_after_selection": str(first_test_model_date),
        "final_test_metrics": test_metrics,
        "test_metrics_by_expected_students_band": by_expected_students_band,
        "metrics_note": "MAE and RMSE are kg; R2 is unitless. All values describe synthetic data only.",
        "limitations": [
            "The dataset is generated from assumptions and does not establish real-world predictive accuracy.",
            "Actual attendance is a major latent driver in the generator and is intentionally excluded as unavailable before the meal.",
            "menu_category remains in the synthetic source data and affects its target formula, but a validation-only ablation showed only a 0.297 kg Random Forest MAE change; it is omitted from model inputs, so this effect contributes residual uncertainty.",
            "Weather inputs must be replaced by genuine forecast values available at prediction time for a real deployment.",
            "One synthetic year is too limited to establish season-to-season robustness.",
        ],
        "artifacts": {"selected_pipeline": str(selected_artifact), "comparison_csv": str(comparison_path), "test_predictions_csv": str(test_predictions_path)},
    }
    metadata_path = models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"metadata": metadata, "metadata_path": metadata_path, "comparison": comparison, "selected_pipeline": selected_artifact}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=Path("data/synthetic/mess_food_synthetic.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/synthetic"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()
    result = train_and_evaluate(args.csv_path, models_dir=args.models_dir, output_dir=args.output_dir, seed=args.seed, random_forest_trees=args.trees)
    print("All validation metrics and test metrics below are synthetic-data results only.")
    for metric in sorted(result["comparison"], key=lambda row: row["validation_mae"]):
        print(f"{metric['model']}: train MAE={metric['train_mae']:.3f} kg; validation MAE={metric['validation_mae']:.3f} kg, RMSE={metric['validation_rmse']:.3f} kg, R2={metric['validation_r2']:.3f}")
    meta = result["metadata"]
    print(f"Selected on validation MAE: {meta['selected_model']}")
    test = meta["final_test_metrics"]
    print(f"Final untouched test: MAE={test['mae']:.3f} kg, RMSE={test['rmse']:.3f} kg, R2={test['r2']:.3f}")
    print(f"Metadata: {result['metadata_path']}")


if __name__ == "__main__":
    main()
