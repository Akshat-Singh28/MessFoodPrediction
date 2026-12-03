"""Run isolated, reproducible experiments without changing the selected model."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_validation import read_csv, validate_rows
from src.features import FEATURE_COLUMNS, TARGET, build_features
from src.dashboard_utils import regression_metrics
from src.train import RANDOM_SEED, build_model_pipelines, chronological_date_split


MODEL_PARAMETER_ALLOWLIST = {
    "DummyRegressor": {},
    "LinearRegression": {"fit_intercept": bool},
    "DecisionTreeRegressor": {"max_depth": (int, type(None)), "min_samples_leaf": int},
    "RandomForestRegressor": {"n_estimators": int, "max_depth": (int, type(None)), "min_samples_leaf": int},
    "HistGradientBoostingRegressor": {"max_iter": int, "learning_rate": (int, float)},
}


def run_experiment(
    csv_path: Path,
    model_name: str,
    parameters: dict[str, Any],
    *,
    output_dir: Path = Path("outputs/experiments"),
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit one candidate on the frozen training partition and score validation.

    This function never evaluates the test partition and writes only under the
    experiments output directory; it cannot promote or overwrite production.
    """
    if model_name not in MODEL_PARAMETER_ALLOWLIST:
        raise ValueError(f"Unsupported experiment model: {model_name}")
    allowed = MODEL_PARAMETER_ALLOWLIST[model_name]
    unknown = set(parameters) - set(allowed)
    if unknown:
        raise ValueError(f"Unsupported {model_name} parameter(s): {', '.join(sorted(unknown))}")
    for name, value in parameters.items():
        expected_type = allowed[name]
        if value is None and expected_type is type(None):
            continue
        valid_types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
        if isinstance(value, bool) and int in valid_types:
            raise ValueError(f"{name} must be a numeric hyperparameter, not a boolean")
        if not isinstance(value, valid_types):
            raise ValueError(f"{name} has an invalid type")
    if parameters.get("n_estimators", 1) not in range(1, 501):
        raise ValueError("n_estimators must be between 1 and 500")
    if parameters.get("max_iter", 1) not in range(1, 501):
        raise ValueError("max_iter must be between 1 and 500")
    if parameters.get("min_samples_leaf", 1) not in range(1, 51):
        raise ValueError("min_samples_leaf must be between 1 and 50")
    if "learning_rate" in parameters and not 0.001 <= float(parameters["learning_rate"]) <= 1.0:
        raise ValueError("learning_rate must be between 0.001 and 1.0")
    if parameters.get("max_depth") is not None and parameters["max_depth"] not in range(1, 51):
        raise ValueError("max_depth must be between 1 and 50 or None")

    columns, rows = read_csv(csv_path)
    validation_report = validate_rows(columns, rows, expected_dataset_type="synthetic")
    if not validation_report.is_valid:
        raise ValueError("Experiment dataset failed validation: " + "; ".join(validation_report.errors[:8]))
    frame = pd.DataFrame(rows)
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy()).all():
        raise ValueError("Experiment target must contain finite values")
    features = build_features(frame)
    safe_frame = features.copy()
    safe_frame["date"] = frame["date"].to_numpy()
    safe_frame[TARGET] = target.to_numpy()
    splits = chronological_date_split(safe_frame)
    x_train = splits.train.loc[:, FEATURE_COLUMNS]
    y_train = splits.train[TARGET]
    x_validation = splits.validation.loc[:, FEATURE_COLUMNS]
    y_validation = splits.validation[TARGET]

    pipeline = build_model_pipelines(seed)[model_name]
    pipeline.set_params(**{f"model__{name}": value for name, value in parameters.items()})
    pipeline.fit(x_train, y_train)
    training_metrics = regression_metrics(y_train, pipeline.predict(x_train))
    validation_metrics = regression_metrics(y_validation, pipeline.predict(x_validation))

    config = {"model": model_name, "parameters": parameters, "random_seed": seed, "dataset_source": str(csv_path), "dataset_status": "synthetic"}
    canonical_config = json.dumps(config, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()[:10]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiment_id = f"{stamp}_{model_name}_{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{experiment_id}.joblib"
    joblib.dump(pipeline, model_path)
    record = {
        "experiment_id": experiment_id,
        "status": "completed",
        "result_label": "synthetic-data experiment; not real-world accuracy",
        "configuration": config,
        "features": list(FEATURE_COLUMNS),
        "target": TARGET,
        "train_boundaries": splits.boundaries["train"],
        "validation_boundaries": splits.boundaries["validation"],
        "test_set_used": False,
        "training_metrics": training_metrics,
        "validation_metrics": validation_metrics,
        "pipeline_artifact": model_path.name,
        "limitation": "One synthetic split measures behavior against generated assumptions, not operational accuracy.",
    }
    record_path = output_dir / f"{experiment_id}.json"
    record_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    record["record_path"] = str(record_path)
    record["pipeline_path"] = str(model_path)
    return record
