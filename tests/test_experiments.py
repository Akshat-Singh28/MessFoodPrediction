"""Tests for isolated, validation-only model experiments."""

import csv
from datetime import date

import pytest

from src.data_generator import FIELDS, generate_records
from src.experiments import run_experiment


def _write_small_synthetic(path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(generate_records(days=40, seed=77, start_date=date(2025, 1, 1)))


def test_experiment_is_reproducible_saved_separately_and_never_uses_test(tmp_path):
    csv_path = tmp_path / "demo.csv"
    output_dir = tmp_path / "experiments"
    _write_small_synthetic(csv_path)

    first = run_experiment(csv_path, "DecisionTreeRegressor", {"max_depth": 5, "min_samples_leaf": 3}, output_dir=output_dir, seed=123)
    second = run_experiment(csv_path, "DecisionTreeRegressor", {"max_depth": 5, "min_samples_leaf": 3}, output_dir=output_dir, seed=123)

    assert first["test_set_used"] is False
    assert first["result_label"].startswith("synthetic-data")
    assert first["training_metrics"] == second["training_metrics"]
    assert first["validation_metrics"] == second["validation_metrics"]
    assert (output_dir / first["pipeline_artifact"]).is_file()
    assert (output_dir / second["pipeline_artifact"]).is_file()
    assert (output_dir / f"{first['experiment_id']}.json").is_file()
    assert not (tmp_path / "models" / "synthetic" / "selected_model.joblib").exists()


def test_experiment_rejects_unsupported_hyperparameters(tmp_path):
    csv_path = tmp_path / "demo.csv"
    _write_small_synthetic(csv_path)
    with pytest.raises(ValueError, match="Unsupported DecisionTreeRegressor parameter"):
        run_experiment(csv_path, "DecisionTreeRegressor", {"random_state": 999}, output_dir=tmp_path / "experiments")


def test_experiment_validates_hyperparameter_ranges(tmp_path):
    csv_path = tmp_path / "demo.csv"
    _write_small_synthetic(csv_path)
    with pytest.raises(ValueError, match="n_estimators must be between"):
        run_experiment(csv_path, "RandomForestRegressor", {"n_estimators": 999}, output_dir=tmp_path / "experiments")
