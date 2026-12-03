"""Tests for the active-dataset learning and quality summaries."""

import pandas as pd

from src.data_generator import generate_records
from src.dataset_inspection import inspect_dataset


def test_inspection_reports_dataset_quality_and_prediction_time_associations():
    data = pd.DataFrame(generate_records(days=3))
    result = inspect_dataset(data)
    assert (result["rows"], result["columns"]) == (12, 15)
    assert result["date_start"] == "2025-01-01"
    assert result["date_end"] == "2025-01-03"
    assert result["duplicate_records"] == 0
    assert result["invalid_dates"] == 0
    assert result["invalid_meals"] == 0
    assert result["accounting_violations"] == 0
    assert result["missing"]["missing_cells"].sum() == 0
    assert "expected_students" in result["premeal_target_correlations"]
    assert "actual_students" in result["feature_availability"]["post_meal_excluded"]


def test_inspection_flags_duplicates_missing_values_and_accounting_errors():
    data = pd.DataFrame(generate_records(days=1))
    data.loc[0, "menu_category"] = None
    data.loc[1, "prepared_kg"] = str(float(data.loc[1, "prepared_kg"]) + 2)
    data = pd.concat([data, data.iloc[[2]]], ignore_index=True)
    result = inspect_dataset(data)
    assert result["duplicate_records"] == 1
    assert result["accounting_violations"] == 1
    missing = result["missing"].set_index("column")["missing_cells"]
    assert missing["menu_category"] == 1


def test_rainfall_iqr_flags_explain_zero_inflated_distribution():
    result = inspect_dataset(pd.DataFrame(generate_records(days=365, seed=395)))
    rainfall = result["rainfall_distribution"]
    assert rainfall["record_count"] == 365 * 4
    assert rainfall["zero_count"] > rainfall["positive_count"]
    assert rainfall["zero_share"] > 0.5
    assert rainfall["positive_count"] == 365 * 4 - rainfall["zero_count"]
    assert rainfall["overall_iqr_flag_count"] == result["outliers_iqr"]["rainfall_mm"]
    assert "zero-inflated" in rainfall["interpretation"]
