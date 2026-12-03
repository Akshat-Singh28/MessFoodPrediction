"""Tests for dashboard source, validation, filtering, and metric utilities."""

import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dashboard_utils import (
    filter_records,
    load_model_bundle,
    regression_metrics,
    record_upload_result,
    source_status,
    summary_totals,
    validate_uploaded_csv,
)
from src.data_generator import FIELDS, generate_records


def make_csv_bytes(*, include_source_column: bool = True, days: int = 2) -> bytes:
    rows = generate_records(days=days)
    fields = list(FIELDS)
    if not include_source_column:
        fields.remove("dataset_type")
        rows = [{key: value for key, value in row.items() if key != "dataset_type"} for row in rows]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


class DashboardUploadTests(unittest.TestCase):
    def test_valid_synthetic_upload_is_labeled_synthetic(self) -> None:
        result = validate_uploaded_csv(make_csv_bytes(), "synthetic")
        self.assertTrue(result.is_valid, result.report.errors)
        self.assertEqual(source_status(result.data), "SYNTHETIC DATA")
        self.assertFalse(result.added_source_label_in_memory)

    def test_real_upload_without_source_column_is_labeled_in_memory(self) -> None:
        original = make_csv_bytes(include_source_column=False)
        result = validate_uploaded_csv(original, "real")
        self.assertTrue(result.is_valid, result.report.errors)
        self.assertTrue(result.added_source_label_in_memory)
        self.assertEqual(source_status(result.data), "REAL DATA")
        self.assertNotIn(b"dataset_type", original)
        self.assertTrue(any("user-declared" in item for item in result.report.warnings))

    def test_project_synthetic_csv_passes_with_explicit_synthetic_source(self) -> None:
        csv_path = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "mess_food_synthetic.csv"
        result = validate_uploaded_csv(csv_path.read_bytes(), "synthetic")
        self.assertTrue(result.is_valid, result.report.errors[:5])
        self.assertEqual(result.report.rows_checked, 365 * 4)
        self.assertEqual(source_status(result.data), "SYNTHETIC DATA")

    def test_synthetic_file_cannot_be_declared_real(self) -> None:
        original = make_csv_bytes()
        result = validate_uploaded_csv(original, "real")
        self.assertFalse(result.is_valid)
        self.assertIn("file declares", result.report.errors[0])
        self.assertIn("synthetic", result.report.errors[0])
        self.assertEqual(source_status(pd.DataFrame([{"dataset_type": "synthetic"}])), "SYNTHETIC DATA")
        self.assertIn(b"dataset_type", original)

    def test_data_source_synthetic_marker_cannot_be_declared_real(self) -> None:
        rows = generate_records(days=1)
        fields = [field for field in FIELDS if field != "dataset_type"] + ["data_source"]
        rows = [{**{key: value for key, value in row.items() if key != "dataset_type"}, "data_source": "synthetic"} for row in rows]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        original = buffer.getvalue().encode("utf-8")

        result = validate_uploaded_csv(original, "real")

        self.assertFalse(result.is_valid)
        self.assertIn("file declares", result.report.errors[0])
        self.assertIn("synthetic", result.report.errors[0])
        self.assertEqual(source_status(pd.DataFrame([{"dataset_type": "synthetic"}])), "SYNTHETIC DATA")

    @staticmethod
    def legacy_demo_csv(*, days: int = 2) -> bytes:
        rows = generate_records(days=days)
        fields = [
            "date", "meal_period", "expected_students", "actual_students", "menu_category",
            "exam_day", "holiday", "special_event", "temperature_c", "rainfall_mm",
            "prepared_kg", "consumed_kg", "leftover_kg", "discarded_kg", "data_source",
        ]
        result_rows = []
        for row in rows:
            converted = {key: value for key, value in row.items() if key not in {"dataset_type", "edible_leftover_kg", "discarded_waste_kg"}}
            converted["meal_period"] = "Evening Snacks" if converted["meal_period"] == "Snacks" else converted["meal_period"]
            converted["leftover_kg"] = row["edible_leftover_kg"]
            converted["discarded_kg"] = row["discarded_waste_kg"]
            converted["data_source"] = "synthetic"
            result_rows.append(converted)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)
        return buffer.getvalue().encode("utf-8")

    def test_legacy_demo_columns_normalize_and_validate_as_synthetic(self) -> None:
        original = self.legacy_demo_csv()
        result = validate_uploaded_csv(original, "synthetic")
        self.assertTrue(result.is_valid, result.report.errors)
        self.assertEqual(result.report.rows_checked, 8)
        self.assertEqual(source_status(result.data), "SYNTHETIC DATA")
        self.assertIn("edible_leftover_kg", result.data.columns)
        self.assertIn("discarded_waste_kg", result.data.columns)
        self.assertIn("dataset_type", result.data.columns)
        self.assertNotIn("leftover_kg", result.data.columns)
        self.assertNotIn("discarded_kg", result.data.columns)
        self.assertNotIn("data_source", result.data.columns)
        self.assertEqual(set(result.data["meal_period"]), {"Breakfast", "Lunch", "Snacks", "Dinner"})
        self.assertTrue(any("leftover_kg" in warning for warning in result.report.warnings))
        self.assertEqual(original[:], self.legacy_demo_csv())

    def test_legacy_synthetic_demo_is_rejected_when_declared_real(self) -> None:
        result = validate_uploaded_csv(self.legacy_demo_csv(), "real")
        self.assertFalse(result.is_valid)
        self.assertIn("synthetic demonstration data", result.report.errors[0])

    def test_legacy_alias_conflicts_are_rejected(self) -> None:
        rows = generate_records(days=1)
        row = rows[0]
        row["leftover_kg"] = "999"
        fields = list(FIELDS) + ["leftover_kg"]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
        result = validate_uploaded_csv(buffer.getvalue().encode(), "synthetic")
        self.assertFalse(result.is_valid)
        self.assertIn("conflicting values", result.report.errors[0])

    def test_invalid_numeric_value_and_missing_column_are_rejected_after_normalization(self) -> None:
        source = self.legacy_demo_csv().decode("utf-8")
        records = list(csv.DictReader(io.StringIO(source)))
        records[0]["expected_students"] = "not-a-number"
        numeric_buffer = io.StringIO(newline="")
        numeric_writer = csv.DictWriter(numeric_buffer, fieldnames=list(records[0]))
        numeric_writer.writeheader()
        numeric_writer.writerows(records)
        numeric_result = validate_uploaded_csv(numeric_buffer.getvalue().encode(), "synthetic")
        self.assertFalse(numeric_result.is_valid)
        self.assertTrue(any("finite number" in error for error in numeric_result.report.errors))
        missing_fields = [name for name in records[0] if name != "rainfall_mm"]
        records_without_rainfall = [{key: value for key, value in record.items() if key != "rainfall_mm"} for record in records]
        missing_buffer = io.StringIO(newline="")
        missing_writer = csv.DictWriter(missing_buffer, fieldnames=missing_fields)
        missing_writer.writeheader()
        missing_writer.writerows(records_without_rainfall)
        missing_result = validate_uploaded_csv(missing_buffer.getvalue().encode(), "synthetic")
        self.assertFalse(missing_result.is_valid)
        self.assertTrue(any("Missing required columns" in error for error in missing_result.report.errors))

    def test_failed_candidate_does_not_replace_active_upload(self) -> None:
        active_frame = pd.DataFrame([{"dataset_type": "synthetic", "value": 1}])
        state = {
            "dashboard_uploaded_frame": active_frame,
            "dashboard_upload_name": "valid.csv",
            "dashboard_upload_type": "synthetic",
            "dashboard_selected_source": "Uploaded file",
            "dashboard_pending_source": "Uploaded file",
        }
        bad = validate_uploaded_csv(b"date,meal_period\n2025-01-01,Lunch\n", "real")
        record_upload_result(state, bad, "bad.csv")
        self.assertIs(state["dashboard_uploaded_frame"], active_frame)
        self.assertEqual(state["dashboard_upload_name"], "valid.csv")
        self.assertEqual(state["dashboard_upload_type"], "synthetic")
        self.assertEqual(state["dashboard_selected_source"], "Uploaded file")

    def test_unlabelled_file_requires_a_valid_explicit_source(self) -> None:
        original = make_csv_bytes(include_source_column=False)
        with self.assertRaisesRegex(ValueError, "source_type must be 'real' or 'synthetic'"):
            validate_uploaded_csv(original, "")
        result = validate_uploaded_csv(original, "synthetic")
        self.assertTrue(result.is_valid, result.report.errors)
        self.assertEqual(source_status(result.data), "SYNTHETIC DATA")
        self.assertTrue(any("not independently verified" in warning for warning in result.report.warnings))

    def test_failure_does_not_modify_uploaded_bytes(self) -> None:
        original = make_csv_bytes()
        before = original[:]
        result = validate_uploaded_csv(original, "real")
        self.assertFalse(result.is_valid)
        self.assertEqual(original, before)

    def test_duplicate_csv_headers_are_reported(self) -> None:
        result = validate_uploaded_csv(b"date,date\n2025-01-01,2025-01-02\n", "synthetic")
        self.assertFalse(result.is_valid)
        self.assertIn("duplicate column name", result.report.errors[0])

    def test_invalid_upload_reports_required_schema_errors(self) -> None:
        result = validate_uploaded_csv(b"date,meal_period\n2025-01-01,Lunch\n", "real")
        self.assertFalse(result.is_valid)
        self.assertTrue(any("Missing required columns" in error for error in result.report.errors))

    def test_ragged_csv_rows_are_rejected(self) -> None:
        result = validate_uploaded_csv(b"a,b\n1\n", "real")
        self.assertFalse(result.is_valid)
        self.assertTrue(any("header has" in error for error in result.report.errors))

    def test_missing_model_artifacts_raise_clear_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "Selected model artifact was not found"):
                load_model_bundle(root / "missing.joblib", root / "metadata.json")
            (root / "present.joblib").write_bytes(b"placeholder")
            with self.assertRaisesRegex(FileNotFoundError, "Model metadata was not found"):
                load_model_bundle(root / "present.joblib", root / "missing.json")


class DashboardCalculationTests(unittest.TestCase):
    def test_summary_uses_discarded_waste_over_prepared_denominator(self) -> None:
        data = pd.DataFrame([{
            "date": "2025-01-01", "prepared_kg": "10", "consumed_kg": "7",
            "edible_leftover_kg": "2", "discarded_waste_kg": "1",
        }])
        summary = summary_totals(data)
        self.assertEqual(summary["discarded_pct_prepared"], 10.0)
        self.assertEqual(summary["edible_leftover_kg"], 2.0)

    def test_zero_prepared_total_has_zero_rate(self) -> None:
        data = pd.DataFrame([{
            "date": "2025-01-01", "prepared_kg": "0", "consumed_kg": "0",
            "edible_leftover_kg": "0", "discarded_waste_kg": "0",
        }])
        self.assertEqual(summary_totals(data)["discarded_pct_prepared"], 0.0)

    def test_regression_metrics_are_computed_in_expected_units(self) -> None:
        metrics = regression_metrics([1, 2, 3], [2, 2, 4])
        self.assertAlmostEqual(metrics["mae"], 2 / 3)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(2 / 3))
        self.assertAlmostEqual(metrics["r2"], 0.0)

    def test_invalid_date_filter_returns_empty_frame(self) -> None:
        data = pd.DataFrame([{
            "date": "2025-01-01", "meal_period": "Lunch", "prepared_kg": "10",
            "consumed_kg": "8", "edible_leftover_kg": "1", "discarded_waste_kg": "1",
        }])
        filtered = filter_records(data, pd.Timestamp("2025-01-02").date(), pd.Timestamp("2025-01-01").date())
        self.assertTrue(filtered.empty)


if __name__ == "__main__":
    unittest.main()
