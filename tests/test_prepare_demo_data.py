"""Tests for honest, non-destructive preparation of a synthetic demo export."""

import csv
from pathlib import Path

import pytest

from src.data_generator import FIELDS, generate_records
from src.dashboard_utils import source_status, validate_uploaded_csv
from src.prepare_demo_data import OUTPUT_EXTRA_FIELD, WASTE_PROVENANCE, prepare_demo_file, prepare_demo_rows


def old_demo_fixture(days: int = 2) -> tuple[list[str], list[dict[str, str]]]:
    generated = generate_records(days=days)
    columns = [field for field in FIELDS if field not in {"dataset_type", "edible_leftover_kg", "discarded_waste_kg"}]
    columns += ["leftover_kg", "discarded_kg", "data_source"]
    rows = []
    for row in generated:
        renamed = {key: str(value) for key, value in row.items() if key not in {"dataset_type", "edible_leftover_kg", "discarded_waste_kg"}}
        renamed["meal_period"] = "Evening Snacks" if renamed["meal_period"] == "Snacks" else renamed["meal_period"]
        renamed["leftover_kg"] = str(row["edible_leftover_kg"])
        renamed["discarded_kg"] = str(row["discarded_waste_kg"])
        renamed["data_source"] = "synthetic"
        rows.append(renamed)
    return columns, rows


def test_maps_existing_demo_waste_values_and_keeps_synthetic_provenance() -> None:
    columns, source_rows = old_demo_fixture()
    output_columns, prepared = prepare_demo_rows(columns, source_rows)

    assert len(prepared) == 8
    assert "dataset_type" in output_columns
    assert OUTPUT_EXTRA_FIELD in output_columns
    assert {row["meal_period"] for row in prepared} == {"Breakfast", "Lunch", "Snacks", "Dinner"}
    assert all(row["dataset_type"] == "synthetic" for row in prepared)
    assert all(row[OUTPUT_EXTRA_FIELD] == WASTE_PROVENANCE for row in prepared)
    for source, output in zip(source_rows, prepared):
        assert output["edible_leftover_kg"] == source["leftover_kg"]
        assert output["discarded_waste_kg"] == source["discarded_kg"]
        lhs = float(output["prepared_kg"])
        rhs = sum(float(output[name]) for name in ("consumed_kg", "edible_leftover_kg", "discarded_waste_kg"))
        assert abs(lhs - rhs) <= 1e-6

    csv_path = _write_csv(output_columns, prepared)
    result = validate_uploaded_csv(csv_path, "synthetic")
    assert result.is_valid, result.report.errors
    assert source_status(result.data) == "SYNTHETIC DATA"


def test_rejects_demo_rows_without_explicit_synthetic_source_marker() -> None:
    columns, rows = old_demo_fixture(days=1)
    rows[0]["data_source"] = "real"
    with pytest.raises(ValueError, match="requires every source marker to be 'synthetic'"):
        prepare_demo_rows(columns, rows)


def test_does_not_guess_when_both_alias_and_canonical_values_conflict() -> None:
    columns, rows = old_demo_fixture(days=1)
    columns.append("edible_leftover_kg")
    rows[0]["edible_leftover_kg"] = "999"
    with pytest.raises(ValueError, match="conflicting values"):
        prepare_demo_rows(columns, rows)


def test_file_preparation_preserves_original_and_refuses_to_overwrite(tmp_path: Path) -> None:
    source_columns, source_rows = old_demo_fixture(days=1)
    source_path = tmp_path / "source.csv"
    with source_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=source_columns)
        writer.writeheader()
        writer.writerows(source_rows)
    original_bytes = source_path.read_bytes()
    output_path = tmp_path / "prepared" / "demo_synthetic.csv"

    assert prepare_demo_file(source_path, output_path) == 4
    assert source_path.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        prepare_demo_file(source_path, output_path)


def _write_csv(columns: list[str], rows: list[dict[str, str]]) -> bytes:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")
