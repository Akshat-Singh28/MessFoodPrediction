"""Prepare a separate canonical, synthetic demo CSV from a demo export.

This script maps equivalent source column names; it does not create or estimate
food quantities. All source values remain synthetic and are never real
measurements. Output files are created exclusively and are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

from src.data_generator import FIELDS
from src.data_validation import validate_rows

WASTE_PROVENANCE = "synthetic demo source values; mapped from source column names; not real measured observations"
OUTPUT_EXTRA_FIELD = "waste_values_provenance"
ALIASES = {
    "edible_leftover_kg": "leftover_kg",
    "discarded_waste_kg": "discarded_kg",
}
MEAL_ALIASES = {"Evening Snacks": "Snacks"}


def prepare_demo_rows(columns: list[str], rows: Iterable[dict[str, str]]) -> tuple[list[str], list[dict[str, str]]]:
    """Map the demo export to the project schema and validate its provenance.

    `leftover_kg` and `discarded_kg` are mapped directly because both quantities
    are present separately and their sum with consumed food reconciles to the
    source's prepared quantity. No missing food amounts are imputed.
    """
    source_rows = list(rows)
    missing = [field for field in FIELDS if field != "dataset_type" and field not in columns and ALIASES.get(field) not in columns]
    if missing:
        raise ValueError(f"Source CSV is missing required fields or aliases: {', '.join(missing)}")
    if "dataset_type" not in columns and "data_source" not in columns:
        raise ValueError("Source CSV needs dataset_type or data_source so its synthetic status is explicit")
    if not source_rows:
        raise ValueError("Source CSV contains no records")

    output: list[dict[str, str]] = []
    for row_number, source in enumerate(source_rows, start=2):
        labels = [source.get(name, "").strip().lower() for name in ("dataset_type", "data_source") if name in columns]
        if not labels or any(label != "synthetic" for label in labels):
            raise ValueError(
                f"Row {row_number}: demo preparation requires every source marker to be 'synthetic'; "
                "the file will not be relabeled as synthetic or real."
            )

        prepared: dict[str, str] = {}
        for field in FIELDS:
            if field == "dataset_type":
                prepared[field] = "synthetic"
                continue
            source_name = field
            alias = ALIASES.get(field)
            if alias and alias in columns:
                canonical_value = (source.get(field) or "").strip() if field in columns else ""
                alias_value = (source.get(alias) or "").strip()
                if canonical_value and alias_value and canonical_value != alias_value:
                    raise ValueError(f"Row {row_number}: conflicting values in '{field}' and its alias '{alias}'")
                if not canonical_value:
                    source_name = alias
            value = (source.get(source_name) or "").strip()
            if field == "meal_period":
                value = MEAL_ALIASES.get(value, value)
            prepared[field] = value
        prepared[OUTPUT_EXTRA_FIELD] = WASTE_PROVENANCE
        output.append(prepared)

    output_fields = [*FIELDS, OUTPUT_EXTRA_FIELD]
    report = validate_rows(output_fields, output, expected_dataset_type="synthetic", expected_days=None)
    if not report.is_valid:
        raise ValueError("Prepared demo data failed project validation: " + "; ".join(report.errors[:12]))
    return output_fields, output


def prepare_demo_file(source_path: Path, output_path: Path) -> int:
    """Write a validated synthetic demo copy without overwriting any file."""
    with source_path.open("r", newline="", encoding="utf-8-sig") as source_file:
        reader = csv.DictReader(source_file)
        if reader.fieldnames is None:
            raise ValueError("Source CSV is empty or has no header")
        fields, rows = prepare_demo_rows(list(reader.fieldnames), reader)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Original demo CSV; left unchanged")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/demo/mess_food_realistic_demo_prepared_synthetic.csv"),
        help="New output path; existing files are never overwritten",
    )
    args = parser.parse_args()
    try:
        count = prepare_demo_file(args.input, args.output)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared {count} synthetic demo rows at {args.output}")
    print("Waste quantities were mapped from source columns; none are real measured observations or imputed values.")
    print("Upload using the explicit 'synthetic' source selection.")


if __name__ == "__main__":
    main()
