"""Descriptive inspection helpers for the dashboard's active dataset."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_generator import ACCOUNTING_TOLERANCE_KG, MEALS

PRE_MEAL_NUMERIC = ("expected_students", "temperature_c", "rainfall_mm")
OUTCOME_COLUMNS = ("actual_students", "prepared_kg", "consumed_kg", "edible_leftover_kg", "discarded_waste_kg")
QUANTITY_COLUMNS = ("prepared_kg", "consumed_kg", "edible_leftover_kg", "discarded_waste_kg")


def inspect_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Return counts, descriptive summaries, checks, and associations (not causes)."""
    frame = data.copy()
    parsed_dates = pd.to_datetime(frame.get("date", pd.Series(dtype=str)), errors="coerce")
    missing = frame.isna().sum().add(frame.astype("string").apply(lambda column: column.str.strip().eq("").sum()))
    numeric = frame.select_dtypes(include=["number"]).copy()
    for column in ("expected_students", "actual_students", "temperature_c", "rainfall_mm", *QUANTITY_COLUMNS):
        if column in frame:
            numeric[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric = numeric.select_dtypes(include=["number"])
    statistics = numeric.describe().T if not numeric.empty else pd.DataFrame()
    rainfall_distribution: dict[str, Any] = {}
    if "rainfall_mm" in numeric:
        rainfall = numeric["rainfall_mm"].dropna()
        positive_rainfall = rainfall[rainfall > 0]
        positive_quantiles = positive_rainfall.quantile([0, .25, .5, .75, .9, .95, .99, 1]) if not positive_rainfall.empty else pd.Series(dtype=float)
        rainfall_q1, rainfall_q3 = rainfall.quantile([.25, .75]) if not rainfall.empty else (0.0, 0.0)
        rainfall_fence = float(rainfall_q3 + 1.5 * (rainfall_q3 - rainfall_q1))
        rainfall_distribution = {
            "record_count": int(len(rainfall)),
            "zero_count": int((rainfall == 0).sum()),
            "zero_share": float((rainfall == 0).mean()) if not rainfall.empty else 0.0,
            "positive_count": int(len(positive_rainfall)),
            "positive_quantiles_mm": {str(key): float(value) for key, value in positive_quantiles.items()},
            "overall_iqr_upper_fence_mm": rainfall_fence,
            "overall_iqr_flag_count": int((rainfall > rainfall_fence).sum()),
            "interpretation": "The overall rainfall distribution is zero-inflated; positive values above the overall IQR fence are review flags, not invalid records.",
        }
    outliers: dict[str, int] = {}
    for column in (*PRE_MEAL_NUMERIC, "consumed_kg", "discarded_waste_kg"):
        if column not in numeric:
            continue
        values = numeric[column].dropna()
        if values.empty:
            outliers[column] = 0
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        outliers[column] = int(((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum())

    accounting_violations = 0
    if set(QUANTITY_COLUMNS).issubset(frame.columns):
        components = numeric[list(QUANTITY_COLUMNS)]
        valid = components.notna().all(axis=1)
        delta = (components["prepared_kg"] - components[["consumed_kg", "edible_leftover_kg", "discarded_waste_kg"]].sum(axis=1)).abs()
        accounting_violations = int((valid & (delta > ACCOUNTING_TOLERANCE_KG)).sum())
    meal_counts = frame.get("meal_period", pd.Series(dtype=str)).value_counts(dropna=False).rename_axis("meal_period").reset_index(name="records")
    invalid_meals = int((~frame.get("meal_period", pd.Series(index=frame.index, dtype=str)).isin(MEALS)).sum())
    invalid_dates = int(parsed_dates.isna().sum())
    missing_dates = 0
    invalid_meal_slots = 0
    if parsed_dates.notna().any() and "meal_period" in frame:
        valid_dates = parsed_dates.dropna().dt.normalize()
        full_range = pd.date_range(valid_dates.min(), valid_dates.max(), freq="D")
        missing_dates = len(full_range.difference(pd.DatetimeIndex(valid_dates.unique())))
        slots = frame.loc[parsed_dates.notna(), ["meal_period"]].copy()
        slots["_date"] = parsed_dates.loc[parsed_dates.notna()].dt.normalize()
        counts = slots.groupby(["_date", "meal_period"], dropna=False).size()
        invalid_meal_slots = int((counts != 1).sum()) + sum((day, meal) not in counts.index for day in pd.DatetimeIndex(valid_dates.unique()) for meal in MEALS)
    invalid_negative_fields = ("expected_students", "actual_students", "rainfall_mm", *QUANTITY_COLUMNS)
    negative_quantities = int(sum((numeric[column] < 0).sum() for column in invalid_negative_fields if column in numeric))
    correlations: dict[str, float | None] = {}
    if "consumed_kg" in numeric:
        for feature in PRE_MEAL_NUMERIC:
            if feature in numeric and numeric[feature].nunique(dropna=True) > 1:
                correlations[feature] = float(numeric[feature].corr(numeric["consumed_kg"]))
            else:
                correlations[feature] = None
    meal_means = frame.assign(consumed_kg=pd.to_numeric(frame.get("consumed_kg"), errors="coerce")).groupby("meal_period", dropna=False)["consumed_kg"].mean().rename("mean_consumed_kg").reset_index() if {"meal_period", "consumed_kg"}.issubset(frame.columns) else pd.DataFrame()
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "date_start": parsed_dates.min().date().isoformat() if parsed_dates.notna().any() else None,
        "date_end": parsed_dates.max().date().isoformat() if parsed_dates.notna().any() else None,
        "meal_counts": meal_counts,
        "missing": missing.rename_axis("column").reset_index(name="missing_cells"),
        "duplicate_records": int(frame.duplicated().sum()),
        "invalid_dates": invalid_dates,
        "invalid_meals": invalid_meals,
        "negative_invalid_values": negative_quantities,
        "accounting_violations": accounting_violations,
        "missing_dates": missing_dates,
        "invalid_meal_slots": invalid_meal_slots,
        "accounting_tolerance_kg": ACCOUNTING_TOLERANCE_KG,
        "statistics": statistics,
        "outliers_iqr": outliers,
        "rainfall_distribution": rainfall_distribution,
        "premeal_target_correlations": correlations,
        "meal_mean_consumption": meal_means,
        "menu_category_mean_consumption": frame.assign(consumed_kg=pd.to_numeric(frame.get("consumed_kg"), errors="coerce")).groupby("menu_category", dropna=False)["consumed_kg"].mean().rename("mean_consumed_kg").reset_index() if {"menu_category", "consumed_kg"}.issubset(frame.columns) else pd.DataFrame(),
        "feature_availability": {
            "prediction_time": ["expected_students", "meal_period", "date-derived weekday/month", "exam_day", "holiday", "special_event", "forecast temperature/rainfall"],
            "excluded_optional_context": ["menu_category (retained in the source data but omitted from the prediction form after a validation-only ablation showed little benefit)"],
            "post_meal_excluded": list(OUTCOME_COLUMNS),
        },
    }
