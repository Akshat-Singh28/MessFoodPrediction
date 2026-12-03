"""Tests for explicitly synthetic EDA output."""

from src.data_generator import FIELDS, generate_records
from src.explore_data import build_report


def test_eda_report_explains_zero_inflated_rainfall_review_flags():
    rows = [{key: str(value) for key, value in row.items()} for row in generate_records(days=365, seed=395)]
    report = build_report(list(FIELDS), rows)
    assert "Synthetic development data only" in report
    assert "Rainfall distribution and IQR review flags" in report
    assert "zero-inflated mixture" in report
    assert "review flags, not automatic errors" in report
    assert "Positive-rain quantile" in report
