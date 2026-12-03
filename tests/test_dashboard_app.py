"""Headless smoke tests for each Streamlit dashboard section."""

from pathlib import Path
import re
from datetime import date

import pandas as pd
from streamlit.testing.v1 import AppTest
from src.data_generator import generate_records


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
PAGES = (
    "Overview",
    "Demand Prediction",
    "Waste Analytics",
    "Data Management",
    "Model Selection & Experiments",
    "Model Evaluation",
    "Reports",
)


def test_all_dashboard_pages_render_without_exceptions() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    assert app.radio(key="dashboard_page").options == list(PAGES)
    for page in PAGES[1:]:
        app.radio(key="dashboard_page").set_value(page).run()
        assert not app.exception, f"{page} raised: {app.exception}"
        if page == "Data Management":
            assert app.selectbox(key="upload_source_type").value == "Choose source…"


def test_active_dataset_selection_is_shared_across_analytics_pages() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    demo = pd.DataFrame(generate_records(days=2))
    app.session_state["dashboard_uploaded_frame"] = demo
    app.session_state["dashboard_upload_name"] = "small_demo.csv"
    app.session_state["dashboard_upload_type"] = "synthetic"
    app.run()
    app.radio(key="dashboard_selected_source").set_value("Uploaded file").run()
    assert not app.exception
    assert any("SYNTHETIC DATA" in item.value and "8 rows" in item.value for item in app.caption)

    app.radio(key="dashboard_page").set_value("Waste Analytics").run()
    assert not app.exception
    assert any("small_demo.csv · synthetic upload" in item.value for item in app.caption)
    assert any("8 records" in item.value for item in app.caption)

    app.radio(key="dashboard_page").set_value("Reports").run()
    assert not app.exception
    assert any("small_demo.csv · synthetic upload" in item.value for item in app.caption)
    assert any("8 matching records" in item.value for item in app.caption)

    app.radio(key="dashboard_selected_source").set_value("Synthetic sample").run()
    assert not app.exception
    assert any("SYNTHETIC DATA" in item.value and "1,460 rows" in item.value for item in app.caption)
    app.radio(key="dashboard_page").set_value("Waste Analytics").run()
    assert not app.exception
    assert any("data/synthetic/mess_food_synthetic.csv" in item.value for item in app.caption)


def test_prediction_form_uses_updated_attendance_on_each_submission() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.radio(key="dashboard_page").set_value("Demand Prediction").run()
    assert all(widget.label != "Menu category" for widget in app.selectbox)
    estimates: list[float] = []
    for attendance in (200, 420):
        app.number_input(key="prediction_expected_students").set_value(attendance)
        app.form_submit_button[0].click().run()
        assert not app.exception, f"Prediction submission raised: {app.exception}"
        messages = [item.value for item in app.success if "Estimated consumption" in item.value]
        assert len(messages) == 1
        estimates.append(float(re.search(r"([\d,]+\.\d{2}) kg", messages[0]).group(1).replace(",", "")))
    assert estimates[0] != estimates[1]


def test_prediction_page_warns_and_withholds_estimate_outside_training_range() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.radio(key="dashboard_page").set_value("Demand Prediction").run()
    app.number_input(key="prediction_expected_students").set_value(2200)
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert any("outside the synthetic training range" in item.value for item in app.warning)
    assert not any("Estimated consumption" in item.value for item in app.success)


def test_overview_summary_and_charts_follow_active_date_and_meal_filters() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    app.date_input(key="overview_dates").set_value((date(2025, 1, 1), date(2025, 1, 1))).run()
    assert not app.exception
    assert any("4 matching records" in item.value for item in app.caption)
    app.multiselect(key="overview_meals").set_value(["Lunch"]).run()
    assert not app.exception
    assert any("1 matching records" in item.value for item in app.caption)
