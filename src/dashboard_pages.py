"""Streamlit page renderers for the university mess analytics dashboard."""

from __future__ import annotations

import hashlib
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import MEALS
from src.dataset_inspection import inspect_dataset
from src.experiments import run_experiment
from src.dashboard_utils import (
    EXPERIMENTS_DIR,
    FEATURE_IMPORTANCE_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    TEST_PREDICTIONS_PATH,
    SYNTHETIC_CSV,
    analytics_summary,
    daily_summary,
    filter_records,
    load_model_comparison,
    load_test_predictions,
    meal_summary,
    menu_category_summary,
    prepare_analysis_frame,
    regression_metrics,
    record_upload_result,
    source_status,
    summary_totals,
    validate_uploaded_csv,
)
from src.predict import expected_students_support_warning, predict_with_pipeline

SYNTHETIC_MODEL_WARNING = (
    "Experimental model trained and evaluated on synthetic data. These results do not establish "
    "real-world accuracy. Use the estimate for demonstration only."
)
FOOD_LABELS = {
    "prepared_kg": "Prepared food",
    "consumed_kg": "Consumed food",
    "edible_leftover_kg": "Edible leftovers",
    "discarded_waste_kg": "Discarded waste",
}


def _source_badge(data: pd.DataFrame) -> None:
    status = source_status(data)
    color = "green" if status == "REAL DATA" else "blue" if status == "SYNTHETIC DATA" else "orange"
    st.badge(status, color=color)


def _active_dataset_note(data: pd.DataFrame | None, source_name: str) -> None:
    """Make clear which selected dataset powers the current data analytics."""
    if data is None:
        st.error("No valid dataset is active. Select the synthetic sample or a validated upload in the sidebar.")
        return
    _source_badge(data)
    totals = summary_totals(data)
    st.caption(
        f"Active analytics data: {source_name} · {totals['records']:,} records · "
        f"{totals['date_start']} to {totals['date_end']}"
    )


def _chart_layout(figure: go.Figure, height: int = 350) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 54, "r": 24, "t": 64, "b": 48},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#1d2939", "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "entrywidth": 110},
        autosize=True,
    )
    return figure


def render_overview(data: pd.DataFrame | None, source_name: str) -> None:
    st.title("Mess Food Demand & Waste")
    st.write("Monitor recorded meal quantities and explore an experimental pre-meal consumption estimate.")
    if data is None:
        st.error("No valid dataset is active. Check the data source or load a valid CSV in Data Management.")
        return
    _source_badge(data)
    start_date, end_date, meals = _date_filter(data, "overview")
    if start_date is None or end_date is None:
        st.info("Choose a valid date range to continue.")
        return
    filtered = filter_records(data, start_date, end_date, meals)
    if filtered.empty:
        st.info("No records match the selected date and meal filters.")
        return
    totals = summary_totals(filtered)
    st.caption(f"Source: {source_name} · {totals['records']:,} matching records · {totals['date_start']} to {totals['date_end']}")

    cols = st.columns(4)
    cards = [
        ("Prepared", totals["prepared_kg"], "kg"),
        ("Consumed", totals["consumed_kg"], "kg"),
        ("Edible leftovers", totals["edible_leftover_kg"], "kg"),
        ("Discarded waste", totals["discarded_waste_kg"], "kg"),
    ]
    for column, (label, value, unit) in zip(cols, cards):
        column.metric(label, f"{value:,.1f} {unit}", border=True)
    st.caption(f"Discarded-waste rate: {totals['discarded_pct_prepared']:.2f}% of prepared food (discarded_waste_kg ÷ prepared_kg). Edible leftovers are separate.")

    with st.expander("Dataset inspection and learning notes"):
        inspection = inspect_dataset(filtered)
        st.caption("The inspection counts, summaries, and charts below use the active dataset and the date/meal filters selected above.")
        st.warning("The project sample is synthetic demonstration data. Descriptive patterns and model metrics do not establish real university outcomes.")
        st.markdown("**What this project predicts:** consumed kilograms per meal, using only information available before service. This is a regression problem because the target is continuous.")
        st.markdown("**Keep quantities distinct:** expected students are a pre-meal estimate; actual students are a simulated or recorded post-meal count. Prepared food, consumed food, edible leftovers, and discarded waste are separate measurements that must balance within the documented tolerance.")
        st.markdown(f"**Dataset:** {inspection['rows']:,} records × {inspection['columns']} columns · {inspection['date_start']} to {inspection['date_end']}.")
        st.markdown("**Meal-period counts**")
        st.dataframe(inspection["meal_counts"], hide_index=True, width="stretch")
        check_columns = st.columns(4)
        check_columns[0].metric("Missing cells", int(inspection["missing"]["missing_cells"].sum()))
        check_columns[1].metric("Duplicate rows", inspection["duplicate_records"])
        check_columns[2].metric("Invalid dates / meals", f"{inspection['invalid_dates']} / {inspection['invalid_meals']}")
        check_columns[3].metric("Accounting violations", inspection["accounting_violations"])
        st.caption(f"Coverage gaps: {inspection['missing_dates']} dates · duplicate date/meal slots: {inspection['invalid_meal_slots']} · negative invalid values: {inspection['negative_invalid_values']}. Food balance checked at absolute tolerance {inspection['accounting_tolerance_kg']:g} kg.")
        st.caption("Outliers below use the 1.5×IQR rule; they are review flags, not automatic errors.")
        st.markdown("**Numeric summary**")
        if not inspection["statistics"].empty:
            st.dataframe(inspection["statistics"].round(3), width="stretch")
        outlier_table = pd.DataFrame([{"feature": key, "IQR outlier rows": value} for key, value in inspection["outliers_iqr"].items()])
        if not outlier_table.empty:
            st.dataframe(outlier_table, hide_index=True, width="stretch")
        rainfall = inspection["rainfall_distribution"]
        if rainfall:
            st.markdown("**Rainfall distribution**")
            rain_cols = st.columns(3)
            rain_cols[0].metric("Zero-rain records", f"{rainfall['zero_count']:,} / {rainfall['record_count']:,}", f"{rainfall['zero_share']:.1%} of filtered records")
            rain_cols[1].metric("Positive-rain records", f"{rainfall['positive_count']:,}")
            rain_cols[2].metric("Overall IQR review flags", f"{rainfall['overall_iqr_flag_count']:,}", f"upper fence {rainfall['overall_iqr_upper_fence_mm']:.1f} mm")
            positive_quantiles = rainfall["positive_quantiles_mm"]
            if positive_quantiles:
                st.dataframe(pd.DataFrame([{"Positive rainfall quantile": label, "mm": value} for label, value in positive_quantiles.items()]), hide_index=True, width="stretch")
            st.caption(rainfall["interpretation"] + " Since 0 mm is common, the overall IQR fence applies to a zero-inflated mixture; use the positive-rain quantiles above to review amounts among rainy observations.")
        st.markdown("**Pre-meal numeric feature correlation with consumed_kg**")
        corr_frame = pd.DataFrame([{"feature": name, "correlation": value} for name, value in inspection["premeal_target_correlations"].items()])
        if not corr_frame.empty:
            st.dataframe(corr_frame, hide_index=True, width="stretch")
        if not inspection["meal_mean_consumption"].empty:
            st.markdown("**Average consumed_kg by meal in the active dataset**")
            st.dataframe(inspection["meal_mean_consumption"].round(2), hide_index=True, width="stretch")
        if not inspection["menu_category_mean_consumption"].empty:
            st.markdown("**Average consumed_kg by menu category in the active dataset**")
            st.dataframe(inspection["menu_category_mean_consumption"].round(2), hide_index=True, width="stretch")
        st.caption("Correlations describe association only. They do not show that a feature causes consumption to change.")
        st.markdown("**Feature availability**")
        st.write("Prediction-time inputs: " + ", ".join(inspection["feature_availability"]["prediction_time"]))
        st.write("Optional source context omitted from prediction: " + "; ".join(inspection["feature_availability"]["excluded_optional_context"]))
        st.write("Excluded post-meal fields: " + ", ".join(inspection["feature_availability"]["post_meal_excluded"]))

    with st.expander("How the ML workflow works"):
        st.markdown("1. **Define the target:** estimate `consumed_kg` before a meal.  2. **Validate and inspect:** check schema, missingness, duplicates, feasible values, and food accounting.  3. **Build features:** derive weekday/month and encode categories; exclude outcomes unavailable before service.  4. **Split by date:** train, validation, and test are chronological, with all meals from one date kept together.  5. **Compare candidates:** fit preprocessing on training dates, compare a mean baseline and four regressors on validation MAE.  6. **Select and evaluate:** choose by validation MAE, then report held-out test metrics once.  7. **Interpret cautiously:** inspect residuals and subgroup errors; synthetic results are not real-world evidence.")

    daily = daily_summary(filtered)
    meal = meal_summary(filtered)
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Daily food quantities")
        if daily.empty:
            st.info("No daily records to chart.")
        else:
            chart_data = daily.melt(id_vars="date", value_vars=["prepared_kg", "consumed_kg"], var_name="quantity", value_name="kg")
            chart_data["quantity"] = chart_data["quantity"].map(FOOD_LABELS)
            fig = px.line(chart_data, x="date", y="kg", color="quantity", color_discrete_sequence=["#315efb", "#16a6a0"])
            _chart_layout(fig, 360)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title="Food (kg)")
            st.plotly_chart(fig, width="stretch", alt="Daily prepared and consumed food quantities in kilograms.")
    with right:
        st.subheader("Meal-wise quantities")
        if meal.empty:
            st.info("No meal records to chart.")
        else:
            chart_data = meal.melt(id_vars="meal_period", value_vars=["prepared_kg", "consumed_kg"], var_name="quantity", value_name="kg")
            chart_data["quantity"] = chart_data["quantity"].map(FOOD_LABELS)
            fig = px.bar(chart_data, x="meal_period", y="kg", color="quantity", barmode="group", color_discrete_sequence=["#315efb", "#16a6a0"])
            _chart_layout(fig, 360)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title="Total food (kg)")
            st.plotly_chart(fig, width="stretch", alt="Prepared and consumed quantities compared across meal periods.")

    st.subheader("Recorded waste by meal")
    if meal.empty:
        st.info("No meal records available.")
    else:
        waste_data = meal.melt(id_vars="meal_period", value_vars=["edible_leftover_kg", "discarded_waste_kg"], var_name="category", value_name="kg")
        waste_data["category"] = waste_data["category"].map(FOOD_LABELS)
        fig = px.bar(waste_data, x="meal_period", y="kg", color="category", barmode="group", color_discrete_sequence=["#8a6ff0", "#e1844a"])
        _chart_layout(fig, 320)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title="Recorded quantity (kg)")
        st.plotly_chart(fig, width="stretch", alt="Edible leftovers and discarded waste totals by meal period.")


def render_prediction(model_bundle: tuple[Any, dict[str, Any]] | None, model_error: str | None) -> None:
    st.title("Demand Prediction")
    st.warning(SYNTHETIC_MODEL_WARNING)
    st.write("Estimate consumed food from information available before service. This estimate is not a guaranteed quantity and is not itself a preparation order.")
    st.caption("This saved model remains trained on the project's synthetic sample. Selecting an uploaded dataset changes recorded-data analytics, not model training or predictions.")
    if model_bundle is None:
        st.error(model_error or "The selected model is unavailable. Check the model artifact and metadata files.")
        return
    model, metadata = model_bundle
    st.caption(f"Model: {metadata['selected_model']} · target: {metadata['target_variable']} · synthetic training data")

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            prediction_date = st.date_input("Meal date", value=date.today())
            expected_students = st.number_input("Expected students", min_value=0, max_value=10000, value=420, step=1, key="prediction_expected_students")
            meal_period = st.selectbox("Meal period", MEALS)
        with col_b:
            exam_day = st.checkbox("Exam day")
            holiday = st.checkbox("Holiday")
            special_event = st.checkbox("Special event")
        with col_c:
            temperature_c = st.number_input("Temperature forecast (°C)", min_value=-90.0, max_value=65.0, value=27.0, step=0.5)
            rainfall_mm = st.number_input("Rainfall forecast (mm)", min_value=0.0, max_value=1000.0, value=0.0, step=1.0)
        buffer_pct = st.slider("Illustrative preparation reserve (%)", min_value=0, max_value=30, value=10, help="A planning assumption for uncertainty, not a learned model output or operationally validated value.")
        submitted = st.form_submit_button("Estimate consumption", type="primary")

    if submitted:
        inputs = {
            "date": prediction_date.isoformat(),
            "expected_students": int(expected_students),
            "meal_period": meal_period,
            "exam_day": exam_day,
            "holiday": holiday,
            "special_event": special_event,
            "temperature_c": float(temperature_c),
            "rainfall_mm": float(rainfall_mm),
        }
        supported_range = metadata.get("supported_input_ranges", {}).get("expected_students")
        range_warning = expected_students_support_warning(expected_students, supported_range)
        if range_warning:
            advice = "" if supported_range is None else f" Adjust expected students to {supported_range['min']} to {supported_range['max']} to receive an estimate within the model's observed attendance range."
            st.warning(range_warning + advice)
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                prediction = predict_with_pipeline(
                    model,
                    inputs,
                    supported_expected_students_range=supported_range,
                )
            except (ValueError, RuntimeError, KeyError) as error:
                st.error(f"Prediction could not be produced: {error}")
                return
        for item in caught:
            st.warning(str(item.message))
        st.success(f"Estimated consumption: **{prediction:,.2f} kg**")
        planning_amount = prediction * (1 + buffer_pct / 100)
        st.info(f"Illustrative preparation planning reference: **{planning_amount:,.2f} kg**, calculated as predicted consumption plus a {buffer_pct}% reserve. This reserve is an explicit assumption, not a validated recommendation; staff must account for portion size, service constraints, and local shortage risk.")
        st.caption("Predicted consumption is not actual consumption or a guaranteed amount to prepare. This model was trained on synthetic data.")


def _date_filter(data: pd.DataFrame, key_prefix: str) -> tuple[date | None, date | None, list[str]]:
    frame = prepare_analysis_frame(data)
    if frame.empty or frame["date"].isna().all():
        st.info("No valid dates are available for filtering.")
        return None, None, []
    min_date = frame["date"].min().date()
    max_date = frame["date"].max().date()
    col1, col2 = st.columns([1, 1])
    with col1:
        value = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date, key=f"{key_prefix}_dates")
    with col2:
        meals = st.multiselect("Meal periods", options=MEALS, default=list(MEALS), key=f"{key_prefix}_meals")
    if isinstance(value, tuple) and len(value) == 2:
        return value[0], value[1], meals
    if isinstance(value, date):
        return value, value, meals
    return None, None, meals


def render_waste_analytics(data: pd.DataFrame | None, source_name: str) -> None:
    st.title("Waste Analytics")
    st.write("Review recorded prepared food, edible leftovers, and discarded waste as separate quantities.")
    if data is None:
        _active_dataset_note(data, source_name)
        return
    _active_dataset_note(data, source_name)
    start_date, end_date, meals = _date_filter(data, "waste")
    if start_date is None or end_date is None:
        st.info("Choose a valid date range to continue.")
        return
    filtered = filter_records(data, start_date, end_date, meals)
    if filtered.empty:
        st.info("No records match the selected date and meal filters.")
        return
    totals = summary_totals(filtered)
    st.caption(f"Source: {source_name} · {len(filtered):,} records · Discarded waste percentage = discarded_waste_kg ÷ prepared_kg × 100.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Prepared food", f"{totals['prepared_kg']:,.1f} kg")
    c2.metric("Edible leftovers", f"{totals['edible_leftover_kg']:,.1f} kg")
    c3.metric("Discarded waste", f"{totals['discarded_waste_kg']:,.1f} kg", f"{totals['discarded_pct_prepared']:.2f}% of prepared")

    daily = daily_summary(filtered)
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Daily recorded leftovers and waste")
        trend = daily.melt(id_vars="date", value_vars=["edible_leftover_kg", "discarded_waste_kg"], var_name="category", value_name="kg")
        trend["category"] = trend["category"].map(FOOD_LABELS)
        fig = px.line(trend, x="date", y="kg", color="category", color_discrete_sequence=["#8a6ff0", "#e1844a"])
        _chart_layout(fig)
        fig.update_yaxes(title="Recorded quantity (kg)")
        fig.update_xaxes(title=None)
        st.plotly_chart(fig, width="stretch", alt="Daily edible leftovers and discarded waste over the selected dates.")
    with col_b:
        st.subheader("Meal-wise recorded quantities")
        meals_data = meal_summary(filtered).melt(id_vars="meal_period", value_vars=["prepared_kg", "consumed_kg", "edible_leftover_kg", "discarded_waste_kg"], var_name="quantity", value_name="kg")
        meals_data["quantity"] = meals_data["quantity"].map(FOOD_LABELS)
        fig = px.bar(meals_data, x="meal_period", y="kg", color="quantity", barmode="group")
        _chart_layout(fig)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title="Total quantity (kg)")
        st.plotly_chart(fig, width="stretch", alt="Prepared, consumed, leftover, and discarded quantities by meal period.")

    st.subheader("Menu-category summary")
    menu_data = menu_category_summary(filtered)
    fig = px.bar(menu_data, x="menu_category", y="discarded_waste_kg", color="discarded_pct_prepared", color_continuous_scale="Blues", hover_data=["prepared_kg", "edible_leftover_kg"])
    _chart_layout(fig, 320)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Recorded discarded waste (kg)")
    st.plotly_chart(fig, width="stretch", alt="Recorded discarded waste by menu category, with waste percentage of prepared food.")
    st.caption("Only recorded discarded_waste_kg is counted as discarded waste. No waste is inferred from food surplus; edible leftovers remain separate.")


def render_data_management(data: pd.DataFrame | None, source_name: str) -> None:
    st.title("Data Management")
    st.write("Inspect the active dataset or validate a local CSV in memory before using it for analysis.")
    st.info("Uploads are processed in this app session only. They are not written to data/real, do not alter the source file, and are never sent to an external service.")
    st.subheader("Active dataset")
    if data is None:
        st.warning("No valid dataset is active.")
    else:
        _active_dataset_note(data, source_name)
        st.caption(f"Active dataset dimensions: {len(data):,} rows × {len(data.columns)} columns")
        st.dataframe(data.head(12), width="stretch", hide_index=True, alt="First 12 rows of the active validated dataset.")

    st.subheader("Upload and validate CSV")
    st.caption("The current analytics schema is listed in the README. A file must contain the supported project columns. Existing files are never overwritten.")
    source_type = st.selectbox(
        "Declare the upload source",
        ["Choose source…", "real", "synthetic"],
        key="upload_source_type",
        help="The default is intentionally unselected. A source declaration is required before validation.",
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="dashboard_csv_upload")
    if uploaded is not None:
        contents = uploaded.getvalue()
        if source_type == "Choose source…":
            st.info("Select real or synthetic explicitly to validate this upload.")
        else:
            signature = hashlib.sha256(contents + source_type.encode("utf-8")).hexdigest()
            if signature != st.session_state.get("dashboard_upload_signature"):
                result = validate_uploaded_csv(contents, source_type)
                st.session_state["dashboard_upload_signature"] = signature
                # Invalid candidates update status only; a previously active upload stays intact.
                record_upload_result(st.session_state, result, uploaded.name)
                st.rerun()

    status = st.session_state.get("dashboard_upload_status", "none")
    if status == "valid" and st.session_state.get("dashboard_upload_signature"):
        label = str(st.session_state.get("dashboard_upload_type", "unknown")).upper()
        st.success(f"{label} CSV passed validation and is available as the uploaded dataset.")
        for warning in st.session_state.get("dashboard_upload_warnings", []):
            st.warning(warning)
        frame = st.session_state.get("dashboard_uploaded_frame")
        if frame is not None:
            st.dataframe(frame.head(20), width="stretch", hide_index=True, alt="Preview of the successfully validated uploaded dataset.")
    elif status == "invalid":
        st.error(f"{st.session_state.get('dashboard_last_upload_name', 'Uploaded CSV')} failed validation and was not activated. Any previously active dataset remains unchanged.")
        errors = st.session_state.get("dashboard_upload_errors", [])
        st.caption(f"{len(errors)} validation error(s). Showing the first {min(10, len(errors))}.")
        for error in errors[:10]:
            st.write(f"- {error}")
        if len(errors) > 10:
            with st.expander(f"Inspect all {len(errors)} validation errors"):
                for error in errors[10:]:
                    st.write(f"- {error}")
    elif uploaded is None:
        st.caption("No file selected. The project synthetic sample remains clearly labeled and available as a separate source.")


MODEL_EXPLANATIONS = {
    "DummyRegressor": "Predicts a constant training-set mean. It is a simple baseline: a useful model should beat it on validation data.",
    "LinearRegression": "Fits additive linear effects. It is interpretable and fast, but may miss nonlinear patterns.",
    "DecisionTreeRegressor": "Learns sequential if/then splits. It can capture nonlinear rules but a deep tree can overfit.",
    "RandomForestRegressor": "Averages many randomized trees, reducing the variance of one tree at the cost of interpretability and compute.",
    "HistGradientBoostingRegressor": "Adds small trees sequentially to correct prior errors. It can model complex patterns but needs careful regularization.",
}


def _experiment_parameters(model_name: str) -> dict[str, Any]:
    if model_name == "LinearRegression":
        return {"fit_intercept": st.checkbox("Fit intercept", value=True, key="experiment_fit_intercept")}
    if model_name == "DecisionTreeRegressor":
        depth = st.selectbox("Maximum depth", [None, 3, 5, 8, 12], format_func=lambda value: "Unlimited" if value is None else str(value), key="experiment_tree_depth")
        leaf = st.slider("Minimum samples per leaf", 1, 20, 4, key="experiment_tree_leaf")
        return {"max_depth": depth, "min_samples_leaf": leaf}
    if model_name == "RandomForestRegressor":
        trees = st.select_slider("Number of trees", options=[50, 100, 200, 300, 500], value=200, key="experiment_forest_trees")
        depth = st.selectbox("Maximum tree depth", [None, 5, 10, 20], format_func=lambda value: "Unlimited" if value is None else str(value), key="experiment_forest_depth")
        leaf = st.slider("Minimum samples per leaf", 1, 20, 2, key="experiment_forest_leaf")
        return {"n_estimators": int(trees), "max_depth": depth, "min_samples_leaf": leaf}
    if model_name == "HistGradientBoostingRegressor":
        iterations = st.select_slider("Boosting iterations", options=[50, 100, 120, 200, 300], value=120, key="experiment_hgb_iterations")
        learning_rate = st.select_slider("Learning rate", options=[0.01, 0.03, 0.05, 0.08, 0.1, 0.2], value=0.08, key="experiment_hgb_rate")
        return {"max_iter": int(iterations), "learning_rate": float(learning_rate)}
    return {}


def render_model_selection(model_error: str | None = None) -> None:
    st.title("Model Selection & Experiments")
    st.warning(SYNTHETIC_MODEL_WARNING)
    st.markdown("### Why compare models?")
    st.write("A model is selected by validation MAE (mean absolute error), measured in kilograms and easy to interpret operationally. RMSE penalizes large errors more strongly; R² compares explained variation but does not describe error size. The mean baseline shows whether added model complexity earns its place.")
    try:
        comparison = load_model_comparison(MODEL_COMPARISON_PATH)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(model_error or f"Saved model comparison results are unavailable: {error}")
        return
    metadata = {}
    try:
        import json
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    selected_name = metadata.get("selected_model")
    st.caption(f"Validation selection rule: lowest validation MAE. Current saved selection: {selected_name or 'not recorded'}. No test metric was used to select it.")
    display = comparison.drop(columns=["hyperparameters"], errors="ignore").copy()
    display["validation_minus_train_mae_kg"] = display["validation_mae"] - display["train_mae"]
    if selected_name in set(display["model"]):
        winner = display.loc[display["model"] == selected_name].iloc[0]
        st.success(f"{selected_name} was selected because it had the lowest validation MAE: {winner['validation_mae']:.3f} kg. Its validation RMSE is {winner['validation_rmse']:.3f} kg and R² is {winner['validation_r2']:.3f}; test scores were not part of this choice.")
    st.dataframe(display.style.format({column: "{:.3f}" for column in display.select_dtypes(include="number").columns}), width="stretch", hide_index=True)
    boundaries = metadata.get("split_boundaries", {})
    if boundaries:
        st.caption(
            f"Train dates: {boundaries.get('train', {}).get('start')} to {boundaries.get('train', {}).get('end')} · "
            f"Validation dates: {boundaries.get('validation', {}).get('start')} to {boundaries.get('validation', {}).get('end')}"
        )
    st.caption("Training error shows fit to seen records. A much lower training MAE than validation MAE can signal overfitting; similar errors suggest better generalization within this split.")
    with st.expander("How the candidates work and when they are useful", expanded=True):
        for name in comparison["model"]:
            st.markdown(f"**{name}** — {MODEL_EXPLANATIONS.get(name, 'Candidate regression estimator.')}")
    with st.expander("Supervised learning guide"):
        st.markdown("**Regression and target.** Regression estimates a continuous number. Here the target is `consumed_kg`, measured in kilograms; it is the quantity the workflow is designed to estimate before a meal.")
        st.markdown("**Feature selection and leakage.** Features are inputs available before service: expected attendance, meal period, date-derived weekday/month, event flags, and assumed forecast weather. Actual attendance and all prepared/consumed/leftover/waste measurements are excluded because they are only known after service. Using them would leak the answer into the model. The source `menu_category` field is omitted after validation-only ablation showed little improvement.")
        st.markdown("**Chronological split.** Complete dates are sorted and split 70%/15%/15% into training, validation, and test partitions. All four meal rows for a date remain together. Preprocessing and model fitting use training dates; validation compares candidates and configurations. The later test period stays untouched until final evaluation to reduce tuning bias.")
        st.markdown("**Metrics.** Validation MAE is the selection score: average absolute error in kg, so lower is better. RMSE is also in kg and gives large misses extra weight. R² is unitless and describes fit relative to a constant mean; it is not an error amount and can be negative.")
        st.markdown("**Overfitting and generalization.** A much lower training error than validation error can indicate overfitting. Similar validation and later test results are encouraging only for this particular synthetic timeline. Generalization to real mess operations requires representative measured data and prospective evaluation.")
        st.markdown("**Residuals and importance.** A residual is actual minus predicted consumption: positive means underprediction and negative means overprediction. Feature-importance values summarize model-specific associations; they do not establish causes and may be affected by correlated inputs.")

    if "hyperparameters" in comparison:
        with st.expander("Saved candidate configurations"):
            st.dataframe(comparison[["model", "hyperparameters"]], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Controlled Experiment Lab")
    st.write("Choose one model and configuration. It is fit on the existing training dates and scored on validation dates. The held-out test set is not accessed. Results and a separate pipeline are saved under outputs/experiments; the selected model is never replaced.")
    candidates = comparison["model"].tolist()
    with st.form("controlled_experiment_form"):
        model_name = st.selectbox("Candidate model", candidates, key="experiment_model")
        st.caption(MODEL_EXPLANATIONS.get(model_name, ""))
        parameters = _experiment_parameters(model_name)
        submitted = st.form_submit_button("Run validation experiment", type="primary")
    if submitted:
        try:
            result = run_experiment(SYNTHETIC_CSV, model_name, parameters, output_dir=EXPERIMENTS_DIR)
            st.session_state["last_experiment_result"] = result
        except (OSError, ValueError, TypeError) as error:
            st.error(f"Experiment failed: {error}")
    result = st.session_state.get("last_experiment_result")
    if result:
        st.success(f"Experiment status: {result['status']} · {result['experiment_id']}")
        st.caption(f"Training dates: {result['train_boundaries']['start']} to {result['train_boundaries']['end']} · Validation dates: {result['validation_boundaries']['start']} to {result['validation_boundaries']['end']} · Test set used: {result['test_set_used']}")
        metrics = pd.DataFrame([
            {"partition": "Training", **result["training_metrics"]},
            {"partition": "Validation", **result["validation_metrics"]},
        ])
        st.dataframe(metrics.style.format({"mae": "{:.3f}", "rmse": "{:.3f}", "r2": "{:.3f}"}), width="stretch", hide_index=True)
        baseline = comparison.loc[comparison["model"] == "DummyRegressor", "validation_mae"]
        if not baseline.empty:
            difference = result["validation_metrics"]["mae"] - float(baseline.iloc[0])
            st.info(f"Compared with the saved mean baseline, this experiment's validation MAE is {abs(difference):.3f} kg {'higher' if difference > 0 else 'lower'}.")
        st.caption(f"Reproducibility: seed {result['configuration']['random_seed']}; configuration and metrics: {result['record_path']} · isolated pipeline: {result['pipeline_path']}. Synthetic-data result only.")


def render_model_evaluation(model_bundle: tuple[Any, dict[str, Any]] | None, model_error: str | None) -> None:
    st.title("Model Evaluation")
    st.warning(SYNTHETIC_MODEL_WARNING)
    if model_bundle is None:
        st.error(model_error or "Saved model metadata is unavailable.")
        return
    _, metadata = model_bundle
    st.info("These are saved evaluation results for the synthetic-trained model. Changing the active dataset updates analytics and exports, but does not alter these model results.")
    st.caption(f"Selected model: {metadata.get('selected_model', 'Unknown')} · target: {metadata.get('target_variable', 'Unknown')}")
    try:
        comparison = load_model_comparison(MODEL_COMPARISON_PATH)
        predictions = load_test_predictions(TEST_PREDICTIONS_PATH)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Saved evaluation outputs are unavailable or malformed: {error}")
        return

    st.subheader("Validation comparison")
    st.caption("Training and validation scores are shown for model diagnostics. MAE/RMSE are in kg; R² is unitless. These are synthetic-data results.")
    st.dataframe(comparison.drop(columns=["hyperparameters"], errors="ignore").style.format({column: "{:.3f}" for column in comparison.select_dtypes(include="number").columns}), width="stretch", hide_index=True, alt="Training and validation scores for synthetic candidate regression models.")
    c1, c2, c3 = st.columns(3)
    test_metrics = metadata.get("final_test_metrics", {})
    c1.metric("Final test MAE", f"{test_metrics.get('mae', float('nan')):.3f} kg")
    c2.metric("Final test RMSE", f"{test_metrics.get('rmse', float('nan')):.3f} kg")
    c3.metric("Final test R²", f"{test_metrics.get('r2', float('nan')):.3f}")
    st.caption("Model selection used validation MAE. The selected pipeline was refit on training plus validation dates before this final test evaluation.")
    st.markdown("**Final-test rule:** the chronological test period is used for the final report after model selection; it is not used to choose models, tune parameters, or fit preprocessing.")
    attendance_bands = metadata.get("test_metrics_by_expected_students_band", [])
    if attendance_bands:
        st.subheader("Final test error by expected-attendance band")
        st.caption("Bands are descriptive checks on the held-out synthetic test period. Overall band metrics include every test row; within-range metrics exclude expected-attendance values outside the fitted training interval. Empty bands have no demonstrated support.")
        attendance_frame = pd.DataFrame(attendance_bands)
        if "within_training_range_metrics" in attendance_frame:
            within_metrics = attendance_frame.pop("within_training_range_metrics").apply(pd.Series).add_prefix("within_range_")
            attendance_frame = pd.concat([attendance_frame, within_metrics], axis=1)
        st.dataframe(attendance_frame.style.format({column: "{:.2f}" for column in attendance_frame.select_dtypes(include="number").columns}), width="stretch", hide_index=True)

    boundaries = metadata.get("split_boundaries", {})
    boundary_frame = pd.DataFrame([
        {"Partition": label.title(), "Dates": detail.get("dates"), "Rows": detail.get("rows"), "Start": detail.get("start"), "End": detail.get("end")}
        for label, detail in boundaries.items()
    ])
    if not boundary_frame.empty:
        st.subheader("Chronological date boundaries")
        st.dataframe(boundary_frame, width="stretch", hide_index=True, alt="Chronological train, validation, and test date boundaries.")

    if predictions.empty:
        st.info("The saved test prediction file has no observations to chart.")
        return
    chart_data = predictions.copy()
    chart_data["residual_kg"] = chart_data["actual_consumed_kg"] - chart_data["predicted_consumed_kg"]
    computed_metrics = regression_metrics(chart_data["actual_consumed_kg"], chart_data["predicted_consumed_kg"])
    st.caption(f"Recomputed from saved held-out predictions: MAE {computed_metrics['mae']:.3f} kg · RMSE {computed_metrics['rmse']:.3f} kg · R² {computed_metrics['r2']:.3f}")
    left, right = st.columns(2)
    with left:
        st.subheader("Actual vs predicted")
        scatter = px.scatter(chart_data, x="actual_consumed_kg", y="predicted_consumed_kg", color="meal_period", color_discrete_sequence=px.colors.qualitative.Set2)
        min_axis = min(chart_data["actual_consumed_kg"].min(), chart_data["predicted_consumed_kg"].min())
        max_axis = max(chart_data["actual_consumed_kg"].max(), chart_data["predicted_consumed_kg"].max())
        scatter.add_trace(go.Scatter(x=[min_axis, max_axis], y=[min_axis, max_axis], mode="lines", name="Perfect estimate", line={"dash": "dash", "color": "#667085"}))
        scatter.update_xaxes(title="Actual consumption (kg)")
        scatter.update_yaxes(title="Predicted consumption (kg)")
        _chart_layout(scatter)
        st.plotly_chart(scatter, width="stretch", alt="Actual versus predicted synthetic test consumption by meal; diagonal indicates a perfect estimate.")
    with right:
        st.subheader("Residuals by prediction size")
        residual_fig = px.scatter(chart_data, x="predicted_consumed_kg", y="residual_kg", color="meal_period", color_discrete_sequence=px.colors.qualitative.Set2)
        residual_fig.add_hline(y=0, line_dash="dash", line_color="#667085")
        residual_fig.update_xaxes(title="Predicted consumption (kg)")
        residual_fig.update_yaxes(title="Actual − predicted (kg)")
        _chart_layout(residual_fig)
        st.plotly_chart(residual_fig, width="stretch", alt="Prediction residuals, computed as actual minus predicted synthetic consumption.")

    st.subheader("Residual distribution")
    st.caption("Residual = actual consumption − predicted consumption. Positive values are underpredictions; negative values are overpredictions. Underprediction can risk shortages; overprediction can contribute to excess preparation.")
    histogram = px.histogram(chart_data, x="residual_kg", nbins=25, color_discrete_sequence=["#315efb"])
    histogram.add_vline(x=0, line_dash="dash", line_color="#667085")
    histogram.update_xaxes(title="Residual (kg)")
    histogram.update_yaxes(title="Test meal records")
    _chart_layout(histogram, 300)
    st.plotly_chart(histogram, width="stretch", alt="Distribution of held-out synthetic test residuals.")

    chart_data["month"] = pd.to_datetime(chart_data["date"]).dt.to_period("M").astype(str)
    by_meal_rows = [{
        "Meal": name,
        **regression_metrics(group["actual_consumed_kg"], group["predicted_consumed_kg"]),
        "mean_signed_error_kg": float(group["residual_kg"].mean()),
        "underpredicted": int((group["residual_kg"] > 0).sum()),
        "overpredicted": int((group["residual_kg"] < 0).sum()),
    } for name, group in chart_data.groupby("meal_period", sort=True)]
    by_month_rows = [{"Month": name, **regression_metrics(group["actual_consumed_kg"], group["predicted_consumed_kg"])} for name, group in chart_data.groupby("month", sort=True)]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Error by meal**")
        st.dataframe(pd.DataFrame(by_meal_rows).style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "r2": "{:.3f}", "mean_signed_error_kg": "{:.2f}"}), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Error by test month**")
        st.dataframe(pd.DataFrame(by_month_rows).style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "r2": "{:.3f}"}), hide_index=True, width="stretch")
    st.markdown("**Underprediction and overprediction**")
    st.write(f"Underpredicted meals: {int((chart_data['residual_kg'] > 0).sum())} · Overpredicted meals: {int((chart_data['residual_kg'] < 0).sum())} · Mean signed error: {chart_data['residual_kg'].mean():.2f} kg.")
    if FEATURE_IMPORTANCE_PATH.is_file():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(15)
        if not importance.empty:
            st.subheader("Selected model feature importance")
            fig = px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h", color_discrete_sequence=["#315efb"])
            _chart_layout(fig, max(320, len(importance) * 24))
            fig.update_xaxes(title="Importance")
            fig.update_yaxes(title=None)
            st.plotly_chart(fig, width="stretch", alt="Selected synthetic model feature importance; association is not causation.")
            st.caption(f"{importance['interpretation'].iloc[0].capitalize()}. Importance is model-specific, can be biased by correlated inputs, and does not imply that a feature causes consumption.")


def render_reports(data: pd.DataFrame | None, source_name: str) -> None:
    st.title("Reports & Downloads")
    st.write("Export the active, validated source with the selected filters. Downloads retain clear source labels.")
    if data is not None:
        _active_dataset_note(data, source_name)
        start_date, end_date, meals = _date_filter(data, "reports")
        if start_date is not None and end_date is not None:
            filtered = filter_records(data, start_date, end_date, meals)
            st.caption(f"Export source: {source_name} · {len(filtered):,} matching records")
            if filtered.empty:
                st.info("No records match the selected filters.")
            else:
                file_label = source_status(data).lower().replace(" ", "_")
                st.download_button(
                    "Download filtered records as CSV",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name=f"mess_food_{file_label}_filtered.csv",
                    mime="text/csv",
                    type="primary",
                )
                summary = analytics_summary(filtered)
                st.download_button(
                    "Download analytics summary as CSV",
                    data=summary.to_csv(index=False).encode("utf-8"),
                    file_name=f"mess_food_{file_label}_analytics_summary.csv",
                    mime="text/csv",
                )
                st.dataframe(filtered.head(20), width="stretch", hide_index=True, alt="Preview of the filtered records ready for download.")
    else:
        st.info("Dataset export is unavailable until a valid dataset is active.")

    st.subheader("Model comparison export")
    try:
        comparison = load_model_comparison(MODEL_COMPARISON_PATH)
        st.caption("Separate from the selected records above: saved synthetic-data model validation results. These metrics do not establish real-world accuracy.")
        st.download_button(
            "Download model comparison CSV",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="synthetic_model_comparison.csv",
            mime="text/csv",
        )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.warning(f"Model comparison download unavailable: {error}")
