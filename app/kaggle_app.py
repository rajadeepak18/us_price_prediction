"""Streamlit dashboard for the Kaggle multi-state sold-record model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kaggle_prediction_service import (  # noqa: E402
    DEFAULT_LOCATIONS_PATH,
    available_cities,
    available_states,
    available_zip_codes,
    build_prediction_features,
    load_location_inventory,
    load_model,
    predict_price,
    state_training_count,
)
from src.kaggle_hybrid_prediction_service import (  # noqa: E402
    DEFAULT_HYBRID_ARTIFACT_PATH,
    load_hybrid_service,
)

DATA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "kaggle_data_summary.json"
EVALUATION_PATH = PROJECT_ROOT / "reports" / "kaggle_evaluation_report.json"
IMPROVED_EVALUATION_PATH = PROJECT_ROOT / "reports" / "improved_evaluation_report.json"
HYBRID_EVALUATION_PATH = PROJECT_ROOT / "reports" / "hybrid_evaluation_report.json"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "kaggle_model_comparison.csv"
IMPROVED_COMPARISON_PATH = PROJECT_ROOT / "reports" / "improved_model_comparison.csv"
HYBRID_COMPARISON_PATH = PROJECT_ROOT / "reports" / "hybrid_ml_model_comparison.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "kaggle_feature_importance.csv"
IMPROVED_IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "feature_importance.csv"
HYBRID_IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "hybrid_feature_importance.csv"
IMPROVED_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "improved_test_predictions.csv"
BASELINE_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "kaggle_test_predictions.csv"
HYBRID_TEST_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "hybrid_test_predictions.csv"
HYBRID_STATE_PERFORMANCE_PATH = PROJECT_ROOT / "reports" / "hybrid_state_performance.csv"
HYBRID_PRICE_RANGE_PERFORMANCE_PATH = PROJECT_ROOT / "reports" / "hybrid_price_range_performance.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "kaggle_usa_real_estate_sold_v25.csv"
DATASET_URL = "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset"
EXCLUDED_TERRITORIES = {"DISTRICT OF COLUMBIA", "PUERTO RICO", "VIRGIN ISLANDS"}
STATE_ABBREVIATIONS = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "DISTRICT OF COLUMBIA": "DC", "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI",
    "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
    "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN", "MISSISSIPPI": "MS",
    "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK",
    "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX",
    "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
}

st.set_page_config(
    page_title="USA House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI', sans-serif; }
    .stApp { background: #f4f7fa; color: #172b3a; }
    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] * { color: #edf4fa !important; }
    .hero {
        background: linear-gradient(120deg, #102a43 0%, #174e67 68%, #1d5e91 100%);
        border-radius: 20px; padding: 2rem 2.2rem; color: white; margin-bottom: 1.1rem;
    }
    .hero h1 { color: white; margin: .15rem 0 .45rem; }
    .hero p { color: #d7e8f0; max-width: 820px; margin-bottom: 0; }
    .eyebrow { color: #a9d2ee; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; font-size: .75rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf0; padding: 1rem 1.2rem;
        border-radius: 14px; box-shadow: 0 3px 14px rgba(16, 42, 67, .045);
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button {
        background: #1d5e91; border: 0; color: white; border-radius: 10px;
        min-height: 3rem; font-weight: 700; letter-spacing: .03em;
    }
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover { background: #16466e; color: white; }
    h1, h2, h3 { color: #102a43; }
    footer { visibility: hidden; }
    @media (max-width: 760px) {
        .hero { padding: 1.35rem; border-radius: 15px; }
        .hero h1 { font-size: 1.65rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important; min-width: min(100%, 280px) !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required report is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_locations() -> pd.DataFrame:
    return load_location_inventory(DEFAULT_LOCATIONS_PATH)


@st.cache_resource(show_spinner="Loading saved model…")
def get_model(model_path: str):
    return load_model(PROJECT_ROOT / model_path)


@st.cache_resource(show_spinner="Loading saved hybrid estimator…")
def get_hybrid_service(artifact_path: str):
    return load_hybrid_service(Path(artifact_path))


@st.cache_data(show_spinner=False)
def get_dashboard_evaluation() -> dict:
    if IMPROVED_EVALUATION_PATH.is_file():
        report = get_json(IMPROVED_EVALUATION_PATH)
        evaluation = {
            **report,
            "best_model": report["production_model"],
            "best_model_validation_metrics": report["production_validation_metrics"],
            "best_model_test_metrics": report["production_test_metrics"],
        }
    else:
        report = get_json(EVALUATION_PATH)
        evaluation = {
            **report,
            "best_model_validation_metrics": report.get(
                "best_model_validation_metrics", {}
            ),
            "production_model_path": "models/kaggle_best_model.joblib",
            "improvement_accepted": False,
        }
    if HYBRID_EVALUATION_PATH.is_file():
        hybrid = get_json(HYBRID_EVALUATION_PATH)
        evaluation.update(
            {
                "best_model": f"Hybrid ({hybrid['ml_model_selection']['selected_model']})",
                "best_model_validation_metrics": hybrid["validation_metrics"]["hybrid"],
                "best_model_test_metrics": hybrid["test_metrics"]["hybrid"],
                "hybrid_evaluation": hybrid,
                "hybrid_prediction_active": True,
            }
        )
    return evaluation


@st.cache_data(show_spinner=False)
def get_comparison() -> pd.DataFrame:
    if HYBRID_COMPARISON_PATH.is_file():
        path = HYBRID_COMPARISON_PATH
    else:
        path = IMPROVED_COMPARISON_PATH if IMPROVED_COMPARISON_PATH.is_file() else COMPARISON_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Model comparison is missing: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def get_importance() -> pd.DataFrame:
    if HYBRID_IMPORTANCE_PATH.is_file():
        path = HYBRID_IMPORTANCE_PATH
    else:
        path = IMPROVED_IMPORTANCE_PATH if IMPROVED_IMPORTANCE_PATH.is_file() else IMPORTANCE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Feature importance report is missing: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner="Loading cleaned property records…")
def get_analysis_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned analysis data is missing: {PROCESSED_DATA_PATH}")
    columns = [
        "price_usd",
        "state",
        "city",
        "zip_code",
        "bedrooms",
        "bathrooms",
        "living_area_sqft",
        "lot_area_acres",
    ]
    return pd.read_csv(PROCESSED_DATA_PATH, usecols=columns)


@st.cache_data(show_spinner=False)
def get_test_predictions() -> pd.DataFrame:
    if HYBRID_TEST_PREDICTIONS_PATH.is_file():
        predictions = pd.read_csv(HYBRID_TEST_PREDICTIONS_PATH)
        predictions["predicted_price_usd"] = predictions["hybrid_price_usd"]
        return predictions
    path = IMPROVED_PREDICTIONS_PATH if IMPROVED_PREDICTIONS_PATH.is_file() else BASELINE_PREDICTIONS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Saved test predictions are missing: {path}")
    return pd.read_csv(path)


def _hero(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{description}</p></div>",
        unsafe_allow_html=True,
    )


def _currency(value: float) -> str:
    return f"${value:,.0f}"


def _home(data_summary: dict, evaluation: dict) -> None:
    _hero(
        "Real-estate analytics · source-limited",
        "USA HOUSE PRICE PREDICTOR",
        "A multi-state model trained on real Kaggle records labeled sold. Coverage and "
        "limitations are shown explicitly; this is not a nationwide appraisal service.",
    )
    st.warning(
        "The source price is not independently verified against closing or deed records. "
        "Only sold-labeled rows are used; some jurisdictions have very few records, and "
        "Alaska has no sold-labeled records in this release."
    )
    cleaning = data_summary["cleaning"]
    coverage = data_summary["geographic_coverage"]
    metrics = evaluation["best_model_validation_metrics"]
    jurisdictions = coverage["jurisdictions"]
    state_count = sum(
        str(row["state"]).upper() not in EXCLUDED_TERRITORIES for row in jurisdictions
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sold-labeled records", f"{cleaning['cleaned_rows']:,}")
    k2.metric("States represented", f"{state_count}")
    k3.metric("Jurisdictions represented", f"{coverage['observed_jurisdictions_in_sold_training_data']}")
    k4.metric("Mean source price", _currency(cleaning["mean_source_price_usd"]))

    st.subheader("Selected model · geographic validation")
    st.markdown(f"**{evaluation['best_model'].replace('_', ' ').title()}**")
    m1, m2, m3 = st.columns(3)
    m1.metric("Validation MAE", _currency(metrics["mae_usd"]))
    m2.metric("Validation RMSE", _currency(metrics["rmse_usd"]))
    m3.metric("Validation R²", f"{metrics['r2']:.3f}")
    st.caption(
        "Validation rows are from ZIP groups excluded from training. The independent "
        "test results are shown on the Model Performance page."
    )
    if "improvement_accepted" in evaluation:
        if evaluation["improvement_accepted"]:
            st.success(
                f"The new candidate improved validation RMSE by "
                f"{evaluation['validation_rmse_improvement_percent']:.1f}%."
            )
        else:
            st.info(
                "The additional candidates did not beat the existing baseline on "
                "validation RMSE; the original XGBoost model remains in production."
            )

    state_frame = pd.DataFrame(jurisdictions)
    state_frame["state_code"] = state_frame["state"].map(STATE_ABBREVIATIONS)
    map_frame = state_frame.dropna(subset=["state_code"])
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Verified source-record coverage")
        if not map_frame.empty:
            figure = px.choropleth(
                map_frame,
                locations="state_code",
                locationmode="USA-states",
                color="records",
                scope="usa",
                color_continuous_scale=["#d9e8f4", "#1d5e91"],
                labels={"records": "Sold-labeled records"},
                hover_name="state",
            )
            figure.update_layout(
                template="plotly_white",
                height=420,
                margin=dict(l=5, r=5, t=10, b=5),
                geo=dict(showlakes=False, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(figure, width="stretch")
        st.caption(
            "Map colors count source records, not predictive accuracy. Puerto Rico and "
            "the US Virgin Islands are listed separately; Alaska and Guam have no "
            "qualifying records in this release."
        )
    with right:
        st.subheader("Dataset at a glance")
        st.metric("Median source price", _currency(cleaning["positive_price_quantiles_usd"]["0.5"]))
        st.metric("Validation R²", f"{metrics['r2']:.3f}")
        st.dataframe(
            state_frame[["state", "records"]].head(12),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Coverage reflects records in this dataset, not every US market and not "
            "uniform data quality."
        )


def _prediction(locations: pd.DataFrame, model, hybrid_service=None) -> None:
    _hero(
        "Prediction",
        "Estimate a property price",
        "Enter attributes represented by the source data. County, year built, coordinates, "
        "and property type are not supported model inputs.",
    )
    states = available_states(locations)
    if not states:
        st.error("The saved model has no supported state coverage.")
        return
    state = st.selectbox(
        "State / jurisdiction",
        states,
        key="prediction_state",
    )
    cities = available_cities(locations, state)
    city_choices: list[str | None] = [None, *cities]
    city = st.selectbox(
        "City (optional; choose a listed training location)",
        city_choices,
        format_func=lambda value: "Not specified" if value is None else value,
        key=f"prediction_city_{state}",
    )
    zips = available_zip_codes(locations, state, city)
    zip_choices: list[str | None] = [None, *zips]
    zip_code = st.selectbox(
        "ZIP code (optional; choose a listed training location)",
        zip_choices,
        format_func=lambda value: "Not specified" if value is None else value,
        key=f"prediction_zip_{state}_{city or 'all'}",
    )
    first, second = st.columns(2)
    with first:
        bedrooms = st.number_input(
            "Bedrooms (0 if studio)",
            min_value=0.0,
            max_value=100.0,
            value=3.0,
            step=1.0,
            key="prediction_bedrooms",
        )
        living_area = st.number_input(
            "Living area (sq ft)",
            min_value=0.0,
            max_value=1_000_000.0,
            value=1500.0,
            step=100.0,
            key="prediction_living_area",
        )
    with second:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0.0,
            max_value=100.0,
            value=2.0,
            step=0.5,
            key="prediction_bathrooms",
        )
        lot_unknown = st.checkbox("Lot area unknown", value=True, key="prediction_lot_unknown")
        lot_area = st.number_input(
            "Lot area (acres; as recorded)",
            min_value=0.0,
            max_value=100_000.0,
            value=0.25,
            step=0.05,
            disabled=lot_unknown,
            key="prediction_lot_area",
        )
    submitted = st.button(
        "PREDICT HOUSE PRICE",
        type="primary",
        width="stretch",
        key="predict_house_price",
    )

    if submitted:
        try:
            features = build_prediction_features(
                locations,
                state=state,
                city=city,
                zip_code=zip_code,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                living_area_sqft=living_area,
                lot_area_acres=None if lot_unknown else lot_area,
            )
            hybrid_estimate = (
                hybrid_service.predict(features) if hybrid_service is not None else None
            )
            estimate = (
                hybrid_estimate["estimated_price_usd"]
                if hybrid_estimate is not None
                else predict_price(model, features)
            )
        except ValueError as error:
            st.error(str(error))
            return
        st.success(
            "Estimate generated from the saved model and training-only comparable "
            "records."
            if hybrid_estimate is not None
            else "Estimate generated using the saved preprocessing and model pipeline."
        )
        st.metric("Estimated house price", _currency(estimate))
        st.metric("Estimated price per living sq ft", _currency(estimate / living_area))
        if hybrid_estimate is not None:
            st.info(
                "Approximate empirical range: "
                f"{_currency(hybrid_estimate['lower_price_usd'])} – "
                f"{_currency(hybrid_estimate['upper_price_usd'])}. "
                "The range uses held-out validation residuals; it is not a confidence "
                "interval."
            )
            result_columns = st.columns(4)
            result_columns[0].metric(
                "Comparable properties used",
                f"{hybrid_estimate['comparable_count']:,}",
            )
            result_columns[1].metric(
                "Comparison location",
                hybrid_estimate["comparison_location"],
            )
            result_columns[2].metric("Reliability", hybrid_estimate["reliability"])
            result_columns[3].metric("Model", hybrid_estimate["model_name"])
            st.caption(
                f"Model/comparable blend: {hybrid_estimate['model_weight']:.0%} "
                f"model · {hybrid_estimate['comparable_weight']:.0%} comparable "
                "estimate. The comparable share is zero when insufficient matches exist."
            )
        st.markdown("#### Input summary")
        st.dataframe(
            pd.DataFrame(
                [
                    ("State / jurisdiction", state),
                    ("City", city or "Not specified"),
                    ("ZIP code", zip_code or "Not specified"),
                    ("Bedrooms", f"{bedrooms:g}"),
                    ("Bathrooms", f"{bathrooms:g}"),
                    ("Living area", f"{living_area:,.0f} sq ft"),
                    ("Lot area", "Not specified" if lot_unknown else f"{lot_area:g} acres"),
                ],
                columns=["Input", "Value"],
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown("#### Factors used by the model")
        st.caption(
            "This is global model importance, not a causal explanation for this "
            "individual estimate."
        )
        st.dataframe(
            get_importance()[["feature", "importance"]].head(5),
            hide_index=True,
            width="stretch",
        )
        if state_training_count(locations, state) < 100:
            st.warning(
                "This jurisdiction has fewer than 100 model-training records. "
                "Treat its estimate as especially uncertain."
            )
        st.warning(
            "This is an approximate data-driven estimate, not a professional appraisal "
            "or guaranteed sale price. Source prices are not independently verified "
            "completed sale prices."
        )
        if hybrid_estimate is None:
            st.caption(
                "No empirically calibrated range is available because the saved hybrid "
                "artifact is missing."
            )


def _data_analysis() -> None:
    _hero(
        "Data analysis",
        "Explore observed source records",
        "Charts and summaries are calculated from the cleaned, sold-labeled dataset.",
    )
    frame = get_analysis_data()
    states = sorted(frame["state"].dropna().astype(str).unique())
    selected_states = st.multiselect(
        "Filter by state or jurisdiction",
        options=states,
        default=states,
    )
    filtered = frame.loc[frame["state"].isin(selected_states)]
    if filtered.empty:
        st.info("Select at least one represented state or jurisdiction.")
        return
    st.caption(
        f"{len(filtered):,} records selected across {filtered['state'].nunique()} "
        "states and jurisdictions."
    )
    sample = filtered.sample(n=min(8_000, len(filtered)), random_state=42)
    distribution, state_prices = st.columns(2)
    with distribution:
        st.subheader("Source price distribution")
        figure = px.histogram(
            filtered,
            x="price_usd",
            nbins=80,
            log_x=True,
            color_discrete_sequence=["#1d5e91"],
            labels={"price_usd": "Source price (USD)"},
        )
        figure.update_layout(template="plotly_white", height=370, margin=dict(t=20, b=10))
        st.plotly_chart(figure, width="stretch")
    with state_prices:
        st.subheader("Average and median by state")
        state_table = (
            filtered.groupby("state", observed=True)["price_usd"]
            .agg(records="size", average_price_usd="mean", median_price_usd="median")
            .reset_index()
            .sort_values("median_price_usd", ascending=True)
        )
        figure = px.bar(
            state_table,
            x="median_price_usd",
            y="state",
            orientation="h",
            color="average_price_usd",
            color_continuous_scale=["#b8d5ea", "#1d5e91"],
            labels={
                "median_price_usd": "Median price (USD)",
                "average_price_usd": "Average price (USD)",
                "state": "State / jurisdiction",
            },
        )
        figure.update_layout(template="plotly_white", height=max(370, 18 * len(state_table)))
        st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Bedrooms versus source price")
        bedroom_data = sample.dropna(subset=["bedrooms", "price_usd"])
        figure = px.scatter(
            bedroom_data,
            x="bedrooms",
            y="price_usd",
            color="state",
            opacity=0.45,
            labels={"price_usd": "Source price (USD)", "bedrooms": "Bedrooms"},
        )
        figure.update_yaxes(type="log")
        figure.update_layout(template="plotly_white", height=390, showlegend=False)
        st.plotly_chart(figure, width="stretch")
    with right:
        st.subheader("Bathrooms versus source price")
        bathroom_data = sample.dropna(subset=["bathrooms", "price_usd"])
        figure = px.scatter(
            bathroom_data,
            x="bathrooms",
            y="price_usd",
            color="state",
            opacity=0.45,
            labels={"price_usd": "Source price (USD)", "bathrooms": "Bathrooms"},
        )
        figure.update_yaxes(type="log")
        figure.update_layout(template="plotly_white", height=390, showlegend=False)
        st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Living area versus source price")
        area_data = sample.dropna(subset=["living_area_sqft", "price_usd"])
        figure = px.scatter(
            area_data,
            x="living_area_sqft",
            y="price_usd",
            color="state",
            opacity=0.45,
            labels={"price_usd": "Source price (USD)", "living_area_sqft": "Living area (sq ft)"},
        )
        figure.update_xaxes(type="log")
        figure.update_yaxes(type="log")
        figure.update_layout(template="plotly_white", height=390, showlegend=False)
        st.plotly_chart(figure, width="stretch")
    with right:
        st.subheader("Lot area versus source price")
        lot_data = sample.dropna(subset=["lot_area_acres", "price_usd"])
        figure = px.scatter(
            lot_data,
            x="lot_area_acres",
            y="price_usd",
            color="state",
            opacity=0.45,
            labels={"price_usd": "Source price (USD)", "lot_area_acres": "Lot area (acres)"},
        )
        figure.update_xaxes(type="log")
        figure.update_yaxes(type="log")
        figure.update_layout(template="plotly_white", height=390, showlegend=False)
        st.plotly_chart(figure, width="stretch")

    st.subheader("Feature correlation")
    correlation_columns = [
        "price_usd",
        "bedrooms",
        "bathrooms",
        "living_area_sqft",
        "lot_area_acres",
    ]
    correlation = filtered[correlation_columns].corr(method="spearman", numeric_only=True)
    figure = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale=["#e9f1f7", "#1d5e91"],
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    figure.update_layout(template="plotly_white", height=400)
    st.plotly_chart(figure, width="stretch")

    st.subheader("Missing values in the selected records")
    missingness = (
        filtered.isna()
        .sum()
        .rename("missing_records")
        .to_frame()
        .assign(missing_percent=lambda table: table["missing_records"] / len(filtered) * 100)
        .reset_index(names="feature")
        .sort_values("missing_records", ascending=False)
    )
    st.dataframe(
        missingness.style.format({"missing_percent": "{:.2f}%"}),
        hide_index=True,
        width="stretch",
    )
    st.info(
        "Property type, county, year built, latitude, and longitude are not included in "
        "the observed schema. Property-type analysis is therefore unavailable."
    )


def _model_performance(evaluation: dict) -> None:
    _hero(
        "Model performance",
        "Geographic holdout results",
        "Validation selects the model; the independent test set is reported only after selection.",
    )
    comparison = get_comparison()
    validation = evaluation["best_model_validation_metrics"]
    test_metrics = evaluation["best_model_test_metrics"]
    st.subheader(f"Production model: {evaluation['best_model'].replace('_', ' ').title()}")
    validation_columns = st.columns(3)
    validation_columns[0].metric("Validation MAE", _currency(validation["mae_usd"]))
    validation_columns[1].metric("Validation RMSE", _currency(validation["rmse_usd"]))
    validation_columns[2].metric("Validation R²", f"{validation['r2']:.3f}")
    test_columns = st.columns(3)
    test_columns[0].metric("Independent test MAE", _currency(test_metrics["mae_usd"]))
    test_columns[1].metric("Independent test RMSE", _currency(test_metrics["rmse_usd"]))
    test_columns[2].metric("Independent test R²", f"{test_metrics['r2']:.3f}")
    st.caption(
        "Validation and test groups contain ZIP codes excluded from training. The test "
        "set is never used for model selection. RMSLE appears in the comparison table."
    )
    hybrid = evaluation.get("hybrid_evaluation")
    if hybrid:
        blend = hybrid["blend"]
        interval = hybrid["residual_range"]
        st.info(
            f"Validation-selected blend: {blend['model_weight']:.0%} "
            f"{hybrid['ml_model_selection']['selected_model'].replace('_', ' ')} and "
            f"{blend['comparable_weight']:.0%} comparable estimate. The weight was "
            "chosen by validation MAE; comparable records come from training rows only."
        )
        range_columns = st.columns(2)
        range_columns[0].metric(
            "Validation range coverage",
            f"{interval['validation_interval_evaluation']['empirical_coverage_pct']:.1f}%",
        )
        range_columns[1].metric(
            "Independent test range coverage",
            f"{interval['independent_test_interval_evaluation']['empirical_coverage_pct']:.1f}%",
        )
        st.caption(
            "Coverage is the observed share of held-out prices inside the empirical "
            "validation-residual band. It does not imply a confidence interval or "
            "guarantee equivalent coverage for known-ZIP production estimates."
        )
    st.subheader("Candidate comparison")
    importance = get_importance().head(15).sort_values("importance")
    st.dataframe(
        comparison.style.format(
            {
                column: "${:,.0f}"
                for column in comparison.columns
                if column.endswith("_usd")
            }
        ),
        hide_index=True,
        width="stretch",
    )
    if not importance.empty:
        st.subheader("Selected model feature importance")
        fig = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale=["#d9e8f4", "#1d5e91"],
            labels={"feature": "Transformed input", "importance": "Importance"},
        )
        fig.update_layout(
            template="plotly_white",
            height=470,
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=15, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Global model importance, not a causal explanation or property-specific "
            "contribution."
        )

    st.subheader("Independent test errors")
    predictions = get_test_predictions()
    plotted = predictions.sample(
        n=min(8_000, len(predictions)),
        random_state=42,
    )
    first, second = st.columns(2)
    with first:
        figure = px.scatter(
            plotted,
            x="actual_price_usd",
            y="predicted_price_usd",
            color="state" if "state" in plotted.columns else None,
            opacity=0.45,
            labels={
                "actual_price_usd": "Actual source price (USD)",
                "predicted_price_usd": "Predicted source price (USD)",
            },
        )
        figure.update_xaxes(type="log")
        figure.update_yaxes(type="log")
        figure.update_layout(template="plotly_white", height=420, showlegend=False)
        st.plotly_chart(figure, width="stretch")
    with second:
        figure = px.scatter(
            plotted,
            x="predicted_price_usd",
            y="residual_usd",
            color="state" if "state" in plotted.columns else None,
            opacity=0.45,
            labels={
                "predicted_price_usd": "Predicted source price (USD)",
                "residual_usd": "Actual minus predicted (USD)",
            },
        )
        figure.add_hline(y=0, line_dash="dash", line_color="#c34b55")
        figure.update_xaxes(type="log")
        figure.update_layout(template="plotly_white", height=420, showlegend=False)
        st.plotly_chart(figure, width="stretch")

    state_performance_path = (
        HYBRID_STATE_PERFORMANCE_PATH
        if HYBRID_STATE_PERFORMANCE_PATH.is_file()
        else PROJECT_ROOT / "reports" / "state_performance.csv"
    )
    if state_performance_path.is_file():
        st.subheader("Test performance by state")
        st.caption(
            "Only jurisdictions with at least 25 independent test records are shown."
        )
        st.dataframe(
            pd.read_csv(state_performance_path).style.format(
                {
                    "mae_usd": "${:,.0f}",
                    "rmse_usd": "${:,.0f}",
                    "r2": "{:.3f}",
                    "rmsle": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    price_range_path = (
        HYBRID_PRICE_RANGE_PERFORMANCE_PATH
        if HYBRID_PRICE_RANGE_PERFORMANCE_PATH.is_file()
        else PROJECT_ROOT / "reports" / "price_range_performance.csv"
    )
    if price_range_path.is_file():
        st.subheader("Test performance by actual price range")
        st.dataframe(
            pd.read_csv(price_range_path).style.format(
                {"mae_usd": "${:,.0f}", "rmse_usd": "${:,.0f}", "r2": "{:.3f}", "rmsle": "{:.3f}"}
            ),
            hide_index=True,
            width="stretch",
        )
    st.warning(
        "Prices are heavily skewed, and held-out ZIP errors can be large. The model is "
        "an educational baseline, not a valuation service."
    )


def _dataset_information(data_summary: dict, evaluation: dict) -> None:
    _hero(
        "Dataset information",
        "Know what the model can know",
        "Dataset source, usable fields, actual coverage, licensing, and limitations.",
    )
    st.markdown(f"**Dataset:** [{data_summary['dataset_name']}]({DATASET_URL}) (version {data_summary['version']})")
    st.markdown(f"**Upstream:** {data_summary['upstream_source']} · **Owner:** {data_summary['owner']}")
    st.markdown(f"**License:** {data_summary['license']}")
    st.write(f"Source archive: {data_summary['archive']['compressed_bytes']:,} bytes compressed; CSV member {data_summary['archive']['uncompressed_csv_bytes']:,} bytes uncompressed.")
    st.write(
        f"Source rows: {data_summary['source_rows']:,} · "
        f"columns: {data_summary['source_column_count']} · "
        f"cleaned sold-labeled rows: {data_summary['cleaning']['cleaned_rows']:,}"
    )
    coverage = data_summary["geographic_coverage"]
    jurisdiction_rows = coverage["jurisdictions"]
    state_count = sum(
        str(row["state"]).upper() not in EXCLUDED_TERRITORIES
        for row in jurisdiction_rows
    )
    st.write(
        f"Coverage: {state_count} states plus "
        f"{len(jurisdiction_rows) - state_count} other jurisdictions "
        f"({coverage['observed_jurisdictions_in_sold_training_data']} total)."
    )
    with st.expander("View represented states and jurisdictions"):
        st.dataframe(
            pd.DataFrame(coverage["jurisdictions"]),
            hide_index=True,
            width="stretch",
        )
    st.subheader("Observed source fields")
    st.code(", ".join(data_summary["source_schema"]))
    st.subheader("Usable model features")
    st.json(
        {
            key: value
            for key, value in data_summary["features"].items()
            if key != "price_usd"
        }
    )
    st.subheader("Known limitations")
    evaluation_limitations = list(evaluation["limitations"])
    if evaluation.get("hybrid_evaluation"):
        evaluation_limitations.extend(
            evaluation["hybrid_evaluation"]["limitations"]
        )
    for limitation in data_summary["limitations"] + evaluation_limitations:
        st.markdown(f"- {limitation}")
    st.info(
        "No county, year-built, property-type, latitude, or longitude field exists in the "
        "observed source schema. Those values are not requested or fabricated."
    )
    st.markdown(
        f"**Model in production:** {evaluation['best_model'].replace('_', ' ').title()} · "
        f"**Geographic test RMSE:** "
        f"{_currency(evaluation['best_model_test_metrics']['rmse_usd'])}"
    )


def _about() -> None:
    _hero(
        "About this project",
        "A transparent real-estate ML workflow",
        "A portfolio project built to demonstrate responsible data preparation, "
        "geographic validation, model comparison, and deployment.",
    )
    st.subheader("Problem statement")
    st.write(
        "Estimate a property’s source-listed price from available home attributes and "
        "location. Because the source price is not independently deed-verified, the "
        "application describes the output as an estimate of the dataset’s price field."
    )
    st.subheader("Machine-learning workflow")
    st.markdown(
        "1. Inspect and clean the public Kaggle dataset while retaining high-price records.\n"
        "2. Split by state+ZIP groups so validation and test ZIPs are unseen during training.\n"
        "3. Fit imputation, scaling, and cross-fitted location encoding inside each pipeline.\n"
        "4. Compare candidate models on the fixed split; choose the ML model by validation RMSE.\n"
        "5. Tune the model/comparable blend weight on validation MAE using training-only records.\n"
        "6. Calibrate empirical price ranges from validation residuals and report independent-test coverage."
    )
    st.subheader("Technologies")
    st.write("Python · Pandas · scikit-learn · XGBoost · CatBoost · Plotly · Streamlit")
    st.subheader("Project architecture")
    st.code(
        "app/kaggle_app.py          Streamlit analytics and prediction dashboard\n"
        "src/kaggle_data.py        Source cleaning and provenance\n"
        "src/kaggle_train.py       Existing geographic baseline\n"
        "src/kaggle_improve.py     Engineered candidate comparison\n"
        "src/kaggle_prediction_service.py  Input validation and model inference\n"
        "src/kaggle_hybrid_prediction_service.py  Comparable search and hybrid estimates\n"
        "src/kaggle_hybrid_train.py  Validation-based blend and residual calibration\n"
        "models/                   Persisted preprocessing/model pipelines\n"
        "reports/                  Audits, metrics, and feature importance",
        language="text",
    )
    st.subheader("Future improvements")
    st.markdown(
        "- Validate source prices against verified deed-level sales.\n"
        "- Add licensed county, property-type, year-built, and coordinate data.\n"
        "- Evaluate forward in time and report location-specific errors before deployment.\n"
        "- Calibrate prediction intervals on a separate, representative holdout."
    )


def main() -> None:
    try:
        data_summary = get_json(DATA_SUMMARY_PATH)
        evaluation = get_dashboard_evaluation()
        locations = get_locations()
        model = get_model(evaluation["production_model_path"])
        hybrid_service = (
            get_hybrid_service(str(DEFAULT_HYBRID_ARTIFACT_PATH))
            if DEFAULT_HYBRID_ARTIFACT_PATH.is_file()
            else None
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Dashboard artifacts could not be loaded: {error}")
        st.stop()

    page = st.sidebar.radio(
        "Navigate",
        [
            "Home",
            "House Price Prediction",
            "Data Analysis",
            "Model Performance",
            "Dataset Information",
            "About Project",
        ],
    )
    st.sidebar.caption("Kaggle sold-record model · ZIP-supported locations only")
    if page == "Home":
        _home(data_summary, evaluation)
    elif page == "House Price Prediction":
        _prediction(locations, model, hybrid_service)
    elif page == "Data Analysis":
        _data_analysis()
    elif page == "Model Performance":
        _model_performance(evaluation)
    elif page == "Dataset Information":
        _dataset_information(data_summary, evaluation)
    else:
        _about()


main()
