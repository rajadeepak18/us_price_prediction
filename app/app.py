"""Streamlit analytics and prediction dashboard for Miami-Dade sale records."""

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

from src.prediction_service import (  # noqa: E402
    MODEL_SALE_YEAR,
    SUPPORTED_COUNTY_NAME,
    SUPPORTED_STATE,
    available_cities,
    available_improvement_quality_codes,
    available_property_codes,
    available_zip_codes,
    build_prediction_features,
    load_model,
    load_reference_data,
    predict_price,
)

COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "phase6_model_comparison.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "phase6_feature_importance.csv"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_comparison" / "phase6_training_summary.json"
PROPERTY_CODE_LABELS = {
    "001": "001 - Single-family",
    "002": "002 - Mobile homes",
    "004": "004 - Condominiums",
    "005": "005 - Cooperatives",
    "007": "007 - Miscellaneous residential",
    "008": "008 - Multifamily (under 10 units)",
}

st.set_page_config(
    page_title="USA House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_reference_data() -> pd.DataFrame:
    return load_reference_data()


@st.cache_resource(show_spinner="Loading saved model…")
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_model_reports() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    comparison = pd.read_csv(COMPARISON_PATH)
    importance = pd.read_csv(IMPORTANCE_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return comparison, importance, summary


st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI', sans-serif; }
    .stApp { background: #f5f7fa; color: #152238; }
    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] * { color: #edf4fa !important; }
    .hero {
        background: linear-gradient(120deg, #102a43 0%, #174e67 66%, #228b83 100%);
        border-radius: 20px; padding: 2rem 2.2rem; color: white; margin-bottom: 1.1rem;
    }
    .hero h1 { font-family: 'Aptos Display', 'Segoe UI', sans-serif; color: white; margin: .15rem 0 .45rem; }
    .hero p { color: #d7e8f0; max-width: 760px; margin-bottom: 0; }
    .eyebrow { color: #93dfcf; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; font-size: .75rem; }
    .section-label { color: #16877e; text-transform: uppercase; letter-spacing: .1em; font-size: .75rem; font-weight: 700; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf0; padding: 1rem 1.2rem; border-radius: 14px;
        box-shadow: 0 3px 14px rgba(16, 42, 67, .045);
    }
    div[data-testid="stMetricLabel"] { color: #607286; }
    div[data-testid="stMetricValue"] { color: #102a43; font-family: 'Aptos Display', 'Segoe UI', sans-serif; }
    .stButton > button[kind="primary"], .stFormSubmitButton > button {
        background: #16877e; border: 0; color: white; border-radius: 10px;
        min-height: 3rem; font-weight: 700; letter-spacing: .03em;
    }
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover { background: #116c65; color: white; }
    div[data-testid="stAlert"] { border-radius: 12px; }
    h1, h2, h3 { font-family: 'Aptos Display', 'Segoe UI', sans-serif; color: #102a43; }
    footer { visibility: hidden; }
    @media (max-width: 760px) {
        .hero { padding: 1.35rem; border-radius: 15px; }
        .hero h1 { font-size: 1.65rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: min(100%, 280px) !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _supported_location_summary(frame: pd.DataFrame) -> tuple[int, int, int]:
    return (
        int(frame["city"].nunique()),
        int(frame["zip_code"].nunique(dropna=True)),
        int(len(frame)),
    )


def _currency(value: float) -> str:
    return f"${value:,.0f}"


def _hero(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _price_distribution_chart(data: pd.DataFrame):
    fig = px.histogram(
        data,
        x="price_usd",
        nbins=48,
        color_discrete_sequence=["#16877e"],
        labels={"price_usd": "Recorded sale price (USD)", "count": "Sales"},
    )
    fig.update_xaxes(type="log", tickprefix="$", tickformat="~s", title="Sale price (log scale)")
    fig.update_yaxes(title="Recorded sales")
    fig.update_layout(
        height=360,
        margin=dict(l=12, r=12, t=18, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        bargap=0.08,
    )
    return fig


def _zip_chart(data: pd.DataFrame):
    summary = (
        data.dropna(subset=["zip_code"])
        .groupby("zip_code", observed=True)["price_usd"]
        .agg(sales="size", median_price="median")
        .reset_index()
        .query("sales >= 30")
        .nlargest(20, "sales")
        .sort_values("median_price")
    )
    fig = px.bar(
        summary,
        x="median_price",
        y="zip_code",
        orientation="h",
        color="median_price",
        color_continuous_scale=["#bde6df", "#16877e"],
        hover_data={"sales": True, "median_price": ":$,.0f"},
        labels={"median_price": "Median recorded sale price", "zip_code": "ZIP code"},
    )
    fig.update_layout(
        height=560,
        coloraxis_showscale=False,
        margin=dict(l=12, r=12, t=18, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
    )
    return fig


def _living_area_chart(data: pd.DataFrame):
    plot_data = data.dropna(subset=["living_area_sqft", "price_usd"]).copy()
    if len(plot_data) > 4000:
        plot_data = plot_data.sample(4000, random_state=42)
    fig = px.scatter(
        plot_data,
        x="living_area_sqft",
        y="price_usd",
        color="property_use_code",
        opacity=0.45,
        labels={
            "living_area_sqft": "Living area (sq ft)",
            "price_usd": "Recorded sale price (USD)",
            "property_use_code": "DOR property-use code",
        },
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig.update_yaxes(type="log", tickprefix="$", tickformat="~s")
    fig.update_layout(
        height=410,
        margin=dict(l=12, r=12, t=18, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        legend_title_text="Property-use code",
    )
    return fig


def _render_home(
    data: pd.DataFrame,
    comparison: pd.DataFrame,
    summary: dict,
) -> None:
    _hero(
        "Property intelligence · Florida",
        "USA HOUSE PRICE PREDICTOR",
        "Explore real recorded Miami-Dade residential sales and generate an estimate "
        "with the project’s saved XGBoost prediction pipeline.",
    )
    st.warning(
        "Coverage is limited to observed Miami-Dade County, Florida, locations and "
        "2026 sale records. This is an educational estimate—not an appraisal or "
        "a nationwide service."
    )
    cities, zips, rows = _supported_location_summary(data)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Eligible recorded sales", f"{rows:,}")
    kpi2.metric("Mean recorded sale", _currency(float(data["price_usd"].mean())))
    kpi3.metric("Median recorded sale", _currency(float(data["price_usd"].median())))
    kpi4.metric("Observed cities / ZIPs", f"{cities} / {zips}")

    st.markdown("#### Market snapshot")
    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(
            _price_distribution_chart(data),
            width="stretch",
            key="home_price_distribution",
        )
    with right:
        st.markdown("##### Saved model")
        st.markdown(
            f"**{summary['best_model'].upper()}** · "
            f"{summary['validation']['cross_validation']}"
        )
        selected = comparison.loc[comparison["model"].eq(summary["best_model"])].iloc[0]
        st.metric("Grouped CV RMSE", _currency(float(selected["cv_rmse_mean_usd"])))
        st.metric("Held-out ZIP RMSE", _currency(float(selected["test_rmse_usd"])))
        st.caption(
            "Model selection followed mean grouped-CV RMSE. The holdout result is "
            "shown separately and was not used to select the model."
        )
    st.markdown("#### Supported prediction area")
    st.info(
        f"Florida (FL) · {SUPPORTED_COUNTY_NAME} County · "
        f"{cities} observed cities · {zips} observed ZIP codes. "
        "Other states and counties are not supported."
    )


def _render_prediction(data: pd.DataFrame, model) -> None:
    _hero(
        "Saved model · supported locations only",
        "Estimate a property value",
        "Enter the supported property and location attributes. The trained pipeline "
        "handles missing lot area or ZIP code using its fitted preprocessing steps.",
    )
    st.info(
        "The model was trained on 2026 Miami-Dade sales. Bedrooms and bathrooms are "
        "collected only as optional context and are not used in the model because "
        "they are absent from the source records."
    )

    cities = available_cities(data)
    if not cities:
        st.error("No supported cities were found in the reference data.")
        return

    with st.form("prediction_form"):
        st.markdown("##### Location")
        location1, location2, location3, location4 = st.columns(4)
        with location1:
            st.selectbox("State", [SUPPORTED_STATE], format_func=lambda _: "Florida (FL)")
        with location2:
            st.selectbox("County", [SUPPORTED_COUNTY_NAME])
        with location3:
            city = st.selectbox("City", cities, index=cities.index("Miami") if "Miami" in cities else 0)
        with location4:
            zip_options = ["Not provided"] + available_zip_codes(data, city)
            zip_code_choice = st.selectbox("ZIP code (optional)", zip_options)

        st.markdown("##### Property details")
        property1, property2, property3 = st.columns(3)
        with property1:
            living_area = st.number_input(
                "Living area (sq ft)",
                min_value=1,
                max_value=100000,
                value=1500,
                step=50,
            )
            bedrooms = st.number_input(
                "Bedrooms · optional context only",
                min_value=0,
                max_value=30,
                value=0,
                step=1,
                help="Not used by the prediction model; bedroom counts are unavailable in this source.",
            )
        with property2:
            lot_area = st.number_input(
                "Lot area (sq ft) · 0 = unavailable",
                min_value=0,
                max_value=10000000,
                value=0,
                step=100,
                help="If unavailable, leave at 0; the saved pipeline imputes the missing feature.",
            )
            bathrooms = st.number_input(
                "Bathrooms · optional context only",
                min_value=0.0,
                max_value=30.0,
                value=0.0,
                step=0.5,
                help="Not used by the prediction model; bathroom counts are unavailable in this source.",
            )
        with property3:
            year_built = st.number_input(
                "Year built",
                min_value=1600,
                max_value=MODEL_SALE_YEAR,
                value=2000,
                step=1,
            )
            property_codes = available_property_codes(data)
            property_use_code = st.selectbox(
                "DOR property-use code",
                property_codes,
                format_func=lambda value: PROPERTY_CODE_LABELS.get(value, value),
            )
            quality_codes = available_improvement_quality_codes(data)
            quality_code = st.selectbox(
                "DOR improvement-quality code",
                quality_codes,
                help="This is an assessment quality code, not a physical-condition rating.",
            )
        submitted = st.form_submit_button(
            "PREDICT HOUSE PRICE",
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            features = build_prediction_features(
                data,
                state=SUPPORTED_STATE,
                county=SUPPORTED_COUNTY_NAME,
                city=city,
                zip_code=None if zip_code_choice == "Not provided" else zip_code_choice,
                living_area_sqft=living_area,
                lot_area_sqft=None if lot_area == 0 else lot_area,
                year_built=year_built,
                property_use_code=property_use_code,
                improvement_quality_code=quality_code,
            )
            estimated_price = predict_price(model, features)
        except ValueError as error:
            st.error(str(error))
            return
        st.success("Estimate generated using the saved preprocessing and prediction pipeline.")
        st.markdown("### Estimated value")
        result1, result2 = st.columns([1, 1])
        result1.metric("Estimated 2026 sale price", _currency(estimated_price))
        result2.metric(
            "Estimated price per sq ft",
            f"${estimated_price / float(living_area):,.2f}",
        )
        st.markdown("##### Input summary")
        st.dataframe(
            pd.DataFrame(
                [
                    ("State / county", "Florida · Miami-Dade"),
                    ("City / ZIP", f"{city} · {zip_code_choice}"),
                    ("Living area", f"{living_area:,.0f} sq ft"),
                    (
                        "Lot area",
                        f"{lot_area:,.0f} sq ft" if lot_area else "Not provided; model imputed",
                    ),
                    ("Year built", str(year_built)),
                    (
                        "Bedrooms / bathrooms",
                        f"{bedrooms:g} / {bathrooms:g} (context only; not modeled)",
                    ),
                    ("DOR property-use code", property_use_code),
                    ("DOR improvement-quality code", quality_code),
                ],
                columns=["Input", "Value"],
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "The displayed price per square foot is the model estimate divided by "
            "the entered living area; it is not an independent model prediction."
        )
        st.warning(
            "No confidence interval is shown: this model has not been calibrated for "
            "prediction intervals. Estimates may be unreliable for unusual properties, "
            "unrepresented ZIPs, or conditions not present in the training data."
        )


def _render_analysis(data: pd.DataFrame) -> None:
    _hero(
        "Observed records · descriptive analysis",
        "Miami-Dade market analysis",
        "Every chart summarizes actual eligible sale rows. Price distributions are "
        "skewed, so median and count should be considered alongside the mean.",
    )
    top1, top2, top3 = st.columns(3)
    top1.metric("Mean recorded price", _currency(float(data["price_usd"].mean())))
    top2.metric("Median recorded price", _currency(float(data["price_usd"].median())))
    top3.metric("Median living area", f"{data['living_area_sqft'].median():,.0f} sq ft")

    st.plotly_chart(
        _price_distribution_chart(data),
        width="stretch",
        key="analysis_price_distribution",
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Median price by ZIP")
        st.plotly_chart(_zip_chart(data), width="stretch", key="zip_median_chart")
    with col2:
        st.markdown("#### Living area versus recorded sale price")
        st.plotly_chart(
            _living_area_chart(data),
            width="stretch",
            key="living_area_chart",
        )
    unavailable1, unavailable2 = st.columns(2)
    unavailable1.info(
        "**Bedroom versus price:** unavailable. Bedroom counts are not present "
        "in the Miami-Dade DOR dataset."
    )
    unavailable2.info(
        "**Bathroom versus price:** unavailable. Bathroom counts are not present "
        "in the Miami-Dade DOR dataset."
    )
    st.caption(
        "Source timeframe: eligible sale months February–September 2026. "
        "No latitude/longitude is available for a map."
    )


def _render_performance(
    comparison: pd.DataFrame,
    importance: pd.DataFrame,
    summary: dict,
) -> None:
    _hero(
        "Model evaluation · ZIP-grouped validation",
        "Performance & model transparency",
        "All five regressors used the same training data, ZIP-grouped validation "
        "strategy, and train-only preprocessing pipelines.",
    )
    selected = comparison.loc[comparison["model"].eq(summary["best_model"])].iloc[0]
    cards = st.columns(4)
    cards[0].metric("Selected model", str(summary["best_model"]).upper())
    cards[1].metric("CV MAE", _currency(float(selected["cv_mae_mean_usd"])))
    cards[2].metric("CV RMSE", _currency(float(selected["cv_rmse_mean_usd"])))
    cards[3].metric("CV R²", f"{float(selected['cv_r2_mean']):.3f}")

    st.markdown("#### Comparable test-set results")
    display = comparison[
        [
            "model",
            "cv_mae_mean_usd",
            "cv_rmse_mean_usd",
            "cv_r2_mean",
            "test_mae_usd",
            "test_rmse_usd",
            "test_r2",
            "test_rmsle",
        ]
    ].copy()
    display.columns = [
        "Model",
        "CV MAE (USD)",
        "CV RMSE (USD)",
        "CV R²",
        "Test MAE (USD)",
        "Test RMSE (USD)",
        "Test R²",
        "Test RMSLE",
    ]
    st.dataframe(
        display.style.format(
            {
                "CV MAE (USD)": "${:,.0f}",
                "CV RMSE (USD)": "${:,.0f}",
                "CV R²": "{:.3f}",
                "Test MAE (USD)": "${:,.0f}",
                "Test RMSE (USD)": "${:,.0f}",
                "Test R²": "{:.3f}",
                "Test RMSLE": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Model selection: lowest mean 5-fold GroupKFold RMSE by ZIP on the training "
        f"portion. The independent holdout used {summary['validation']['test_rows']:,} "
        f"rows across {summary['validation']['test_zip_groups']} ZIP groups."
    )
    xgb_importance = importance.loc[importance["model"].eq(summary["best_model"])].head(15)
    if not xgb_importance.empty:
        st.markdown("#### Top transformed-feature importances")
        fig = px.bar(
            xgb_importance.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#16877e"],
            labels={"importance": "Model feature importance", "feature": ""},
        )
        fig.update_layout(
            height=460,
            margin=dict(l=12, r=12, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
        )
        st.plotly_chart(fig, width="stretch", key="feature_importance")

    st.markdown("#### Model limitations")
    for limitation in summary["limitations"]:
        st.markdown(f"- {limitation}")
    st.warning(
        "The top CV model differs from the strongest holdout result. XGBoost was "
        "retained because selection was based on cross-validation, not the holdout. "
        "Errors are large and performance is exploratory."
    )


def _render_about(summary: dict) -> None:
    _hero(
        "Project overview",
        "About this project",
        "A reproducible, modular housing-price machine-learning workflow built "
        "from official Florida public property and sale records.",
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### Objective")
        st.write(
            "Estimate a 2026 residential sale price from supported Miami-Dade "
            "location, living-area, lot-area, build-year, and Florida DOR assessment "
            "attributes. The project demonstrates a full data science pipeline; it "
            "does not provide a national market estimate."
        )
        st.markdown("#### Dataset source")
        st.write(
            "Florida Department of Revenue 2026F NAL (property roll) and SDF "
            "(sales data) files for Miami-Dade County, joined using a county-safe "
            "parcel key. The raw archives are preserved unchanged."
        )
        st.markdown(
            "[Florida DOR Property Data Portal](https://floridarevenue.com/property/dataportal/Pages/default.aspx)"
        )
    with right:
        st.markdown("#### Technologies")
        st.write(
            "Python · Pandas · scikit-learn pipelines · XGBoost · CatBoost · "
            "Streamlit · Plotly · unittest"
        )
        st.markdown("#### Machine-learning workflow")
        st.write(
            "Public records → schema-aware cleaning → temporal eligibility guard → "
            "feature engineering → ZIP-grouped holdout and cross-validation → "
            "five-model benchmark → saved end-to-end prediction pipeline."
        )
        st.markdown("#### Future improvements")
        st.write(
            "Expand to additional counties and years; obtain validated bedrooms, "
            "bathrooms, coordinates, and property-condition fields; add time-based "
            "evaluation; calibrate uncertainty intervals; and monitor drift."
        )

    st.markdown("#### Coverage and use")
    st.info(
        f"Rows used for model training: {summary['rows_used']:,}. Coverage: "
        "Miami-Dade County, Florida; all eligible transactions are from 2026. "
        "Features do not include bedrooms, bathrooms, coordinates, garage, or "
        "physical condition. DOR improvement-quality code is not a condition rating."
    )


def main() -> None:
    try:
        reference_data = get_reference_data()
        model = get_model()
        comparison, importance, summary = get_model_reports()
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as error:
        st.error(f"Dashboard could not load a required project artifact: {error}")
        st.stop()

    st.sidebar.markdown("### 🏠 Property Intelligence")
    st.sidebar.caption("Miami-Dade · Florida · 2026 records")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Home dashboard",
            "House price prediction",
            "Data analysis",
            "Model performance",
            "About project",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Estimates are for educational use only. Coverage is limited to "
        "Miami-Dade, Florida."
    )

    if page == "Home dashboard":
        _render_home(reference_data, comparison, summary)
    elif page == "House price prediction":
        _render_prediction(reference_data, model)
    elif page == "Data analysis":
        _render_analysis(reference_data)
    elif page == "Model performance":
        _render_performance(comparison, importance, summary)
    else:
        _render_about(summary)


if __name__ == "__main__":
    main()
