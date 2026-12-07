# USA House Price Predictor

An educational real-estate analytics project with a Streamlit dashboard and a saved
machine-learning pipeline. The Kaggle-backed model uses property records labeled
**sold** and supports only locations represented in its training sample. It is not a
nationwide appraisal service.

The original Florida DOR/Miami-Dade model and dashboard remain available separately;
they were not overwritten by this Kaggle extension.

## Features

- Streamlit dashboard for home overview, prediction, data analysis, model performance,
  dataset information, and project overview.
- Saved preprocessing-and-regression artifacts; the selected pipeline loads without
  model training at app startup.
- ZIP-grouped train/validation/test evaluation to reduce geographic leakage.
- Interactive Plotly charts for price distributions, state comparisons, property
  measurements, model errors, and verified source-record coverage.
- Comparison of the existing XGBoost baseline with Ridge, Random Forest, Extra Trees,
  HistGradientBoosting, XGBoost, and CatBoost using original and log-transformed targets.
- State-dependent city and ZIP selectors, validated against actual model-training
  locations; unsupported property inputs are not shown.
- Location support validated against state/city/ZIP locations present in model-training
  records; unsupported locations and invalid values are rejected.
- Hybrid estimates blend the selected model with filtered, training-only comparable
  records found by ZIP, then city, then state.
- Approximate price ranges use held-out validation residuals and show measured
  independent-test coverage; they are not labeled confidence intervals.
- Reproducible EDA charts, location coverage reports, model comparison, feature
  importance, actual-versus-predicted plot, and residual plot.
- The raw Kaggle archive is retained locally and is not modified during processing.

## Dataset and attribution

- **Dataset:** [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset)
- **Owner/version:** `ahmedshahriarsakib`, version 25.
- **Upstream:** Realtor.com.
- **Archive:** 2,226,382 rows; 12 observed columns; approximately 40.1 MB compressed
  and 178.9 MB uncompressed.
- **Observed schema:** `brokered_by`, `status`, `price`, `bed`, `bath`, `acre_lot`,
  `street`, `city`, `state`, `zip_code`, `house_size`, `prev_sold_date`.
- **Model target:** source `price` for records where `status == "sold"` and price is
  positive. This is **not independently verified against closing or deed records**.
  Listing/asking-price records are excluded from model training.
- **Cleaned rows:** 811,764 sold-labeled, positive-price records.
- **Coverage:** 52 US jurisdictions in the sold subset: 49 states, the District of
  Columbia, Puerto Rico, and the US Virgin Islands. Alaska and Guam have no qualifying
  sold-labeled records in this release. Several other jurisdictions have very few rows.
  The full archive has broader status coverage, but the model deliberately does not
  mix asking prices with sold-labeled prices.
- **Locations:** 12,747 cities and 19,738 valid five-digit ZIP codes in cleaned data.
- **County, coordinates, year built, and property type:** not present in the observed
  schema. No county values or unsupported property attributes are invented.
- Invalid/nonpositive prices are excluded; unparsable/negative property values are
  marked missing, and room counts above 100 are treated as invalid. High-price outliers
  are flagged for analysis but retained rather than cut off.
- **License:** Kaggle labels the license “Other (specified in description).” The
  description permits educational use and says rights remain with their respective
  owners. Do not redistribute the source archive or derived property-level data
  without permission. The archive and processed property data are excluded by
  `.gitignore`; download and build local artifacts before running the Kaggle app.

See [reports/kaggle_data_summary.json](reports/kaggle_data_summary.json) for the
full row audit, source schema, missingness, state/jurisdiction counts, price
distribution, cleaning decisions, and feature descriptions.

## Model and evaluation

The benchmark reuses the same 100,642-row state-stratified sample and fixed
state+ZIP-disjoint train/validation/test split as the original baseline. All sampled
jurisdictions remain in training; validation and test each contain 2,559 unseen
geographic groups. Numeric imputation, scaling, and cross-fitted location encoding fit
only on the training data. New candidates also derive living area per bedroom/bathroom,
lot-to-living-area ratio, and bathrooms per bedroom. Values above 50,000 sq ft are
treated as missing measurements in the new candidates, while their rows and target
prices are retained. High target prices are never discarded.

The source is strongly right-skewed: 57,795 cleaned records exceed the existing
$1.072M 1.5-IQR flag threshold, and the raw source has 3,996 prices above $10M. These
high values remain in training and can have a large effect on USD RMSE and R².
Geographic holdout performance is also harder than a random row split: held-out ZIPs
have no learned ZIP-specific target-encoding signal, and the source lacks county,
coordinates, year built, and property type.

The additional benchmark compared Ridge, Random Forest, Extra Trees,
HistGradientBoosting, XGBoost, and CatBoost with both original and log1p targets, plus
a regularized XGBoost variant. A new model was selected only if it beat the saved
baseline on validation RMSE. Extra Trees with the original target won; the original
XGBoost artifact remains unchanged as the baseline.

| Model | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Test RMSLE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing XGBoost baseline | $213,605 | $649,543 | 0.275 | $186,629 | $543,039 | 0.295 | 0.633 |
| **Extra Trees (selected)** | **$189,591** | **$589,823** | **0.403** | **$168,858** | **$500,637** | **0.401** | 0.639 |

Validation RMSE improved by **9.2%** versus the baseline. On the independent test
set, MAE improved by 9.5%, RMSE by 7.8%, and R² by 0.106. Test RMSLE is slightly
higher (0.639 versus 0.633), so the new model is not better on every metric. The
selected model is saved separately at
`models/kaggle_improved_model.joblib`; `models/kaggle_best_model.joblib` remains
unchanged. State-level test metrics are reported only for groups with at least 25 test
records.

Full results and subgroup reports:

- [reports/improved_model_comparison.csv](reports/improved_model_comparison.csv)
- [reports/improved_evaluation_report.json](reports/improved_evaluation_report.json)
- [reports/state_performance.csv](reports/state_performance.csv)
- [reports/price_range_performance.csv](reports/price_range_performance.csv)
- [reports/feature_importance.csv](reports/feature_importance.csv)
- [reports/improved_data_quality_audit.json](reports/improved_data_quality_audit.json)

The test RMSE remains substantial and can exceed the dataset’s median price. Results
are educational and do not establish appraisal accuracy. Feature importance is
associative, not causal.

## Hybrid approximate price estimate

The hybrid service retains the Extra Trees pipeline and original XGBoost baseline.
Candidate selection uses the existing fixed geographic validation comparison of
XGBoost, CatBoost, Random Forest, HistGradientBoosting, and the previous Extra Trees
candidate, including original-price and log1p target versions. Extra Trees with the
original target had the best validation RMSE among those candidates. The hybrid blend
weight was selected separately on validation by minimum MAE: 30% model and 70%
comparable-property estimate. When fewer than five suitable comparable training rows
exist, the app uses the model prediction alone.

Comparable search uses the same state and prefers an exact ZIP, then city, then state.
Candidates are filtered by living area (0.5x–2.0x), bedrooms (within 2), bathrooms
(within 1.5), and lot size (0.1x–10x where both are known). The estimate is the
similarity-weighted median of up to 50 closest eligible training rows. No validation or
test target prices enter the comparable reference. Since ZIP groups are held out,
validation/test comparables generally use city or state fallback; production ZIP
comparables are therefore not identically calibrated by this evaluation.

| Method | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Test median absolute percentage error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original XGBoost baseline | $213,605 | $649,543 | 0.275 | $186,629 | $543,039 | 0.295 | 31.02% |
| Existing Extra Trees model | $189,591 | $589,823 | 0.403 | $168,858 | $500,637 | 0.401 | 27.31% |
| **Hybrid model + comparables** | **$172,922** | **$571,097** | **0.440** | **$152,594** | **$485,433** | **0.436** | **23.17%** |

On the same independent geographic test set, the hybrid reduced MAE by 9.6% and RMSE
by 3.0% versus the prior Extra Trees model; R² rose by 0.036. These are measured results
for this split, not a guarantee of better estimates in every state or ZIP. Five
illustrative held-out property checks cover Florida, Texas, California, Arizona, and
New York; their individual errors vary and should not be read as state-wide accuracy.

The dashboard's approximate lower/upper values add the 10th/90th percentiles of signed
validation residuals to the prediction. This central 80% empirical band covered 80.0%
of validation outcomes and 80.3% of independent test outcomes, with a mean test width
of about $387,438. It is not a confidence interval. A wide range reflects substantial
remaining error and may not transfer to exact-ZIP comparables.

Hybrid artifacts and reports are saved separately; the original XGBoost artifact,
prior Extra Trees model, and Florida application are not overwritten:

- `models/kaggle_hybrid_model.joblib`
- `reports/hybrid_ml_model_comparison.csv`
- `reports/hybrid_evaluation_report.json`
- `reports/hybrid_state_performance.csv`
- `reports/hybrid_price_range_performance.csv`
- `reports/hybrid_feature_importance.csv`
- `reports/hybrid_validation_predictions.csv`
- `reports/hybrid_test_predictions.csv`

## EDA outputs

Charts are saved under `reports/figures/`:

- Sold-labeled price distribution.
- Median price and record counts by jurisdiction.
- Price versus living area, bedrooms, bathrooms, and lot area.
- Spearman correlation heatmap.
- Test-set actual-versus-predicted and residual plots.

Tables and the EDA summary are under `reports/kaggle_eda/` and in
`reports/kaggle_eda_summary.json`.

## Project architecture

```text
app/
    kaggle_app.py                 # Kaggle-backed default dashboard
    app.py                        # Existing Florida DOR dashboard
data/
    raw/                          # Local source archives; not redistributed
    processed/                    # Local cleaned rows and location inventories
models/
    kaggle_best_model.joblib
    kaggle_improved_model.joblib   # Selected only after improved validation
    kaggle_hybrid_model.joblib     # Validation-weighted model/comparable bundle
    phase6_best_model.joblib      # Existing Florida DOR model
reports/
    figures/
    model_comparison/
    kaggle_data_summary.json
    kaggle_evaluation_report.json
    improved_model_comparison.csv
    improved_evaluation_report.json
    state_performance.csv
    price_range_performance.csv
    feature_importance.csv
    improved_data_quality_audit.json
    hybrid_evaluation_report.json
    hybrid_ml_model_comparison.csv
    hybrid_state_performance.csv
    hybrid_price_range_performance.csv
    hybrid_feature_importance.csv
src/
    data_collection.py
    kaggle_data.py
    kaggle_eda.py
    kaggle_train.py
    kaggle_improve.py
    kaggle_prediction_service.py
    kaggle_hybrid_prediction_service.py
    kaggle_hybrid_train.py
    preprocess.py                 # Existing Florida DOR pipeline
    train.py                       # Existing Florida DOR benchmark
tests/
requirements.txt
README.md
.gitignore
```

## Installation (Windows PowerShell)

From the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, invoke the environment directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Build the Kaggle artifacts

The pinned public download is attempted without Kaggle credentials. If both
`KAGGLE_USERNAME` and `KAGGLE_KEY` are set, the downloader uses them without printing
their values. Existing archives are CRC-checked and never overwritten.

```powershell
.\.venv\Scripts\python.exe -m src.data_collection
.\.venv\Scripts\python.exe -m src.kaggle_data
.\.venv\Scripts\python.exe -m src.kaggle_eda
.\.venv\Scripts\python.exe -m src.kaggle_train
.\.venv\Scripts\python.exe -m src.kaggle_improve
.\.venv\Scripts\python.exe -m src.kaggle_hybrid_train
```

The cleaning step streams the source CSV in chunks. The model-comparison steps are
one-time commands; starting the dashboard only loads the selected saved pipeline. The
raw archive, processed property rows, location inventories, and row-level test
predictions are ignored by Git because of source-data terms. Review the dataset terms
before redistributing model artifacts.

## Run the Streamlit dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\kaggle_app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`. Keep the terminal
running while using the app. The older Florida-only dashboard remains available with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The Kaggle tests cover cleaning, preservation of expensive records, geographic splits,
feature engineering, saved-model loading, hybrid ZIP/city/state matching and insufficient
comparables, empirical ranges, valid predictions in California, Florida, Texas, Arizona,
and New York, missing optional ZIP/lot/room values, unsupported locations, and dynamic
state-dependent dashboard selectors. Existing Florida tests remain in the suite.

## Screenshots

Capture the running local dashboard for a portfolio or repository release. This
checkout does not claim screenshots that have not been captured.

## Limitations

- This dataset is not a verified deed-level sales database; its source price field is
  used only when status is labeled `sold`.
- Coverage is not all 50 states in the sold subset (Alaska is absent); sparse states
  and territories are not reliable merely because they appear in a selector.
- No counties, coordinates, year-built values, or property-type labels are available.
- Bedrooms and bathrooms are optional because many records lack them; missing numeric
  model inputs are imputed from training data.
- Data quality varies by state and price range; high-priced records are retained, and
  their extreme errors contribute disproportionately to RMSE.
- The model is trained on a capped, state-stratified sample and validated on unseen ZIP
  groups, not on all records or future sale dates.
- The residual-based empirical range is not a confidence interval. Its performance on
  future known-ZIP estimates is not established by ZIP-held-out validation.
- Estimates are educational outputs, not appraisals, offers, or financial advice.

## Future improvements

1. Verify completed sale amounts against a source with clear transactional semantics.
2. Add county-level data and time-aware external validation where licensed data permits.
3. Measure per-state and per-ZIP error before supporting location-specific claims.
4. Calibrate prediction intervals on a separate representative dataset.
5. Add refresh/version monitoring while preserving source licensing and provenance.
