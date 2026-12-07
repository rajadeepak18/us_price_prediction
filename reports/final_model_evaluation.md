# Final Model Evaluation

## Dataset and validation

- Source: Florida Department of Revenue 2026F NAL property-roll and SDF sales records.
- Coverage: Miami-Dade County, Florida; 14,096 temporally eligible sales from 2026.
- Training and validation: 11,424 training rows from 63 ZIP groups; 2,672 held-out rows from 16 separate ZIP groups.
- Model selection: lowest mean RMSE across five-fold `GroupKFold` cross-validation grouped by ZIP.
- Price outliers were flagged during cleaning but retained when they were otherwise valid sales.

## Model comparison

| Model | Grouped CV MAE | Grouped CV RMSE | Grouped CV R² | Holdout MAE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (selected) | $405,180 | $1,311,407 | 0.637 | $464,247 | $1,776,801 | 0.515 |
| CatBoost | $407,461 | $1,322,276 | 0.620 | $439,782 | $1,548,631 | 0.631 |
| Random Forest | $411,906 | $1,430,156 | 0.552 | $413,483 | $1,473,153 | 0.666 |
| Decision Tree | $471,939 | $1,631,319 | 0.363 | $505,604 | $1,758,457 | 0.525 |
| Linear Regression | $1,000,636 | $1,894,896 | -0.051 | $799,298 | $1,746,572 | 0.531 |

The existing XGBoost pipeline remains selected because it had the lowest mean grouped-CV RMSE. Random Forest had the strongest held-out RMSE and R²; the holdout was not used to pick a replacement model. This difference is evidence of validation instability and is disclosed rather than hidden.

## Held-out error diagnostics

For the selected XGBoost model on the same 2,672-row held-out ZIP set:

- Median absolute error: **$131,157**.
- 90th / 95th percentile absolute error: **$694,073 / $1,302,556**.
- 53.6% of predictions were within 25% of the recorded sale price.
- The largest actual price was **$55,000,000**; the largest prediction was **$44,106,372**.

These are descriptive diagnostics for this particular held-out sample, not guarantees for future sales. Extreme valid prices help explain why RMSE is much larger than MAE.

## Highest XGBoost feature-importance values

The largest normalized model feature-importance shares were improvement-quality code 3 (7.92%), property-use code 004 (7.91%), ZIP 33154 (7.67%), Unincorporated County (7.59%), and Miami Beach (6.90%). These model associations are not causal explanations.

## Interpretation and limitations

- Errors are large in USD. The current model should be treated as an educational baseline, not a dependable appraisal.
- ZIP grouping tests performance on held-out ZIPs within one county; it does not establish statewide or national generalization.
- All included sales are from 2026, so historical and time-forward generalization have not been tested.
- There was no hyperparameter tuning or calibrated prediction interval.
- Bedrooms, bathrooms, coordinates, garage, and physical condition are unavailable. The dashboard does not pass them to the model.
- The Florida DOR improvement-quality code is not a physical-condition rating.
- XGBoost feature importance is associative, not causal.

The detailed fold/test metrics and transformed-feature importance values are in `reports/model_comparison/phase6_model_comparison.csv` and `reports/model_comparison/phase6_feature_importance.csv`. The loaded application model is `models/phase6_best_model.joblib`.
