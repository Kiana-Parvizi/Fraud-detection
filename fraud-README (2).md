# 🕵️ Bank Fraud Detection

An end-to-end machine learning project on highly imbalanced data: EDA, leakage-safe preprocessing, model comparison, threshold selection and honest evaluation.

## Dataset
A **teaching dataset** of 10,020 bank transactions (10,000 after removing 20 duplicates). Only 118 are fraud (1.18%). Target: `is_fraud`.

## Workflow
1. Inspection, duplicate and validity checks
2. Missing values: median/`missing` category inside the pipeline, with missing indicators
3. Stratified 80/20 split before target-based analysis
4. Outliers analysed and kept (unusual transactions matter in fraud detection)
5. Univariate, bivariate (statistical tests), multivariate, PCA, t-SNE, correlation, mutual information
6. Feature engineering: amount-to-average ratio, log features, cyclic hour, night and remote-international flags
7. Eight models with repeated stratified cross-validation, resampling comparison, grid search
8. Threshold chosen on out-of-fold predictions
9. Test evaluation with bootstrap confidence intervals and permutation importance

## Key Findings
- International, card-not-present, online and electronics transactions have higher fraud rates.
- International transactions without a physical card have about a 6.9% fraud rate in the training data.
- Transaction amount alone does not separate fraud from legitimate transactions.

## Results
Final model: **Logistic Regression** (CV PR-AUC 0.076, ROC-AUC 0.736).

| Test metric (2,000 rows, 24 frauds) | Value | 95% CI |
|---|---|---|
| PR-AUC (random ≈ 0.012) | 0.041 | 0.018 – 0.108 |
| ROC-AUC | 0.691 | 0.583 – 0.796 |
| Recall at chosen threshold | 0.208 (5 of 24) | 0.056 – 0.400 |
| Precision at chosen threshold | 0.029 (5 of 173 alerts) | |

Reviewing the riskiest 20% of transactions finds 12 of the 24 frauds.

### ⚠️ Honest assessment
The predictive signal in this data is **weak**. The model is better than chance but is **not ready for production**. Assuming $5 per alert review and a loss equal to the transaction amount, it does not save meaningful money. Accuracy is not used: always predicting "legitimate" scores 98.8% and catches no fraud.

## Visuals
![Fraud rate heatmaps](images/fraud_heatmaps.png)
![Model comparison](images/model_comparison.png)
![Test evaluation](images/test_evaluation.png)
![Feature importance](images/feature_importance.png)

## Project Structure
```
├── data/                         # dataset
├── notebooks/fraud_detection.ipynb
├── src/features.py               # cleaning and features
├── src/predict.py                # score new transactions
├── models/                       # trained model and metrics
├── images/
└── requirements.txt
```

## Usage
Requires Python 3.11+.
```bash
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection.ipynb
python src/predict.py data/bank_fraud_teaching_dataset.csv predictions.csv
```

## Next Steps
Collect more fraud examples and richer data (timestamps, device, location history, merchant ID), use time-based validation, and try SMOTE, LightGBM or CatBoost.
