# Credit Card Fraud Detection

A logistic regression baseline for flagging potentially fraudulent credit card transactions. Fraud accounted for about **0.21%** of the cleaned dataset. At the default threshold, the model caught **45 of 48** fraud cases and flagged **543** legitimate transactions.

## Run the notebook

1. Install the dependencies with `python -m pip install jupyter numpy pandas scikit-learn`.
2. Place a compatible CSV at `data/creditcard.csv`, or set `DATA_PATH` in the notebook. The CSV needs `Time`, `Amount`, `V1` through `V28`, and `Class` (0 = legitimate, 1 = fraud). The dataset is supplied separately.
3. Open [credit-card-fraud-detection.ipynb](credit-card-fraud-detection.ipynb) in Jupyter or PyCharm and run all cells. The published notebook also includes the saved outputs.

## Workflow

1. Validate the expected columns and binary labels. Remove **463 duplicate rows**, leaving **116,242 transactions**.
2. Use a stratified 80/20 split to preserve the fraud rate.

   | Split | Transactions | Fraud cases | Fraud rate |
   | --- | ---: | ---: | ---: |
   | Training | 92,993 | 191 | 0.2054% |
   | Holdout | 23,249 | 48 | 0.2065% |

3. Fit median imputation inside the training pipeline. Apply interquartile range clipping and a Yeo–Johnson transform to `Time` and `Amount`.
4. Tune class-weighted logistic regression with five-fold stratified cross-validation. The selected **C = 0.01** achieved **0.6861 mean validation average precision**. Evaluate the fitted model on the separate holdout.

## Holdout results

| Metric | Value |
| --- | ---: |
| Average precision | 0.6738 |
| Constant-score average precision | 0.0021 |
| ROC AUC | 0.9904 |
| Precision | 0.0765 (7.65%) |
| Recall | 0.9375 (93.75%) |
| F1 | 0.1415 |

### Confusion matrix

Rows are actual labels. Columns are predicted labels at the default threshold.

| Actual / predicted | Legitimate | Fraud |
| --- | ---: | ---: |
| Legitimate | 22,658 | 543 |
| Fraud | 3 | 45 |

The model flagged **588 transactions**, of which **45** were fraud. It missed **3** fraud cases. Average precision measures how well the model ranks fraud across thresholds, while the precision and recall above describe the default threshold.

## Limitations

The random holdout measures performance on similar transactions from this dataset. For a deployment study, choose a threshold on validation data using a target alert volume, then check performance on transactions from a later time period.
