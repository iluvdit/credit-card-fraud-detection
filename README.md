# Credit Card Fraud Detection

This project uses logistic regression to flag potentially fraudulent credit card transactions. Fraud made up about 0.21% of the cleaned dataset, so the notebook reports average precision, precision, recall, and a confusion matrix to show how the model handles the rare class.

## Run the notebook

1. Install the dependencies with `python -m pip install jupyter numpy pandas scikit-learn`.
2. Place a compatible CSV at `data/creditcard.csv`, or edit `DATA_PATH` in the notebook. The CSV must contain `Time`, `Amount`, `V1` through `V28`, and `Class` (0 for legitimate, 1 for fraud). The dataset is not included.
3. Open [credit-card-fraud-detection.ipynb](credit-card-fraud-detection.ipynb) in Jupyter and run all cells.

## Approach

- Remove duplicate rows and set aside a stratified 20% holdout.
- Fit median imputation and the Time and Amount transformations inside the training pipeline. The raw features use interquartile range clipping and a Yeo–Johnson transformation.
- Tune the regularization strength of a class-weighted logistic regression model with five-fold stratified cross-validation, using average precision to select the model.
- Evaluate the selected model once on the holdout.

## Results

The original project CSV had 116,242 rows after duplicate removal. The holdout contained 23,249 transactions, including 48 fraud cases.

| Holdout metric | Value |
| --- | ---: |
| Average precision | 0.6738 |
| Constant-score average precision | 0.0021 |
| ROC AUC | 0.9904 |
| Precision | 7.65% |
| Recall | 93.75% |
| F1 | 0.1415 |

At the default threshold, the model caught 45 of 48 fraud cases and flagged 543 legitimate transactions. That trade-off matters if someone needs to review every alert.

## Limitations

The random split measures performance on similar data from the same dataset. A time-based holdout would be a better check for future transactions. For a practical alert policy, choose a threshold using validation predictions and a target review capacity, then evaluate it on a separate holdout.
