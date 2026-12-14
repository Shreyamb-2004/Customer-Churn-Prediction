# Customer Churn Prediction

## Project Overview
This project predicts whether a telecommunications customer is likely to leave the service (churn) using customer account and service information. It includes a Jupyter Notebook for data preparation, model training and evaluation, and a Streamlit web app for interactive predictions and model insights.

## Objectives
- Explore and prepare the Telco Customer Churn dataset.
- Preprocess numerical and categorical features.
- Train and evaluate churn-classification models.
- Estimate a customer's churn probability from entered details.
- Show feature-importance and SHAP-based explanations.

## Dataset
The project uses `data/Telco_Customer_Churn.csv`.

The target column is `Churn` (`Yes` or `No`). The notebook converts the target to binary values for modelling (`Yes` = 1, `No` = 0). Features used include:

- **Customer/account:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`
- **Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Billing/contract:** `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`

The notebook converts `TotalCharges` to numeric and removes rows where that conversion leaves a missing value.

## Models
The project includes these trained classification models:
- Logistic Regression
- Random Forest
- XGBoost

The notebook evaluates model predictions with classification metrics such as precision, recall, F1-score, confusion matrix, and ROC-AUC. It also explores cross-validation, feature importance, churn-risk groups, and the precision/recall trade-off at different probability thresholds.

Saved model files are located in `notebook/`:
- `logistic_model.pkl`
- `rf_model.pkl`
- `xgb_model.pkl`

## Project Structure
```text
customer churn - Copy/
├── data/
│   └── Telco_Customer_Churn.csv
├── notebook/
│   ├── customer.ipynb
│   ├── logistic_model.pkl
│   ├── rf_model.pkl
│   └── xgb_model.pkl
├── python/
│   └── app.py
└── README.md
```

## Installation
Use Python 3.10 or another Python version compatible with the listed libraries.

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install the dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib shap xgboost jupyter
```

## Run the Notebook
Open the notebook with Jupyter:

```bash
jupyter notebook
```

Then open `notebook/customer.ipynb`.

**Note:** The notebook contains a local Windows file path in its CSV-loading cell. If needed, change it to a path that matches your downloaded project, for example:

```python
data = pd.read_csv("data/Telco_Customer_Churn.csv")
```

## Run the Streamlit App
From the project root, run:

```bash
streamlit run python/app.py
```

The app provides:
- **Prediction:** enter customer details, select a model, and view the predicted churn probability and risk category.
- **Model Insights:** view the top features contributing to Random Forest churn predictions.
- **SHAP explanation:** view an explanation for a prediction.

The app loads the saved model files from the `notebook/` directory. Keep those files in place when running the app.

## Important Notes
- The app uses SHAP for explanations and requires its dependencies to be installed.
- The notebook, app, and saved model files should be kept together in the project structure shown above.
- Model performance can vary depending on the data split, preprocessing, model settings, and software versions.
- Predictions are estimates from trained models, not guarantees that a customer will churn.

## Tools and Libraries
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, XGBoost, SHAP, Joblib, Jupyter Notebook, and Streamlit.
