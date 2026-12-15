# Customer Churn Prediction System

A machine learning project that predicts whether a telecom customer is likely to churn using customer demographics, account information, subscription details, and service usage.

The project compares multiple classification algorithms, tunes model hyperparameters, evaluates performance, and provides an interactive prediction interface using Streamlit.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave helps businesses take preventive retention measures.

This project uses the IBM Telco Customer Churn dataset to:

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Build and evaluate machine learning classification models.
- Tune model hyperparameters.
- Develop an interactive web application for churn prediction.

## Technology Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Preprocessing:** StandardScaler, OneHotEncoder, OrdinalEncoder, ColumnTransformer, Pipelines
- **Model Optimization:** GridSearchCV, 5-Fold Cross-Validation, Hyperparameter Tuning, L1 Regularization, Feature Selection
- **Model Evaluation:** Accuracy, Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix
- **Deployment:** Streamlit, Joblib
- **Tools:** Jupyter Notebook, VS Code, Git, GitHub

## Dataset

**Dataset:** IBM Telco Customer Churn

- Original records: 7,043 customers
- Original features: 20 input features and 1 target column
- Target variable: `Churn`

Target encoding:

| Value | Meaning |
|---|---|
| 0 | Customer stays |
| 1 | Customer churns |

Class distribution:

| Class | Customers | Percentage |
|---|---:|---:|
| No Churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |

## Project Workflow

### 1. Data Cleaning

- Checked missing values and duplicates.
- Converted `TotalCharges` into numeric format.
- Handled 11 blank `TotalCharges` values.
- Encoded selected binary features.
- Verified customer IDs and data consistency.

### 2. Exploratory Data Analysis

Analyzed customer churn across:

- Customer demographics
- Contract types
- Tenure
- Monthly and total charges
- Payment methods
- Internet services
- Additional services

Some important observations:

- Month-to-month contracts have a substantially higher churn rate.
- Customers with shorter tenure are more likely to churn.
- Customers without online security and technical support show higher churn rates.
- Electronic check users have a higher churn rate than other payment groups.

### 3. Feature Engineering

Created three additional features:

- `TenureGroup`
- `MonthlyChargesGroup`
- `ServiceCount`

Removed `customerID` from the model input features.

Final engineered dataset: **7,043 rows × 23 columns**.

### 4. Data Preprocessing

- Separated features and target.
- Used stratified train-test splitting.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to nominal categorical features.
- Applied `OrdinalEncoder` to ordinal features.
- Used a `ColumnTransformer` and Scikit-learn Pipeline.

Train-test split:

- Training records: 5,634
- Testing records: 1,409

### 5. Model Training and Comparison

Evaluated multiple classification algorithms.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.48% | 65.71% | 55.35% | 60.09