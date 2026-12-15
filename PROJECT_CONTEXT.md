# Project Context: Customer Churn Prediction System

This document provides technical context for AI assistants and developers working on this project.

Its purpose is to preserve the project's implementation details, decisions, current progress, and future development plans.

## 1. Project Identity

**Project name:** Customer Churn Prediction System

**Repository:** https://github.com/HarshaKR-wq/customer-churn-prediction

**Primary objective:** Predict whether a telecom customer is likely to churn using machine learning.

**Dataset:** IBM Telco Customer Churn

**Primary model:** Tuned Logistic Regression

**Application:** Streamlit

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

## 3. Dataset Information

Original dataset shape:

`(7043, 21)`

Target column:

`Churn`

Target encoding:

- `0` = No churn
- `1` = Churn

Class distribution:

| Target | Count | Percentage |
|---|---:|---:|
| 0 | 5174 | 73.46% |
| 1 | 1869 | 26.54% |

The dataset contains customer demographics, account information, services, contract details, and billing information.

## 4. Data Cleaning

Completed tasks:

- Checked missing values.
- Checked duplicate rows.
- Checked duplicate customer IDs.
- Converted `TotalCharges` to numeric.
- Handled 11 blank `TotalCharges` values by converting them to zero.
- Encoded selected binary columns.
- Preserved categorical values such as `No phone service` and `No internet service`.

Important decisions:

- `customerID` is not used as a model feature.
- `MultipleLines` remains categorical because it contains `No phone service`.
- `TotalCharges` is not expected to equal `tenure * MonthlyCharges` exactly because monthly charges can change over time.

Cleaned dataset:

`data/processed/telco_customer_churn_cleaned.csv`

## 5. Exploratory Data Analysis

Completed analysis:

- Target distribution
- Churn by demographic features
- Churn by tenure
- Churn by monthly and total charges
- Churn by contract type
- Churn by payment method
- Churn by internet service
- Churn by additional services
- Multivariate analysis
- Correlation analysis
- Cramér's V association analysis

Important findings:

- Month-to-month contracts have a churn rate of approximately 42.71%.
- One-year contracts have a churn rate of approximately 11.27%.
- Two-year contracts have a churn rate of approximately 2.83%.
- Senior citizens have a higher churn rate than non-senior customers.
- Short-tenure customers are more likely to churn.
- Customers without online security and technical support have higher churn rates.
- Electronic check users have a churn rate of approximately 45.29%.

Correlation with churn:

| Feature | Correlation |
|---|---:|
| tenure | -0.352 |
| MonthlyCharges | 0.193 |
| TotalCharges | -0.198 |
| PaperlessBilling | 0.192 |
| SeniorCitizen | 0.151 |
| Partner | -0.150 |
| Dependents | -0.164 |

Cramér's V showed stronger associations between churn and:

- Contract
- OnlineSecurity
- TechSupport
- InternetService
- PaymentMethod

These are associations, not proof of causation.

## 6. Feature Engineering

Created three new features.

### TenureGroup

```python
pd.cut(
    tenure,
    bins=[-1, 12, 24, 48, 72],
    labels=['New', 'Early-stage', 'Mid-term', 'Long-term']
)
```

### MonthlyChargesGroup

```python
pd.cut(
    monthly_charges,
    bins=[-float('inf'), 35.50, 89.85, float('inf')],
    labels=['Low', 'Medium', 'High']
)
```

### ServiceCount

Counts the number of services marked `Yes` across:

- OnlineSecurity
- OnlineBackup
- DeviceProtection
- TechSupport
- StreamingTV
- StreamingMovies

Do not include `PhoneService` or `InternetService` in this count.

Final engineered dataset:

`data/processed/telco_customer_churn_feature_engineered.csv`

Shape:

`(7043, 23)`

## 7. Data Preprocessing

Features:

- 22 input features
- 1 target feature

Train-test split:

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Result:

- X_train: 5634 rows
- X_test: 1409 rows

Feature groups:

```python
numerical_cols = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'ServiceCount'
]

nominal_cols = [
    'gender',
    'MultipleLines',
    'InternetService',
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies',
    'Contract',
    'PaymentMethod'
]

ordinal_cols = [
    'TenureGroup',
    'MonthlyChargesGroup'
]

binary_cols = [
    'SeniorCitizen',
    'Partner',
    'Dependents',
    'PhoneService',
    'PaperlessBilling'
]
```

Preprocessing:

- StandardScaler for numerical features.
- OneHotEncoder(handle_unknown='ignore') for nominal features.
- OrdinalEncoder for ordinal features.
- Remainder passthrough for binary features.

Processed feature count:

`44`

Important: During cross-validation and model tuning, preprocessing must remain inside the Scikit-learn Pipeline to prevent data leakage.

## 8. Model Training

Initial models evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Support Vector Machine
- Decision Tree

Initial comparison:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.48% | 65.71% | 55.35% | 60.09% | 84.13% |
| Random Forest | 78.07% | 61.17% | 47.59% | 53.53% | 81.72% |
| XGBoost | 80.84% | 67.69% | 53.21% | 59.58% | 84.57% |
| KNN | 75.59% | 54.17% | 52.14% | 53.13% | 77.66% |
| Naive Bayes | 69.62% | 46.03% | 83.69% | 59.39% | 81.12% |
| SVM | 79.28% | 65.07% | 47.33% | 54.80% | 78.96% |
| Decision Tree | 72.60% | 48.43% | 49.47% | 48.94% | 65.19% |

## 9. Hyperparameter Tuning

GridSearchCV was applied to:

- Logistic Regression
- Gaussian Naive Bayes
- XGBoost

Logistic Regression parameter grid:

```python
param_grid = {
    'model__C': [0.01, 0.1, 1, 10, 100],
    'model__class_weight': [None, 'balanced']
}
```

Settings:

- cv = 5
- scoring = 'f1'
- n_jobs = -1
- verbose = 1

The Logistic Regression tuning selected parameters based on cross-validation F1 score.

Tuned model comparison:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 74.02% | 50.69% | 78.88% | 61.72% | 84.02% |
| Naive Bayes | 69.62% | 46.03% | 83.69% | 59.39% | 81.12% |
| XGBoost | 80.06% | 65.98% | 51.34% | 57.74% | 84.55% |

## 10. Selected Model

Selected model:

**Tuned Logistic Regression**

Reason:

- Highest F1 score among the tuned candidates.
- Strong churn recall.
- Suitable balance between precision and recall for the project's chosen objective.

Final test metrics:

| Metric | Score |
|---|---:|
| Accuracy | 74.02% |
| Precision | 50.69% |
| Recall | 78.88% |
| F1 | 61.72% |
| ROC-AUC | 84.02% |

Confusion matrix:

```text
[[748, 287],
 [ 79, 295]]
```

Interpretation:

- True negatives: 748
- False positives: 287
- False negatives: 79
- True positives: 295

The model catches a relatively high proportion of actual churners, but it also produces false positives.

## 11. Feature Selection Experiment

Used L1-based feature selection with `SelectFromModel`.

Results:

- Selected 35 of 44 processed features.
- Combined feature selection and Logistic Regression tuning were tested.
- Best CV F1 was approximately 63.33%.
- Test F1 was approximately 61.84%.

The original tuned Logistic Regression pipeline was retained because the feature-selection experiment did not provide a meaningful improvement.

Feature selection and hyperparameter tuning are maintained as separate experiments.

## 12. Saved Model

Primary saved model:

`models/logistic_regression_tuned.joblib`

The saved object is a complete Scikit-learn Pipeline containing:

1. Preprocessor
2. Logistic Regression model

Important:

- The pipeline expects the original 22 engineered input features.
- Do not manually scale or one-hot encode input data before prediction.
- Pass a DataFrame with the correct feature names.
- The pipeline performs preprocessing internally.
- Use `predict_proba()` for churn probabilities.
- Class `1` represents churn.

The separately saved preprocessor is:

`models/preprocessor.joblib`

## 13. Streamlit Application

Main application file:

`app.py`

The application:

- Loads the saved Logistic Regression pipeline.
- Collects customer details through an interactive form.
- Generates engineered features.
- Creates a DataFrame with the expected 22 input columns.
- Predicts customer churn.
- Displays churn and stay probabilities.

Feature engineering in Streamlit must exactly match training.

### Input feature requirements

The application must generate:

- TenureGroup
- MonthlyChargesGroup
- ServiceCount

The six services counted for ServiceCount must match the feature engineering notebook.

### Prediction interpretation

```text
Prediction 0 = Customer likely to stay
Prediction 1 = Customer likely to churn
```

Churn probability must correspond to class 1.

The model is loaded using Joblib and cached with Streamlit's `st.cache_resource`.

Run locally:

```bash
streamlit run app.py
```

## 14. Current Repository Structure

```text
customer-churn-prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_CONTEXT.md
│
├── data/
│   └── processed/
│
├── models/
│   ├── logistic_regression_tuned.joblib
│   └── preprocessor.joblib
│
├── notebooks/
│
├── src/
├── reports/
└── dashboard/
```

Check the actual repository before assuming every listed directory contains completed files.

## 15. Current Project Status

### Completed

- Data cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Initial model comparison
- Hyperparameter tuning
- Feature selection experiment
- Final model selection
- Model serialization
- Streamlit application
- Local application testing
- GitHub repository setup
- Requirements file

### Planned Improvements

- SHAP model explainability.
- Feature-level explanations for individual predictions.
- Customer retention recommendations.
- Deployment using Streamlit Community Cloud.
- Final documentation and project presentation.

Do not describe planned features as completed unless they have actually been implemented.

## 16. Instructions for AI Assistants

When helping with this project:

1. Read this file before suggesting changes.
2. Preserve the existing project architecture unless a change is necessary.
3. Do not assume planned features have already been implemented.
4. Do not change the selected model without explaining why.
5. Ensure Streamlit feature engineering matches the training notebook.
6. Avoid preprocessing the input twice.
7. Keep the saved model compatible with the installed Scikit-learn version.
8. Explain technical concepts in beginner-friendly language.
9. Avoid unnecessary code and unrelated features.
10. When teaching, explain the purpose and context before asking the developer to implement something.

The developer prefers to write code independently and receive explanations and implementation guidance rather than complete code unless explicitly requested.

## 17. Resume and Portfolio Guidance

Describe this as a machine learning classification project involving:

- Customer churn analysis
- Feature engineering
- Data preprocessing
- Classification model comparison
- Cross-validation and hyperparameter tuning
- Model evaluation
- Streamlit deployment/application development

Use the measured model metrics accurately.

Do not claim production deployment, SHAP explanations, or automated retention recommendations until those features are implemented.