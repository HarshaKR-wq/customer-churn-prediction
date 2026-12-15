# Project Context: Customer Churn Prediction System

This document contains the technical details, implementation decisions, model results, and development status of the Customer Churn Prediction System.

It is intended to help AI assistants and developers understand the existing project and continue development without repeating completed work or introducing unnecessary changes.

## 1. Project Information

- **Project:** Customer Churn Prediction System
- **Repository:** https://github.com/HarshaKR-wq/customer-churn-prediction
- **Live Application:** https://customer-churn-prediction-ormpatxrajp3k7mywzxgcj.streamlit.app/
- **Dataset:** IBM Telco Customer Churn
- **Primary Model:** Tuned Logistic Regression
- **Application:** Streamlit
- **Deployment:** Streamlit Community Cloud

## 2. Technology Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Preprocessing:** StandardScaler, OneHotEncoder, OrdinalEncoder, ColumnTransformer, Pipelines
- **Model Optimization:** GridSearchCV, 5-Fold Cross-Validation, Hyperparameter Tuning, L1 Regularization, Feature Selection
- **Evaluation:** Accuracy, Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix
- **Deployment:** Streamlit, Joblib
- **Tools:** Jupyter Notebook, VS Code, Git, GitHub

## 3. Dataset Information

Original dataset shape:

`(7043, 21)`

Target column:

`Churn`

Target encoding:

- 0 = No churn
- 1 = Churn

Class distribution:

| Target | Count | Percentage |
|---|---:|---:|
| 0 | 5,174 | 73.46% |
| 1 | 1,869 | 26.54% |

The dataset contains customer demographics, account information, services, contract details, and billing information.

## 4. Data Cleaning

Completed tasks:

- Checked missing values.
- Checked duplicate rows.
- Checked duplicate customer IDs.
- Converted `TotalCharges` to numeric.
- Handled 11 blank `TotalCharges` values by converting them to zero.
- Encoded selected binary columns.
- Preserved `No phone service` and `No internet service` as valid categories.

Important decisions:

- `customerID` is excluded from model input features.
- `MultipleLines` remains categorical.
- `TotalCharges` is not expected to equal `tenure * MonthlyCharges` exactly because monthly charges may change over time.

Cleaned dataset:

`data/processed/telco_customer_churn_cleaned.csv`

## 5. Exploratory Data Analysis

Completed:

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

- Month-to-month contract churn: approximately 42.71%.
- One-year contract churn: approximately 11.27%.
- Two-year contract churn: approximately 2.83%.
- Senior citizens have higher churn rates.
- Short-tenure customers are more likely to churn.
- Customers without online security and technical support show higher churn rates.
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

Cramér's V identified stronger associations between churn and Contract, OnlineSecurity, TechSupport, InternetService, and PaymentMethod.

These associations do not establish causation.

## 6. Feature Engineering

Three features were created.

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

Do not include PhoneService or InternetService in this count.

Final engineered dataset:

`data/processed/telco_customer_churn_feature_engineered.csv`

Shape:

`(7043, 23)`

## 7. Data Preprocessing

Input features: 22

Target: Churn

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

- X_train: 5,634 rows
- X_test: 1,409 rows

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

## 8. Model Training and Comparison

Initial models evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Support Vector Machine
- Decision Tree

Initial model results:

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

GridSearchCV with five-fold cross-validation was applied to:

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

The Logistic Regression model was selected using cross-validation F1 score.

The tuning experiment compared different regularization strengths and class-weight settings.

## 10. Tuned Model Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 74.02% | 50.69% | 78.88% | 61.72% | 84.02% |
| Naive Bayes | 69.62% | 46.03% | 83.69% | 59.39% | 81.12% |
| XGBoost | 80.06% | 65.98% | 51.34% | 57.74% | 84.55% |

The tuned Logistic Regression model achieved the highest F1 score among the tuned candidates.

## 11. Selected Model and Evaluation

Selected model:

**Tuned Logistic Regression**

Final test metrics:

| Metric | Score |
|---|---:|
| Accuracy | 74.02% |
| Precision | 50.69% |
| Recall | 78.88% |
| F1 Score | 61.72% |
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

The model prioritizes identifying churners, achieving relatively high recall at the cost of additional false positives.

## 12. Feature Selection Experiment

Used L1-based feature selection with `SelectFromModel`.

Results:

- Selected 35 out of 44 processed features.
- Combined feature selection and Logistic Regression tuning were tested.
- Best cross-validation F1 was approximately 63.33%.
- Test F1 was approximately 61.84%.

The original tuned Logistic Regression pipeline was retained because feature selection did not provide a meaningful improvement.

Feature selection and hyperparameter tuning were maintained as separate experiments.

## 13. Saved Model

Primary model:

`models/logistic_regression_tuned.joblib`

This is a complete Scikit-learn Pipeline containing:

1. Preprocessor
2. Logistic Regression model

Important implementation details:

- Expects the original 22 engineered input features.
- Do not manually scale or one-hot encode input data before prediction.
- Pass a DataFrame with the correct feature names.
- The pipeline performs preprocessing internally.
- Class 1 represents churn.
- Use `predict_proba()` to obtain prediction probabilities.

Separately saved preprocessor:

`models/preprocessor.joblib`

## 14. Streamlit Application

Main application:

`app.py`

The application:

- Loads the saved Logistic Regression pipeline.
- Collects customer information through an interactive form.
- Generates engineered features.
- Creates a DataFrame containing the expected 22 input features.
- Predicts customer churn.
- Displays churn and stay probabilities.

Feature engineering in Streamlit must exactly match the training notebook.

### Prediction interpretation

- Prediction 0 = Customer likely to stay.
- Prediction 1 = Customer likely to churn.

Churn probability must correspond to class 1.

The model is loaded using Joblib and cached using Streamlit's `st.cache_resource`.

## 15. Live Deployment

**Platform:** Streamlit Community Cloud

**Deployment status:** Successfully deployed.

**Live application:**

https://customer-churn-prediction-ormpatxrajp3k7mywzxgcj.streamlit.app/

**GitHub repository:**

https://github.com/HarshaKR-wq/customer-churn-prediction

Deployment configuration:

- Branch: main
- Main file: app.py
- Dependencies: requirements.txt
- Saved model: models/logistic_regression_tuned.joblib

The application is publicly accessible through its Streamlit URL.

## 16. Application Screenshots

Screenshots should be stored in:

```text
screenshots/
├── app_home.png
└── churn_prediction.png
```

- `app_home.png`: Main Streamlit application interface.
- `churn_prediction.png`: Example customer prediction result.

These screenshots are also referenced in the README.

## 17. Current Repository Structure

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
├── dashboard/
│
└── screenshots/
    ├── app_home.png
    └── churn_prediction.png
```

Check the actual repository before assuming every listed directory contains completed files.

## 18. Project Progress

### Completed

- Data cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Initial model comparison
- Cross-validation
- Hyperparameter tuning
- Feature selection experiment
- Final model selection
- Model evaluation
- Model serialization
- Streamlit application
- Local application testing
- GitHub repository
- Streamlit Community Cloud deployment
- Project documentation

### Planned Improvements

- SHAP-based model explainability.
- Individual customer prediction explanations.
- Customer retention recommendations.
- Further model optimization and evaluation.

Do not describe planned features as completed until they are implemented.

## 19. Instructions for AI Assistants

When working on this project:

1. Read this document before suggesting changes.
2. Preserve the existing project architecture unless a change is necessary.
3. Do not repeat completed work unnecessarily.
4. Do not assume planned features are implemented.
5. Do not change the selected model without explaining why.
6. Ensure Streamlit feature engineering matches the training notebook.
7. Avoid preprocessing input data twice.
8. Maintain compatibility between the saved model and installed Scikit-learn version.
9. Explain concepts in beginner-friendly language.
10. Avoid unnecessary code and unrelated features.

The developer prefers to write code independently and receive explanations and implementation guidance rather than complete code unless explicitly requested.

## 20. Resume and Portfolio Guidance

Describe this project using:

- Customer churn prediction
- Exploratory data analysis
- Feature engineering
- Data preprocessing
- Classification model comparison
- Cross-validation
- Hyperparameter tuning
- Feature selection
- Model evaluation
- Streamlit application development and deployment

Use the actual measured model results.

Do not claim production-scale deployment, SHAP explainability, or automated retention recommendations until those features are implemented.