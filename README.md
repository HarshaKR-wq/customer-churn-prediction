# Customer Churn Prediction System

A machine learning project that predicts whether a telecom customer is likely to churn using customer demographics, account information, subscription details, and service usage.

The project involves exploratory data analysis, feature engineering, model comparison, hyperparameter tuning, feature selection, and an interactive Streamlit application.

## Live Demo

🚀 **Try the deployed application:**

[Customer Churn Prediction System](https://customer-churn-prediction-ormpatxrajp3k7mywzxgcj.streamlit.app/)

## Application Screenshots

### Application Interface

![Application Interface](images/app_home.png)

### Churn Prediction Result

![Churn Prediction Result](images/churn_prediction.png)

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave helps businesses take preventive retention measures.

The main objectives are:

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Build and compare machine learning classification models.
- Optimize model performance using hyperparameter tuning.
- Develop an interactive application for customer churn prediction.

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

- Total records: 7,043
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

Important observations:

- Month-to-month contracts have substantially higher churn.
- Customers with shorter tenure are more likely to churn.
- Customers without online security and technical support show higher churn rates.
- Electronic check users have higher churn rates than other payment groups.

### 3. Feature Engineering

Created three additional features:

- `TenureGroup`
- `MonthlyChargesGroup`
- `ServiceCount`

Removed `customerID` from model input features.

Final engineered dataset: **7,043 rows × 23 columns**.

### 4. Data Preprocessing

- Stratified train-test splitting.
- StandardScaler for numerical features.
- OneHotEncoder for nominal categorical features.
- OrdinalEncoder for ordinal features.
- ColumnTransformer and Scikit-learn Pipelines.

Dataset split:

- Training records: 5,634
- Testing records: 1,409

### 5. Model Training and Comparison

Evaluated multiple classification algorithms.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.48% | 65.71% | 55.35% | 60.09% | 84.13% |
| Random Forest | 78.07% | 61.17% | 47.59% | 53.53% | 81.72% |
| XGBoost | 80.84% | 67.69% | 53.21% | 59.58% | 84.57% |
| KNN | 75.59% | 54.17% | 52.14% | 53.13% | 77.66% |
| Naive Bayes | 69.62% | 46.03% | 83.69% | 59.39% | 81.12% |
| SVM | 79.28% | 65.07% | 47.33% | 54.80% | 78.96% |
| Decision Tree | 72.60% | 48.43% | 49.47% | 48.94% | 65.19% |

### 6. Hyperparameter Tuning and Model Optimization

Applied GridSearchCV with 5-fold cross-validation to selected models:

- Logistic Regression
- Gaussian Naive Bayes
- XGBoost

Used F1-score-based model selection for Logistic Regression, including experiments with class weighting.

Also performed an L1-based feature selection experiment using SelectFromModel.

### 7. Final Model Evaluation

Selected **Tuned Logistic Regression** as the primary model.

| Metric | Score |
|---|---:|
| Accuracy | 74.02% |
| Precision | 50.69% |
| Recall | 78.88% |
| F1 Score | 61.72% |
| ROC-AUC | 84.02% |

Confusion Matrix:

| | Predicted Stay | Predicted Churn |
|---|---:|---:|
| Actual Stay | 748 | 287 |
| Actual Churn | 79 | 295 |

The selected model prioritizes identifying actual churners, achieving 78.88% recall.

### 8. Feature Selection Experiment

- Applied L1-based feature selection.
- Selected 35 out of 44 processed features.
- Compared the feature-selected model with the original tuned model.
- Achieved a similar test F1 score.

The original tuned Logistic Regression pipeline was retained as the primary model.

## Streamlit Application

Developed an interactive web application that allows users to:

- Enter customer information.
- Automatically generate engineered features.
- Predict whether a customer is likely to churn.
- View churn and stay probabilities.

The application uses the saved machine learning pipeline to perform preprocessing and prediction.

## Project Structure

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

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/HarshaKR-wq/customer-churn-prediction.git
```

### 2. Navigate to the project directory

```bash
cd customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Limitations

- The model is trained on a historical telecom dataset.
- Predictions depend on patterns in the training data.
- Model performance may vary across different customer populations.
- Predictions indicate churn risk, not certainty.

## Future Improvements

- SHAP-based model explainability.
- Individual customer prediction explanations.
- Customer retention recommendations.
- Further model optimization and evaluation.

## Author

**Harsha K R**

GitHub: [HarshaKR-wq](https://github.com/HarshaKR-wq)

Project Repository: [Customer Churn Prediction](https://github.com/HarshaKR-wq/customer-churn-prediction)