# ChurnWatch – Customer Churn Intelligence

A Python-based Customer Churn Intelligence platform that analyzes customer behaviour, identifies churn patterns, predicts potential customer churn using Machine Learning, and provides actionable business insights.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. ChurnWatch helps analyze customer data, identify customers at risk of leaving, and understand the factors associated with customer churn.

The application combines Data Analytics, Machine Learning, interactive dashboards, and MySQL database integration in one platform.

## Key Features

- **Customer Overview:** Interactive overview of customer data and key metrics.
- **Churn Analysis:** Analyze churn patterns and customer behaviour.
- **Customer Segmentation:** Explore different customer groups.
- **Business Insights:** Identify useful business trends and insights.
- **Churn Risk Analysis:** Categorize customers based on churn risk.
- **Data Quality Analysis:** Detect and handle missing values and data inconsistencies.
- **Customer Profile:** Explore individual customer information.
- **Churn Prediction:** Generate predictions using a trained ML model and manual customer inputs.
- **Model Evaluation:** Compare Logistic Regression and Random Forest.
- **Churn Factors:** Explore factors associated with customer churn.
- **Prediction History:** Store, review, filter, and download saved predictions.
- **MySQL Integration:** Maintain customer records and prediction history.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Database | MySQL |
| Database Connectivity | SQLAlchemy, PyMySQL |
| Model Storage | Joblib |

## Machine Learning Models

ChurnWatch compares two classification algorithms:

1. Logistic Regression
2. Random Forest Classifier

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

The current saved model selection is based on F1-score.

### Current Model Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 75.59% |
| Precision | 50.43% | 52.83% |
| Recall | 78.34% | 74.87% |
| F1-score | 61.36% | 61.95% |
| ROC-AUC | 84.16% | 83.79% |

Random Forest is currently selected based on its slightly higher F1-score.

These results are dataset-specific and should not be interpreted as a guarantee of real-world prediction performance.

## Project Structure

```text
Project 2/
│
├── app.py
├── pages/
│   ├── 1_Customer_Overview.py
│   ├── 2_Churn_Analysis.py
│   ├── 3_Customer_Segments.py
│   ├── 4_Business_Insights.py
│   ├── 5_Churn_Risk_Analysis.py
│   ├── 6_Data_Quality.py
│   ├── 7_Customer_Profile.py
│   ├── 8_Churn_Prediction.py
│   ├── 9_Model_Evaluation.py
│   ├── 10_Churn_Factors.py
│   └── 11_Prediction_History.py
│
├── src/
│   ├── database.py
│   ├── churn_model.py
│   └── import_customers.py
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── models/
│   └── best_churn_model.joblib
│
├── .env
├── requirements.txt
└── README.md
```

*Note: Update this structure if your actual project contains additional modules or folders.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/39832iu3rir3iu/ChurnWatch.git
cd ChurnWatch
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Database

Install and configure MySQL.

Create the required database and tables using the project's database setup scripts.

Configure database connection variables in a local `.env` file. Never upload actual database passwords or credentials to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Database Integration

ChurnWatch uses MySQL to store customer records and prediction history.

The prediction history includes:

- Prediction ID
- Customer ID (when linked to an existing customer)
- Churn probability
- Risk category
- Model name
- Prediction type
- Prediction date

## Business Value

ChurnWatch can help businesses:

- Identify customers who may be at risk of leaving.
- Understand customer churn patterns.
- Analyze customer segments.
- Explore factors associated with churn.
- Support data-driven customer retention decisions.

## Future Scope

The project can be extended with model explainability, advanced hyperparameter tuning, automated retention recommendations, and additional deployment capabilities.

## Author

Developed as a Data Analytics and Machine Learning portfolio project.

**Project:** ChurnWatch – Customer Churn Intelligence  
**GitHub:** https://github.com/39832iu3rir3iu/ChurnWatch