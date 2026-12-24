# ChurnWatch – Customer Churn Intelligence

A Python-based customer churn analytics platform designed to help businesses understand customer behaviour, identify churn patterns, and explore retention opportunities.

## Project Overview

ChurnWatch is an interactive analytics dashboard built using Python, Streamlit, MySQL and data visualization libraries. It analyzes customer information and presents actionable business insights through interactive reports.

## Key Features

- Customer Overview Dashboard
- Exploratory Data Analysis
- Customer Churn Analysis
- Customer Segmentation
- Business Insights and PDF Reports
- Advanced Analytics
- Data Quality Analysis
- Individual Customer Profiles
- Rule-Based Customer Risk Assessment
- Customer Churn Factor Analysis
- SQL-Based Business Analysis

## Technology Stack

- Python
- Streamlit
- MySQL
- Pandas
- NumPy
- Plotly
- Matplotlib
- Seaborn
- SQL
- Git and GitHub

## Project Structure

```text
ChurnWatch/
├── app.py
├── pages/
├── src/
├── data/
│   ├── raw/
│   └── processed/
├── sql/
├── notebooks/
├── dashboard/
├── reports/
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd ChurnWatch
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Configure your MySQL database credentials in a local `.env` file.

7. Run the application:

```bash
streamlit run app.py
```

## Current Limitations

- Machine learning model evaluation and prediction are still under development.
- Customer risk assessment currently uses rule-based logic.
- Historical customer metrics should not be interpreted as guaranteed future outcomes.

## Future Enhancements

- Complete ML-based churn prediction.
- Model explainability and feature importance.
- Automated customer retention recommendations.
- Improved dashboard reporting.

## Author

Himanshu Kumar

B.Tech – Computer Science and Engineering