# ChurnWatch – Customer Churn Intelligence

**ChurnWatch** is a Python-based customer churn analytics platform that helps businesses understand customer behaviour, analyze churn patterns, identify high-risk customer segments, and explore data-driven retention opportunities.

Built with Python, Streamlit, MySQL, and interactive data visualization libraries, the platform transforms customer data into meaningful business insights through an interactive dashboard.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. ChurnWatch aims to make customer data easier to understand by providing interactive analysis of customer demographics, services, billing patterns, and churn behaviour.

The platform allows users to explore customer-level information, identify patterns associated with churn, and generate insights that can support better business decisions.

## Key Features

- **Customer Overview Dashboard** – View overall customer statistics and key performance indicators.
- **Churn Analysis** – Explore churn distribution and customer behaviour patterns.
- **Customer Segmentation** – Analyze customers across different categories and groups.
- **Business Insights** – Discover business trends and generate PDF reports.
- **Data Quality Analysis** – Examine missing values, duplicates, and data consistency.
- **Customer Profiles** – Search and explore individual customer information.
- **Rule-Based Risk Assessment** – Assess customer risk using predefined business rules.
- **Churn Factor Analysis** – Compare churn rates across customer attributes.
- **Interactive Visualizations** – Explore data through interactive charts and filters.
- **SQL-Based Analysis** – Support structured customer data analysis using SQL, where configured.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard Framework | Streamlit |
| Database | MySQL |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Query Language | SQL |
| Development Tools | VS Code, Git, GitHub |

## Project Structure

```text
ChurnWatch/
│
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
├── README.md
└── .gitignore
```

*Note: This represents the intended project organization. Update it to match the folders and files actually present in the repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd ChurnWatch
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment (Windows)

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Configure the Database

- Ensure MySQL is installed and running.
- Create the required database.
- Configure database credentials using a local `.env` file.
- Keep credentials private and never commit `.env` to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Current Limitations

- Machine learning model training and evaluation are not yet fully implemented.
- Customer risk assessment currently relies on rule-based logic rather than a trained machine learning model.
- Churn factor analysis identifies historical patterns and should not be interpreted as proof of causation.
- Historical customer metrics do not guarantee future customer behaviour.

## Future Enhancements

- Implement and evaluate machine learning models for churn prediction.
- Add model explainability and feature importance analysis.
- Develop more advanced customer retention recommendations.
- Improve reporting and dashboard customization.
- Explore deployment options for wider accessibility.

## Author

**Himanshu Kumar**  
B.Tech – Computer Science and Engineering

---

*ChurnWatch is a portfolio project focused on applying Python, SQL, data analysis, and visualization techniques to a real-world business problem.*