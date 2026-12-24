
import pandas as pd
import os


# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_telco_churn.csv")


print("\n========== BUSINESS INSIGHTS ==========")


# 1. Overall Business Performance
total_customers = len(df)

churned_customers = df[df["Churn"] == "Yes"]

retained_customers = df[df["Churn"] == "No"]

churn_rate = len(churned_customers) / total_customers * 100

retention_rate = len(retained_customers) / total_customers * 100

print("\n1. Overall Customer Performance")

print("Total Customers:", total_customers)
print("Churned Customers:", len(churned_customers))
print("Retained Customers:", len(retained_customers))

print(f"Churn Rate: {churn_rate:.2f}%")
print(f"Retention Rate: {retention_rate:.2f}%")


# 2. Contract Analysis
contract_analysis = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

highest_contract = contract_analysis["Yes"].idxmax()

highest_contract_rate = contract_analysis["Yes"].max()

print("\n2. Contract Analysis")

print(contract_analysis)

print(
    f"\nInsight: {highest_contract} customers "
    f"have the highest churn rate of "
    f"{highest_contract_rate:.2f}%."
)


# 3. Tenure Analysis
tenure_analysis = df.groupby("Churn")["tenure"].mean()

print("\n3. Customer Tenure Analysis")

print(tenure_analysis)

print(
    "\nInsight: Average tenure of churned customers:",
    round(tenure_analysis["Yes"], 2),
    "months"
)

print(
    "Average tenure of retained customers:",
    round(tenure_analysis["No"], 2),
    "months"
)


# 4. Monthly Charges Analysis
charges_analysis = df.groupby("Churn")["MonthlyCharges"].mean()

print("\n4. Monthly Charges Analysis")

print(charges_analysis)

print(
    "\nInsight: Average monthly charges of churned customers:",
    round(charges_analysis["Yes"], 2)
)

print(
    "Average monthly charges of retained customers:",
    round(charges_analysis["No"], 2)
)


# 5. Payment Method Analysis
payment_analysis = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

highest_payment = payment_analysis["Yes"].idxmax()

print("\n5. Payment Method Analysis")

print(payment_analysis)

print(
    "\nInsight: Customers using",
    highest_payment,
    "have the highest churn rate."
)


# 6. Internet Service Analysis
internet_analysis = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

highest_internet = internet_analysis["Yes"].idxmax()

print("\n6. Internet Service Analysis")

print(internet_analysis)

print(
    "\nInsight: Customers using",
    highest_internet,
    "have the highest churn rate."
)


# 7. Revenue Risk
revenue_risk = churned_customers["MonthlyCharges"].sum()

print("\n7. Revenue Risk Analysis")

print(
    f"Estimated Monthly Revenue at Risk: "
    f"${revenue_risk:,.2f}"
)


# 8. Business Recommendations
print("\n========== BUSINESS RECOMMENDATIONS ==========")

print("\n1. Contract Strategy:")
print(
    f"Focus retention campaigns on "
    f"{highest_contract} customers."
)

print("\n2. Customer Retention:")
print(
    "Provide onboarding support and engagement "
    "programs to newer customers."
)

print("\n3. Pricing Strategy:")
print(
    "Review pricing and service value for customers "
    "with relatively high monthly charges."
)

print("\n4. Payment Strategy:")
print(
    f"Investigate payment-related friction among "
    f"{highest_payment} users."
)

print("\n5. Internet Service Strategy:")
print(
    f"Investigate service quality and customer "
    f"experience for {highest_internet} users."
)

print("\n========== ANALYSIS COMPLETED ==========")
