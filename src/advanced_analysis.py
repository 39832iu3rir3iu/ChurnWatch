
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_telco_churn.csv")

# Create output directory
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")


print("\n========== ADVANCED CHURN ANALYSIS ==========")


# 1. Overall Churn Rate
churn_rate = (df["Churn"] == "Yes").mean() * 100

print("\n1. Overall Churn Rate:")
print(f"{churn_rate:.2f}%")


# 2. Contract-wise Churn Rate
contract_analysis = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\n2. Contract-wise Churn Rate:")
print(contract_analysis)

contract_analysis["Yes"].plot(
    kind="bar",
    figsize=(8, 5),
    title="Churn Rate by Contract Type"
)

plt.ylabel("Churn Rate (%)")
plt.xlabel("Contract Type")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/figures/contract_churn_rate.png")
plt.show()


# 3. Senior Citizen Churn Analysis
senior_analysis = pd.crosstab(
    df["SeniorCitizen"],
    df["Churn"],
    normalize="index"
) * 100

print("\n3. Senior Citizen Churn Rate:")
print(senior_analysis)

senior_analysis["Yes"].plot(
    kind="bar",
    figsize=(7, 5),
    title="Churn Rate: Senior vs Non-Senior"
)

plt.ylabel("Churn Rate (%)")
plt.xlabel("Senior Citizen (0 = No, 1 = Yes)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/senior_citizen_churn.png")
plt.show()


# 4. Dependents vs Churn
dependents_analysis = pd.crosstab(
    df["Dependents"],
    df["Churn"],
    normalize="index"
) * 100

print("\n4. Dependents-wise Churn Rate:")
print(dependents_analysis)

dependents_analysis["Yes"].plot(
    kind="bar",
    figsize=(7, 5),
    title="Churn Rate by Dependents"
)

plt.ylabel("Churn Rate (%)")
plt.xlabel("Has Dependents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/dependents_churn.png")
plt.show()


# 5. Internet Service Churn Analysis
internet_analysis = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print("\n5. Internet Service Churn Rate:")
print(internet_analysis)

internet_analysis["Yes"].plot(
    kind="bar",
    figsize=(8, 5),
    title="Churn Rate by Internet Service"
)

plt.ylabel("Churn Rate (%)")
plt.xlabel("Internet Service")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/internet_churn_rate.png")
plt.show()


# 6. Monthly Revenue Risk Estimation
churned_customers = df[df["Churn"] == "Yes"]

estimated_monthly_revenue_risk = (
    churned_customers["MonthlyCharges"].sum()
)

print("\n6. Monthly Revenue Risk:")
print(
    f"Estimated monthly revenue at risk: "
    f"${estimated_monthly_revenue_risk:,.2f}"
)

print(
    "Number of churned customers:",
    len(churned_customers)
)

print(
    "Average monthly charges of churned customers:",
    round(churned_customers["MonthlyCharges"].mean(), 2)
)


# 7. Churn Rate by Payment Method
payment_analysis = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print("\n7. Payment Method Churn Rate:")
print(payment_analysis)


# 8. Business Summary
print("\n========== BUSINESS SUMMARY ==========")

print(
    "Highest churn contract:",
    contract_analysis["Yes"].idxmax()
)

print(
    "Highest churn internet service:",
    internet_analysis["Yes"].idxmax()
)

print(
    "Highest churn payment method:",
    payment_analysis["Yes"].idxmax()
)

print("\nAdvanced Analysis Completed Successfully!")
