
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_telco_churn.csv")


# Create output directory
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")


print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Dataset Overview
print("\nDataset Shape:", df.shape)

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)


# 2. Overall Churn Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.savefig("reports/figures/churn_distribution.png")
plt.show()


# 3. Gender vs Churn
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="gender", hue="Churn")

plt.title("Gender vs Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.savefig("reports/figures/gender_churn.png")
plt.show()


# 4. Contract Type vs Churn
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)

plt.savefig("reports/figures/contract_churn.png")
plt.show()


# 5. Monthly Charges vs Churn
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="MonthlyCharges")

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.savefig("reports/figures/monthly_charges_churn.png")
plt.show()


# 6. Tenure vs Churn
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="tenure")

plt.title("Customer Tenure vs Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Tenure (Months)")

plt.savefig("reports/figures/tenure_churn.png")
plt.show()


# 7. Payment Method vs Churn
plt.figure(figsize=(10, 5))

sns.countplot(data=df, x="PaymentMethod", hue="Churn")

plt.title("Payment Method vs Customer Churn")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)

plt.savefig("reports/figures/payment_method_churn.png")
plt.show()


# 8. Internet Service vs Churn
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="InternetService", hue="Churn")

plt.title("Internet Service vs Customer Churn")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.savefig("reports/figures/internet_service_churn.png")
plt.show()


# 9. Average Monthly Charges by Churn
print("\nAverage Monthly Charges by Churn:")
print(df.groupby("Churn")["MonthlyCharges"].mean())


# 10. Average Tenure by Churn
print("\nAverage Tenure by Churn:")
print(df.groupby("Churn")["tenure"].mean())


# 11. Contract-wise Churn Percentage
print("\nContract-wise Churn Percentage:")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn)


# 12. Payment Method-wise Churn Percentage
print("\nPayment Method-wise Churn Percentage:")

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print(payment_churn)


print("\n========== EDA COMPLETED ==========")
print("All charts saved in reports/figures/")
