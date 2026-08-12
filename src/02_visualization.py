import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("E Commerce Dataset.csv")

# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# -------------------------------
# 1. Customer Churn Distribution
# -------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()

# Save figure
plt.savefig("outputs/churn_distribution.png", bbox_inches="tight")
plt.close()

print("Churn distribution chart saved successfully.")

# --------------------------------
# 2. Satisfaction Score vs Churn
# --------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="SatisfactionScore",
    hue="Churn"
)

plt.title("Customer Churn by Satisfaction Score")
plt.xlabel("Satisfaction Score")
plt.ylabel("Number of Customers")
plt.legend(title="Churn")

plt.tight_layout()

# Save figure
plt.savefig("outputs/satisfaction_vs_churn.png", bbox_inches="tight")
plt.close()

print("Satisfaction vs churn chart saved successfully.")

# --------------------------------
# 3. Warehouse Distance vs Churn
# --------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="WarehouseToHome"
)

plt.title("Warehouse to Home Distance by Churn")
plt.xlabel("Churn")
plt.ylabel("Warehouse to Home Distance")

plt.tight_layout()

# Save figure
plt.savefig("outputs/warehouse_distance_vs_churn.png", bbox_inches="tight")
plt.close()

print("Warehouse distance vs churn chart saved successfully.")

# --------------------------------
# 4. Cashback Amount Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="CashbackAmount",
    kde=True
)

plt.title("Cashback Amount Distribution")
plt.xlabel("Cashback Amount")
plt.ylabel("Number of Customers")

plt.tight_layout()

# Save figure
plt.savefig("outputs/cashback_distribution.png", bbox_inches="tight")
plt.close()

print("Cashback distribution chart saved successfully.")

# --------------------------------
# 5. Order Count Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="OrderCount",
    kde=True
)

plt.title("Order Count Distribution")
plt.xlabel("Number of Orders")
plt.ylabel("Number of Customers")

plt.tight_layout()

# Save figure
plt.savefig("outputs/order_count_distribution.png", bbox_inches="tight")
plt.close()

print("Order count distribution chart saved successfully.")