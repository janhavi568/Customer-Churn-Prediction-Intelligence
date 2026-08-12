import pandas as pd
import os

# Load dataset
df = pd.read_csv("E Commerce Dataset.csv")

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# --------------------------------
# 1. Basic Customer Metrics
# --------------------------------

total_customers = len(df)

churned_customers = df["Churn"].sum()

churn_rate = (churned_customers / total_customers) * 100

print("========== CUSTOMER ANALYTICS ==========")
print(f"Total Customers: {total_customers}")
print(f"Churned Customers: {churned_customers}")
print(f"Churn Rate: {churn_rate:.2f}%")

# --------------------------------
# 2. Order Frequency
# --------------------------------

average_order_count = df["OrderCount"].mean()

print(f"Average Order Count: {average_order_count:.2f}")

# --------------------------------
# 3. Customer Tenure
# --------------------------------

average_tenure = df["Tenure"].mean()

print(f"Average Customer Tenure: {average_tenure:.2f}")

# --------------------------------
# 4. Last Order Activity
# --------------------------------

average_days_since_order = df["DaySinceLastOrder"].mean()

print(f"Average Days Since Last Order: {average_days_since_order:.2f}")

print("========================================")

# --------------------------------
# 5. Behavioral Comparison by Churn
# --------------------------------

behavior_summary = df.groupby("Churn")[
    ["Tenure", "OrderCount", "DaySinceLastOrder"]
].mean()

print("\n========== BEHAVIOR BY CHURN ==========")
print(behavior_summary)

# Save summary
behavior_summary.to_csv("outputs/behavior_by_churn.csv")

print("\nBehavior summary saved successfully.")

# --------------------------------
# 6. Customer Segmentation
# --------------------------------

def assign_customer_segment(tenure):
    if tenure <= 3:
        return "New"
    elif tenure <= 10:
        return "Established"
    else:
        return "Loyal"


df["CustomerSegment"] = df["Tenure"].apply(assign_customer_segment)

segment_summary = df.groupby("CustomerSegment").agg(
    Customers=("CustomerID", "count"),
    Churned=("Churn", "sum"),
    AverageOrders=("OrderCount", "mean")
)

segment_summary["ChurnRate"] = (
    segment_summary["Churned"] /
    segment_summary["Customers"] * 100
)

print("\n========== CUSTOMER SEGMENTS ==========")
print(segment_summary)

# Save segment analysis
segment_summary.to_csv("outputs/customer_segments.csv")

print("\nCustomer segment analysis saved successfully.")

# --------------------------------
# 7. Rolling Order Frequency
# --------------------------------

df_sorted = df.sort_values("CustomerID").copy()

df_sorted["RollingOrderAverage"] = (
    df_sorted["OrderCount"]
    .rolling(window=30, min_periods=1)
    .mean()
)

rolling_summary = df_sorted[
    ["CustomerID", "OrderCount", "RollingOrderAverage"]
]

# Save rolling analysis
rolling_summary.to_csv(
    "outputs/rolling_order_analysis.csv",
    index=False
)

print("\n========== ROLLING ORDER ANALYSIS ==========")
print(rolling_summary.tail(10))

print("\nRolling order analysis saved successfully.")