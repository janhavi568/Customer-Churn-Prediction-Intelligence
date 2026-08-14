import pandas as pd
import os

# Load dataset
df = pd.read_csv("E Commerce Dataset.csv")

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------

# Complaint to Order Ratio
df["Complaint_To_Order_Ratio"] = (
    df["Complain"] / df["OrderCount"].replace(0, 1)
)

# Average Cashback Per Order
df["Average_Cashback_Per_Order"] = (
    df["CashbackAmount"] / df["OrderCount"].replace(0, 1)
)

# Engagement Score
df["Engagement_Score"] = (
    df["OrderCount"]
    + df["SatisfactionScore"]
    + df["WarehouseToHome"]
)

# -----------------------------
# SELECT NUMERIC FEATURES
# -----------------------------

target = "Churn"

feature_columns = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
    "Complaint_To_Order_Ratio",
    "Average_Cashback_Per_Order",
    "Engagement_Score"
]

# Keep only columns that actually exist
feature_columns = [
    col for col in feature_columns
    if col in df.columns
]

X = df[feature_columns].copy()
y = df[target].copy()

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------

X = X.fillna(X.median(numeric_only=True))

# -----------------------------
# VARIANCE THRESHOLD
# -----------------------------

from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.01)

X_variance = selector.fit_transform(X)

selected_variance_features = X.columns[selector.get_support()]

X_variance = pd.DataFrame(
    X_variance,
    columns=selected_variance_features
)

# -----------------------------
# CORRELATION WITH CHURN
# -----------------------------

correlation = X_variance.corrwith(y)

correlation = correlation.sort_values(
    key=lambda x: abs(x),
    ascending=False
)

print("\n========== FEATURE ENGINEERING ==========")

print("\nCreated Features:")
print(
    df[
        [
            "Complaint_To_Order_Ratio",
            "Average_Cashback_Per_Order",
            "Engagement_Score"
        ]
    ].head()
)

print("\nFeature Correlation with Churn:")
print(correlation)

# Select features with meaningful correlation
selected_features = correlation[
    correlation.abs() >= 0.05
].index.tolist()

X_final = X_variance[selected_features]

# -----------------------------
# SAVE CLEAN FEATURE MATRIX
# -----------------------------

os.makedirs("outputs", exist_ok=True)

X_final["Churn"] = y.values

X_final.to_csv(
    "outputs/clean_feature_matrix.csv",
    index=False
)

print("\nSelected Features:")
print(selected_features)

print("\nClean feature matrix saved successfully.")