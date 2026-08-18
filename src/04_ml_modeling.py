import pandas as pd
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
args = parser.parse_args()

# Load dataset
df = pd.read_csv(args.input)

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


# ==========================================
# DAY 8: SIMPLE LINEAR REGRESSION
# ==========================================

import numpy as np

# Select one core predictive feature
feature = selected_features[0]

X = X_final[[feature]].values
y_model = X_final["Churn"].values

# Add intercept column
X_matrix = np.column_stack((np.ones(len(X)), X))

# Closed-form solution:
# w = (X^T X)^-1 X^T y
w = np.linalg.inv(X_matrix.T @ X_matrix) @ X_matrix.T @ y_model

# Continuous predictions
y_pred_continuous = X_matrix @ w

# Apply 0.5 threshold
y_pred = (y_pred_continuous >= 0.5).astype(int)

# ==========================================
# CONFUSION MATRIX
# ==========================================

TP = np.sum((y_model == 1) & (y_pred == 1))
TN = np.sum((y_model == 0) & (y_pred == 0))
FP = np.sum((y_model == 0) & (y_pred == 1))
FN = np.sum((y_model == 1) & (y_pred == 0))

accuracy = (TP + TN) / (TP + TN + FP + FN)

print("\n===== DAY 8: LINEAR REGRESSION RESULTS =====")
print("Selected Feature:", feature)
print("Intercept:", w[0])
print("Weight:", w[1])

print("\nConfusion Matrix:")
print("True Positive (TP):", TP)
print("True Negative (TN):", TN)
print("False Positive (FP):", FP)
print("False Negative (FN):", FN)

print("\nAccuracy:", accuracy)

# Save model evaluation results
os.makedirs("outputs", exist_ok=True)

with open("outputs/ml_model_results.txt", "w") as f:
    f.write("DAY 8 - LINEAR REGRESSION RESULTS\n")
    f.write("----------------------------------\n")
    f.write(f"Selected Feature: {feature}\n")
    f.write(f"Intercept: {w[0]}\n")
    f.write(f"Weight: {w[1]}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(f"True Positive (TP): {TP}\n")
    f.write(f"True Negative (TN): {TN}\n")
    f.write(f"False Positive (FP): {FP}\n")
    f.write(f"False Negative (FN): {FN}\n")
    f.write(f"\nAccuracy: {accuracy}\n")

print("\nML model results saved successfully.")


# ==========================================
# DAY 9: A/B TESTING SIMULATION
# ==========================================

import numpy as np
import math

# Reproducible random assignment
np.random.seed(42)

# Customer data
customers = X_final.copy()

# Randomly split customers into Control and Variant groups
customers["Group"] = np.random.choice(
    ["Control", "Variant"],
    size=len(customers)
)

# Calculate churn and retention rates
control = customers[customers["Group"] == "Control"]
variant = customers[customers["Group"] == "Variant"]

control_churn_rate = control["Churn"].mean()
variant_churn_rate = variant["Churn"].mean()

control_retention_rate = 1 - control_churn_rate
variant_retention_rate = 1 - variant_churn_rate

# ==========================================
# TWO-PROPORTION Z-TEST
# ==========================================

control_churn = control["Churn"].sum()
variant_churn = variant["Churn"].sum()

n_control = len(control)
n_variant = len(variant)

pooled_rate = (
    (control_churn + variant_churn)
    / (n_control + n_variant)
)

standard_error = math.sqrt(
    pooled_rate * (1 - pooled_rate)
    * (1 / n_control + 1 / n_variant)
)

z_score = (
    control_churn_rate - variant_churn_rate
) / standard_error

# Two-tailed p-value
p_value = math.erfc(abs(z_score) / math.sqrt(2))

# ==========================================
# RESULTS
# ==========================================

print("\n===== DAY 9: A/B TESTING RESULTS =====")

print("\nGroup Sizes:")
print("Control:", n_control)
print("Variant:", n_variant)

print("\nChurn Rates:")
print("Control Churn Rate:", control_churn_rate)
print("Variant Churn Rate:", variant_churn_rate)

print("\nRetention Rates:")
print("Control Retention Rate:", control_retention_rate)
print("Variant Retention Rate:", variant_retention_rate)

print("\nStatistical Test:")
print("Z-Score:", z_score)
print("P-Value:", p_value)

if p_value < 0.05:
    print("Result: Statistically significant difference.")
else:
    print("Result: No statistically significant difference.")

# ==========================================
# SAVE A/B TEST RESULTS
# ==========================================

with open("outputs/ab_testing_results.txt", "w") as f:
    f.write("DAY 9 - A/B TESTING RESULTS\n")
    f.write("---------------------------\n")
    f.write(f"Control Group Size: {n_control}\n")
    f.write(f"Variant Group Size: {n_variant}\n\n")

    f.write(f"Control Churn Rate: {control_churn_rate}\n")
    f.write(f"Variant Churn Rate: {variant_churn_rate}\n\n")

    f.write(f"Control Retention Rate: {control_retention_rate}\n")
    f.write(f"Variant Retention Rate: {variant_retention_rate}\n\n")

    f.write(f"Z-Score: {z_score}\n")
    f.write(f"P-Value: {p_value}\n\n")

    if p_value < 0.05:
        f.write("Result: Statistically significant difference.\n")
    else:
        f.write("Result: No statistically significant difference.\n")

print("\nA/B testing results saved successfully.")