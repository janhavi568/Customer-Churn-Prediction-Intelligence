import pandas as pd
import plotly.graph_objects as go
import os

# Load dataset
df = pd.read_csv("E Commerce Dataset.csv")

# Create tenure cohorts
def tenure_cohort(tenure):
    if pd.isna(tenure):
        return "Unknown"
    elif tenure <= 3:
        return "0-3 Months"
    elif tenure <= 6:
        return "4-6 Months"
    elif tenure <= 12:
        return "7-12 Months"
    else:
        return "12+ Months"


df["TenureCohort"] = df["Tenure"].apply(tenure_cohort)

# Cohort analysis
cohort_summary = (
    df.groupby("TenureCohort")
    .agg(
        CustomerCount=("CustomerID", "count"),
        ChurnRate=("Churn", "mean"),
        AvgOrderCount=("OrderCount", "mean"),
        AvgDaysSinceLastOrder=("DaySinceLastOrder", "mean"),
        AvgSatisfaction=("SatisfactionScore", "mean")
    )
    .reset_index()
)

# Convert churn rate to percentage
cohort_summary["ChurnRate"] = cohort_summary["ChurnRate"] * 100

# Retention rate
cohort_summary["RetentionRate"] = 100 - cohort_summary["ChurnRate"]

# Create outputs folder if it does not exist
os.makedirs("outputs", exist_ok=True)

# Save cohort summary
cohort_summary.to_csv(
    "outputs/cohort_summary.csv",
    index=False
)

# Create interactive Plotly retention chart
fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=cohort_summary["TenureCohort"],
        y=cohort_summary["RetentionRate"],
        name="Retention Rate"
    )
)

fig.update_layout(
    title="Customer Cohort Retention Analysis",
    xaxis_title="Tenure Cohort",
    yaxis_title="Retention Rate (%)",
    yaxis=dict(range=[0, 100]),
    template="plotly_white"
)

# Save interactive HTML dashboard
fig.write_html("outputs/cohort_retention.html")

# Display results
print("\n========== COHORT ANALYSIS ==========")
print(cohort_summary)

print("\nCohort retention dashboard saved successfully.")