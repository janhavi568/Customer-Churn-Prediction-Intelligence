import pandas as pd
from ydata_profiling import ProfileReport


def generate_profile():
    df = pd.read_csv("data/E Commerce Dataset.csv")

    profile = ProfileReport(
        df,
        title="E-Commerce Churn Profile Report",
        explorative=True
    )

    profile.to_file("outputs/churn_profile_report.html")


if __name__ == "__main__":
    generate_profile()