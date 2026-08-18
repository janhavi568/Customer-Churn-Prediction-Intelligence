import pandas as pd
import argparse
from ydata_profiling import ProfileReport


def generate_profile(input_path):
    df = pd.read_csv(input_path)

    profile = ProfileReport(
        df,
        title="E-Commerce Churn Profile Report",
        explorative=True
    )

    profile.to_file("outputs/churn_profile_report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    generate_profile(args.input)