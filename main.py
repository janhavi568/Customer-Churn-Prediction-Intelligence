import argparse
import subprocess
import sys
import os


def run_script(script_path, input_path):
    print(f"\nRunning: {script_path}")

    command = [
        sys.executable,
        script_path,
        "--input",
        input_path
    ]

    subprocess.run(command, check=True)

    print(f"Completed: {script_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Customer Churn Intelligence Pipeline"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input dataset"
    )

    args = parser.parse_args()

    input_path = args.input

    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    scripts = [
        "src/01_etl_sql.py",
        "src/02_database_merge.py",
        "src/03_eda_profiling.py",
        "src/04_ml_modeling.py"
    ]

    print("\n====================================")
    print("CUSTOMER CHURN INTELLIGENCE PIPELINE")
    print("====================================")

    for script in scripts:
        run_script(script, input_path)

    print("\n====================================")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("====================================")


if __name__ == "__main__":
    main()