import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
args = parser.parse_args()

df = pd.read_csv(args.input)
print("First 5 Rows :")
print(df.head())
print("\nShape :")
print(df.shape)
print("\nColumns :")
print(df.columns)
import numpy as np 
tenure = df["Tenure"].to_numpy()
print("\nAverage Tenure :" , np.mean(tenure))