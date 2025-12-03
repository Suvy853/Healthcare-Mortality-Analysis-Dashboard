"""
Data Explorer - Examines the actual structure of CDC data
"""

import pandas as pd
import os

PROCESSED_DATA_DIR = "data/processed"

# Load CDC data
cdc_path = os.path.join(PROCESSED_DATA_DIR, "cdc_deaths_clean.csv")
cdc_df = pd.read_csv(cdc_path)

print("=" * 80)
print("CDC DATA STRUCTURE INVESTIGATION")
print("=" * 80)

print(f"\nShape: {cdc_df.shape[0]} rows × {cdc_df.shape[1]} columns")

print(f"\nFirst 20 Column Names:")
for i, col in enumerate(cdc_df.columns[:20], 1):
    print(f"{i}. {col}")

print(f"\nLast 20 Column Names:")
for i, col in enumerate(cdc_df.columns[-20:], len(cdc_df.columns)-19):
    print(f"{i}. {col}")

print(f"\nData Types Summary:")
print(cdc_df.dtypes.value_counts())

print(f"\nFirst Row (first 10 columns):")
print(cdc_df.iloc[0, :10])

print(f"\nColumn containing 'Population':")
pop_cols = [col for col in cdc_df.columns if 'population' in col.lower()]
print(pop_cols)

print(f"\nNumeric columns that look like dates or deaths:")
numeric_cols = cdc_df.select_dtypes(include=['int64', 'float64']).columns
print(f"Found {len(numeric_cols)} numeric columns")
print(f"Sample numeric columns: {list(numeric_cols[:10])}")

print("\n" + "=" * 80)