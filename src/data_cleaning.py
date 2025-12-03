"""
Data Cleaning Module for Healthcare Mortality Analysis Dashboard
Cleans and prepares raw CDC and WHO COVID-19 datasets for analysis
"""

import pandas as pd
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define data directories
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)


def load_raw_data():
    """
    Loads raw CDC and WHO CSV files with robust parsing.
    
    The WHO data file may have inconsistent column formatting,
    so we use on_bad_lines='skip' to handle it gracefully.
    
    Returns:
        tuple: (cdc_df, who_df) - Two pandas dataframes
    """
    try:
        logger.info("Loading raw datasets...")
        
        # Load CDC data
        cdc_path = os.path.join(RAW_DATA_DIR, "cdc_deaths.csv")
        cdc_df = pd.read_csv(cdc_path)
        logger.info(f"CDC data loaded: {cdc_df.shape[0]} rows, {cdc_df.shape[1]} columns")
        
        # Load WHO data with robust parsing (skip bad lines)
        who_path = os.path.join(RAW_DATA_DIR, "who_covid_data.csv")
        who_df = pd.read_csv(
            who_path,
            encoding='utf-8',
            on_bad_lines='skip',  # Skip rows with inconsistent columns
            engine='python',  # Use python engine (more forgiving)
            sep=','
        )
        logger.info(f"WHO data loaded: {who_df.shape[0]} rows, {who_df.shape[1]} columns")
        
        return cdc_df, who_df
    
    except FileNotFoundError as e:
        logger.error(f"Raw data file not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading raw data: {e}")
        raise


def examine_cdc_data(df):
    """
    Examines CDC data structure and displays info.
    
    Args:
        df: CDC dataframe
    """
    logger.info("=" * 60)
    logger.info("CDC DATA EXAMINATION")
    logger.info("=" * 60)
    
    logger.info(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"Columns: {list(df.columns[:10])}...")  # Show first 10 columns
    logger.info(f"Data types:\n{df.dtypes.value_counts()}")
    logger.info(f"Missing values: {df.isnull().sum().sum()} total")
    logger.info(f"First row preview:\n{df.iloc[0, :5]}")


def examine_who_data(df):
    """
    Examines WHO data structure and displays info.
    
    Args:
        df: WHO dataframe
    """
    logger.info("=" * 60)
    logger.info("WHO DATA EXAMINATION")
    logger.info("=" * 60)
    
    logger.info(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Data types:\n{df.dtypes}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")
    logger.info(f"First row:\n{df.iloc[0]}")


def clean_cdc_data(df):
    """
    Cleans CDC COVID-19 death counts data.
    
    Steps:
    1. Remove duplicate rows
    2. Handle missing values
    3. Ensure FIPS column is proper type
    4. Reset index
    
    The CDC data has county-level death counts across many date columns.
    Each column after the first few represents a date.
    
    Args:
        df: Raw CDC dataframe
        
    Returns:
        pd.DataFrame: Cleaned CDC dataframe
    """
    logger.info("Starting CDC data cleaning...")
    
    # Step 1: Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    logger.info(f"Duplicates removed: {duplicates_removed}")
    
    # Step 2: Handle missing values
    missing_before = df.isnull().sum().sum()
    
    # Fill missing numeric columns with 0 (no deaths recorded = 0 deaths)
    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    # Drop rows where critical info is missing (location identifier)
    if 'UID' in df.columns:
        df = df.dropna(subset=['UID'])
        logger.info("Dropped rows with missing UID")
    
    missing_after = df.isnull().sum().sum()
    logger.info(f"Missing values - Before: {missing_before}, After: {missing_after}")
    
    # Step 3: Data type optimization
    # Convert FIPS to integer if it exists
    if 'FIPS' in df.columns:
        df['FIPS'] = pd.to_numeric(df['FIPS'], errors='coerce').fillna(0).astype('int64')
        logger.info("Converted FIPS to integer type")
    
    # Step 4: Reset index
    df = df.reset_index(drop=True)
    
    logger.info(f"CDC cleaning complete: {len(df)} rows remaining")
    return df


def clean_who_data(df):
    """
    Cleans WHO COVID-19 global data.
    
    Steps:
    1. Remove duplicate rows
    2. Convert date column to datetime
    3. Handle missing values
    4. Filter to date range (2020-2024)
    5. Ensure numeric columns are proper types
    6. Reset index
    
    The WHO data contains global COVID-19 cases and deaths by country and date.
    
    Args:
        df: Raw WHO dataframe
        
    Returns:
        pd.DataFrame: Cleaned WHO dataframe
    """
    logger.info("Starting WHO data cleaning...")
    
    # Step 1: Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    logger.info(f"Duplicates removed: {duplicates_removed}")
    
    # Step 2: Convert date column to datetime
    # WHO data typically has a 'Date_reported' or similar column
    date_columns = [col for col in df.columns if 'date' in col.lower() or 'Date' in col]
    
    if date_columns:
        date_col = date_columns[0]
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            logger.info(f"Converted {date_col} to datetime format")
        except Exception as e:
            logger.warning(f"Could not convert date column: {e}")
    
    # Step 3: Handle missing values
    missing_before = df.isnull().sum().sum()
    
    # Fill missing numeric columns with 0
    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    # Drop rows with missing country/region info
    country_columns = [col for col in df.columns if 'country' in col.lower() or 'Country' in col]
    if country_columns:
        df = df.dropna(subset=[country_columns[0]])
        logger.info(f"Dropped rows with missing {country_columns[0]}")
    
    missing_after = df.isnull().sum().sum()
    logger.info(f"Missing values - Before: {missing_before}, After: {missing_after}")
    
    # Step 4: Filter to date range (2020-2024)
    if date_columns:
        date_col = date_columns[0]
        start_date = pd.to_datetime('2020-01-01')
        end_date = pd.to_datetime('2024-12-31')
        
        rows_before_filter = len(df)
        df = df[(df[date_col] >= start_date) & (df[date_col] <= end_date)]
        rows_after_filter = len(df)
        
        logger.info(f"Filtered to date range 2020-2024: {rows_before_filter} → {rows_after_filter} rows")
    
    # Step 5: Ensure numeric columns are proper type
    numeric_cols = [col for col in df.columns if 'death' in col.lower() or 'case' in col.lower()]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype('int64')
    
    if numeric_cols:
        logger.info(f"Converted {len(numeric_cols)} numeric columns to integer type")
    
    # Step 6: Reset index
    df = df.reset_index(drop=True)
    
    logger.info(f"WHO cleaning complete: {len(df)} rows remaining")
    return df


def save_cleaned_data(cdc_df, who_df):
    """
    Saves cleaned dataframes to CSV files in data/processed/ directory.
    
    Args:
        cdc_df: Cleaned CDC dataframe
        who_df: Cleaned WHO dataframe
        
    Returns:
        tuple: (cdc_output_path, who_output_path)
    """
    try:
        # Save CDC cleaned data
        cdc_output_path = os.path.join(PROCESSED_DATA_DIR, "cdc_deaths_clean.csv")
        cdc_df.to_csv(cdc_output_path, index=False)
        logger.info(f"Cleaned CDC data saved: {cdc_output_path}")
        
        # Save WHO cleaned data
        who_output_path = os.path.join(PROCESSED_DATA_DIR, "who_covid_clean.csv")
        who_df.to_csv(who_output_path, index=False)
        logger.info(f"Cleaned WHO data saved: {who_output_path}")
        
        return cdc_output_path, who_output_path
    
    except Exception as e:
        logger.error(f"Error saving cleaned data: {e}")
        raise


def main():
    """
    Main function to orchestrate the entire data cleaning process.
    
    Flow:
    1. Load raw data from data/raw/
    2. Examine raw data structure
    3. Clean CDC data
    4. Clean WHO data
    5. Save cleaned data to data/processed/
    6. Print summary
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA CLEANING PROCESS")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # Load raw data
        cdc_df, who_df = load_raw_data()
        
        # Examine raw data
        examine_cdc_data(cdc_df)
        examine_who_data(who_df)
        
        # Clean data
        cdc_clean = clean_cdc_data(cdc_df)
        who_clean = clean_who_data(who_df)
        
        # Save cleaned data
        cdc_path, who_path = save_cleaned_data(cdc_clean, who_clean)
        
        # Summary
        logger.info("=" * 60)
        logger.info("DATA CLEANING COMPLETE")
        logger.info("=" * 60)
        logger.info(f"✓ CDC: {len(cdc_clean)} rows saved to {cdc_path}")
        logger.info(f"✓ WHO: {len(who_clean)} rows saved to {who_path}")
        logger.info("=" * 60)
        
        return {
            "success": True,
            "cdc": {"rows": len(cdc_clean), "path": cdc_path},
            "who": {"rows": len(who_clean), "path": who_path}
        }
    
    except Exception as e:
        logger.error(f"Data cleaning failed: {e}")
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    results = main()