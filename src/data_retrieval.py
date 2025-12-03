"""
Data Retrieval Module for Healthcare Mortality Analysis Dashboard
Downloads COVID-19 Death Counts and WHO COVID-19 data
Updated with working endpoints, robust parsing, and proper error handling
"""

import requests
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
os.makedirs(RAW_DATA_DIR, exist_ok=True)


def download_cdc_data():
    """
    Downloads COVID-19 Death Counts for US counties.
    
    Using Johns Hopkins University dataset which is reliable and well-maintained.
    This dataset contains death counts by county and date from 2020-2024.
    Source: Johns Hopkins CSSE COVID-19 Data
    
    Returns:
        dict: Status with 'success' (bool), 'rows' (int), 'file_path' (str), and 'message' (str)
    """
    try:
        logger.info("Starting CDC data download...")
        
        # Using Johns Hopkins University dataset (reliable, well-maintained)
        cdc_url = "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_deaths_US.csv"
        
        # Make the request
        response = requests.get(cdc_url, timeout=30)
        response.raise_for_status()
        
        # Save to file
        file_path = os.path.join(RAW_DATA_DIR, "cdc_deaths.csv")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        # Verify the data by reading it back
        df = pd.read_csv(file_path)
        row_count = len(df)
        
        logger.info(f"CDC data downloaded successfully: {row_count} rows")
        
        return {
            "success": True,
            "rows": row_count,
            "file_path": file_path,
            "message": f"CDC data downloaded: {row_count} rows saved to {file_path}"
        }
    
    except requests.exceptions.Timeout:
        error_msg = "CDC download timed out. Server took too long to respond."
        logger.error(error_msg)
        return {"success": False, "message": error_msg}
    
    except requests.exceptions.ConnectionError:
        error_msg = "CDC download failed: Network connection error. Check your internet."
        logger.error(error_msg)
        return {"success": False, "message": error_msg}
    
    except Exception as e:
        error_msg = f"CDC download failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "message": error_msg}


def download_who_data():
    """
    Downloads WHO COVID-19 Global Data.
    
    This dataset contains global COVID-19 cases and deaths by country and date.
    Source: WHO COVID-19 Data
    
    Note: Uses robust parsing with 'on_bad_lines=skip' to handle inconsistent formatting.
    
    Returns:
        dict: Status with 'success' (bool), 'rows' (int), 'file_path' (str), and 'message' (str)
    """
    try:
        logger.info("Starting WHO data download...")
        
        # WHO data endpoint
        who_url = "https://covid19.who.int/WHO-COVID-19-global-data.csv"
        
        # Make the request
        response = requests.get(who_url, timeout=30)
        response.raise_for_status()
        
        # Save raw file first
        file_path = os.path.join(RAW_DATA_DIR, "who_covid_data.csv")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        # Read with robust parameters to handle inconsistent formatting
        df = pd.read_csv(
            file_path,
            encoding='utf-8',
            on_bad_lines='skip',  # Skip rows with inconsistent columns
            engine='python',  # Use python engine (more forgiving than C)
            sep=','
        )
        
        row_count = len(df)
        logger.info(f"WHO data downloaded successfully: {row_count} rows")
        
        return {
            "success": True,
            "rows": row_count,
            "file_path": file_path,
            "message": f"WHO data downloaded: {row_count} rows saved to {file_path}"
        }
    
    except requests.exceptions.Timeout:
        error_msg = "WHO download timed out. Server took too long to respond."
        logger.error(error_msg)
        return {"success": False, "message": error_msg}
    
    except requests.exceptions.ConnectionError:
        error_msg = "WHO download failed: Network connection error. Check your internet."
        logger.error(error_msg)
        return {"success": False, "message": error_msg}
    
    except Exception as e:
        error_msg = f"WHO download failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "message": error_msg}


def main():
    """
    Main function to orchestrate data downloads.
    
    Calls both CDC and WHO download functions, logs results, and creates a summary.
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA RETRIEVAL PROCESS")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    # Download CDC data
    cdc_result = download_cdc_data()
    logger.info(cdc_result["message"])
    
    # Download WHO data
    who_result = download_who_data()
    logger.info(who_result["message"])
    
    # Summary
    logger.info("=" * 60)
    logger.info("DATA RETRIEVAL COMPLETE")
    logger.info("=" * 60)
    
    if cdc_result["success"] and who_result["success"]:
        logger.info("✓ All datasets downloaded successfully!")
        logger.info(f"  - CDC: {cdc_result['rows']} rows")
        logger.info(f"  - WHO: {who_result['rows']} rows")
    else:
        logger.warning("⚠ Some downloads failed. Check messages above.")
    
    return {
        "cdc": cdc_result,
        "who": who_result
    }


if __name__ == "__main__":
    results = main()