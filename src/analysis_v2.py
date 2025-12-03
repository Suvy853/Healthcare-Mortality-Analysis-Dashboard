"""
Improved Exploratory Data Analysis Module
Correctly parses CDC data by excluding metadata columns
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import logging
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Define data directories
PROCESSED_DATA_DIR = "data/processed"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_cleaned_data():
    """Loads cleaned CDC data."""
    try:
        logger.info("Loading cleaned CDC dataset...")
        
        cdc_path = os.path.join(PROCESSED_DATA_DIR, "cdc_deaths_clean.csv")
        cdc_df = pd.read_csv(cdc_path)
        logger.info(f"CDC data loaded: {cdc_df.shape[0]} rows, {cdc_df.shape[1]} columns")
        
        return cdc_df
    
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def get_date_columns(df):
    """
    Extracts only the date columns (death counts).
    
    CDC data structure:
    - Columns 1-12: Metadata (UID, FIPS, Province_State, Population, Lat, Long_, etc.)
    - Columns 13-end: Date columns with death counts (1/22/20, 1/23/20, etc.)
    
    Returns:
        list: Column names that represent dates
    """
    metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 
                     'Province_State', 'Country_Region', 'Lat', 'Long_', 
                     'Combined_Key', 'Population']
    
    date_cols = [col for col in df.columns if col not in metadata_cols]
    
    logger.info(f"Identified {len(date_cols)} date columns (death count data)")
    logger.info(f"Date range: {date_cols[0]} to {date_cols[-1]}")
    
    return date_cols


def cdc_summary_statistics(df, date_cols):
    """
    Calculates correct summary statistics for CDC data.
    
    Args:
        df: CDC dataframe
        date_cols: List of date column names
        
    Returns:
        dict: Summary statistics
    """
    logger.info("=" * 60)
    logger.info("CDC SUMMARY STATISTICS (CORRECTED)")
    logger.info("=" * 60)
    
    try:
        # Create a dataframe with just death counts
        deaths_df = df[date_cols].copy()
        
        # Calculate statistics
        total_deaths = int(deaths_df.sum().sum())
        avg_deaths_per_county = float(deaths_df.sum(axis=1).mean())
        max_deaths = int(deaths_df.sum(axis=1).max())
        min_deaths = int(deaths_df.sum(axis=1).min())
        num_states = int(df['Province_State'].nunique())
        
        stats = {
            "Total COVID-19 Deaths (2020-Feb 2023)": total_deaths,
            "Number of Counties": len(df),
            "Average Deaths per County": round(avg_deaths_per_county, 2),
            "Max Deaths in Single County": max_deaths,
            "Min Deaths in Single County": min_deaths,
            "States Represented": num_states
        }
        
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        
        return stats
    
    except Exception as e:
        logger.error(f"Error in summary statistics: {e}")
        return {}


def cdc_state_analysis(df, date_cols):
    """
    Analyzes CDC data by state.
    
    Args:
        df: CDC dataframe
        date_cols: List of date column names
        
    Returns:
        pd.Series: Deaths by state
    """
    logger.info("=" * 60)
    logger.info("CDC STATE-LEVEL ANALYSIS (CORRECTED)")
    logger.info("=" * 60)
    
    try:
        deaths_df = df[date_cols].copy()
        
        # Sum deaths across all dates for each state
        state_deaths = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False)
        
        logger.info("Top 15 States by Total COVID-19 Deaths:")
        for i, (state, deaths) in enumerate(state_deaths.head(15).items(), 1):
            deaths_int = int(deaths)
            logger.info(f"{i}. {state}: {deaths_int} deaths")
        
        return state_deaths
    
    except Exception as e:
        logger.error(f"Error in state analysis: {e}")
        return pd.Series()


def cdc_temporal_analysis(df, date_cols):
    """
    Analyzes CDC data over time.
    
    Args:
        df: CDC dataframe
        date_cols: List of date column names
        
    Returns:
        pd.Series: Deaths by date
    """
    logger.info("=" * 60)
    logger.info("CDC TEMPORAL ANALYSIS (CORRECTED)")
    logger.info("=" * 60)
    
    try:
        # Sum deaths across all counties for each date
        daily_deaths = df[date_cols].sum(axis=0)
        
        # Find peak
        peak_date = daily_deaths.idxmax()
        peak_deaths = int(daily_deaths.max())
        peak_index = daily_deaths.values.argmax()
        
        logger.info(f"Peak Death Date: {peak_date} (day {peak_index})")
        logger.info(f"Peak Daily Deaths: {peak_deaths}")
        logger.info(f"Data spans {len(date_cols)} days ({date_cols[0]} to {date_cols[-1]})")
        
        return daily_deaths
    
    except Exception as e:
        logger.error(f"Error in temporal analysis: {e}")
        return pd.Series()


def create_pivot_tables(df, date_cols):
    """
    Creates pivot tables for Excel export.
    
    Args:
        df: CDC dataframe
        date_cols: List of date column names
    """
    logger.info("=" * 60)
    logger.info("CREATING PIVOT TABLES")
    logger.info("=" * 60)
    
    try:
        # Pivot 1: Deaths by State
        state_pivot = pd.DataFrame({
            'State': df['Province_State'],
            'Total Deaths': df[date_cols].sum(axis=1),
            'Counties': 1
        }).groupby('State').agg({'Total Deaths': 'sum', 'Counties': 'count'}).sort_values('Total Deaths', ascending=False)
        
        # Export to Excel
        excel_path = os.path.join(OUTPUTS_DIR, "eda_analysis_corrected.xlsx")
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            state_pivot.to_excel(writer, sheet_name='Deaths by State')
        
        logger.info(f"Exported pivot tables to {excel_path}")
        return state_pivot
    
    except Exception as e:
        logger.warning(f"Could not create Excel file: {e}")
        return None


def create_visualizations(df, date_cols):
    """
    Creates visualizations from CDC data.
    
    Args:
        df: CDC dataframe
        date_cols: List of date column names
    """
    logger.info("=" * 60)
    logger.info("CREATING VISUALIZATIONS")
    logger.info("=" * 60)
    
    try:
        # Visualization 1: Top 15 States
        fig, ax = plt.subplots(figsize=(12, 8))
        state_deaths = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False).head(15)
        state_deaths.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_xlabel('Total COVID-19 Deaths')
        ax.set_ylabel('State')
        ax.set_title('Top 15 States by Total COVID-19 Deaths (Jan 2020 - Feb 2023)')
        plt.tight_layout()
        
        viz1_path = os.path.join(OUTPUTS_DIR, "top_states_corrected.png")
        plt.savefig(viz1_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization: {viz1_path}")
        plt.close()
        
        # Visualization 2: Cumulative deaths over time
        fig, ax = plt.subplots(figsize=(14, 6))
        daily_deaths = df[date_cols].sum(axis=0)
        cumulative_deaths = daily_deaths.cumsum()
        ax.plot(range(len(cumulative_deaths)), cumulative_deaths.values, linewidth=2, color='darkred')
        ax.set_xlabel('Days Since Start (Jan 22, 2020)')
        ax.set_ylabel('Cumulative Deaths')
        ax.set_title('Cumulative COVID-19 Deaths Over Time (US - Corrected)')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        viz2_path = os.path.join(OUTPUTS_DIR, "cumulative_deaths_corrected.png")
        plt.savefig(viz2_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization: {viz2_path}")
        plt.close()
        
        # Visualization 3: Daily deaths (not cumulative)
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(range(len(daily_deaths)), daily_deaths.values, linewidth=1.5, color='orange', alpha=0.7)
        ax.fill_between(range(len(daily_deaths)), daily_deaths.values, alpha=0.3, color='orange')
        ax.set_xlabel('Days Since Start (Jan 22, 2020)')
        ax.set_ylabel('Daily Deaths')
        ax.set_title('Daily COVID-19 Deaths Over Time (US)')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        viz3_path = os.path.join(OUTPUTS_DIR, "daily_deaths.png")
        plt.savefig(viz3_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization: {viz3_path}")
        plt.close()
        
    except Exception as e:
        logger.warning(f"Could not create visualizations: {e}")


def generate_insights(cdc_stats, state_deaths, temporal_deaths):
    """
    Generates text-based insights from analysis.
    
    Args:
        cdc_stats: Summary statistics dictionary
        state_deaths: Deaths by state series
        temporal_deaths: Deaths over time series
    """
    logger.info("=" * 60)
    logger.info("KEY INSIGHTS")
    logger.info("=" * 60)
    
    try:
        if not cdc_stats or not isinstance(state_deaths, pd.Series) or state_deaths.empty:
            logger.info("Insufficient data for insights")
            return
        
        insights = []
        
        # Insight 1: Total impact
        total = cdc_stats.get("Total COVID-19 Deaths (2020-Feb 2023)", 0)
        counties = cdc_stats.get("Number of Counties", 0)
        insights.append(f"Total COVID-19 Deaths (2020-Feb 2023): {total:,} across {counties} US counties")
        
        # Insight 2: State concentration
        if len(state_deaths) >= 3:
            top_3_deaths = state_deaths.head(3).sum()
            pct = (top_3_deaths / total * 100) if total > 0 else 0
            top_3_states = ", ".join(state_deaths.head(3).index)
            insights.append(f"Top 3 states ({top_3_states}) account for {pct:.1f}% of total deaths")
        
        # Insight 3: Regional concentration
        if len(state_deaths) >= 10:
            top_10_deaths = state_deaths.head(10).sum()
            pct = (top_10_deaths / total * 100) if total > 0 else 0
            insights.append(f"Top 10 states account for {pct:.1f}% of total deaths")
        
        # Insight 4: Average impact
        avg = cdc_stats.get("Average Deaths per County", 0)
        insights.append(f"Average deaths per county: {avg:.0f}")
        
        for i, insight in enumerate(insights, 1):
            logger.info(f"{i}. {insight}")
    
    except Exception as e:
        logger.warning(f"Error generating insights: {e}")


def main():
    """Main function to orchestrate EDA process."""
    logger.info("=" * 60)
    logger.info("EXPLORATORY DATA ANALYSIS (CORRECTED VERSION)")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # Load data
        cdc_df = load_cleaned_data()
        
        # Get date columns (death counts only)
        date_cols = get_date_columns(cdc_df)
        
        # CDC Analysis
        cdc_stats = cdc_summary_statistics(cdc_df, date_cols)
        state_deaths = cdc_state_analysis(cdc_df, date_cols)
        temporal_deaths = cdc_temporal_analysis(cdc_df, date_cols)
        
        # Create outputs
        create_pivot_tables(cdc_df, date_cols)
        create_visualizations(cdc_df, date_cols)
        generate_insights(cdc_stats, state_deaths, temporal_deaths)
        
        # Summary
        logger.info("=" * 60)
        logger.info("EXPLORATORY DATA ANALYSIS COMPLETE")
        logger.info("=" * 60)
        logger.info("✓ Summary statistics calculated (CORRECTED)")
        logger.info("✓ State-level analysis completed")
        logger.info("✓ Temporal analysis completed")
        logger.info(f"✓ Outputs saved to {OUTPUTS_DIR}/")
        logger.info("=" * 60)
        
        return {"success": True}
    
    except Exception as e:
        logger.error(f"EDA failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    results = main()