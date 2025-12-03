"""
Exploratory Data Analysis Module for Healthcare Mortality Analysis Dashboard
Analyzes cleaned CDC and WHO COVID-19 datasets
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
    """
    Loads cleaned CDC and WHO data.
    
    Returns:
        tuple: (cdc_df, who_df)
    """
    try:
        logger.info("Loading cleaned datasets...")
        
        cdc_path = os.path.join(PROCESSED_DATA_DIR, "cdc_deaths_clean.csv")
        cdc_df = pd.read_csv(cdc_path)
        logger.info(f"CDC data loaded: {cdc_df.shape[0]} rows, {cdc_df.shape[1]} columns")
        
        who_path = os.path.join(PROCESSED_DATA_DIR, "who_covid_clean.csv")
        who_df = pd.read_csv(who_path)
        logger.info(f"WHO data loaded: {who_df.shape[0]} rows, {who_df.shape[1]} columns")
        
        return cdc_df, who_df
    
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def cdc_summary_statistics(df):
    """
    Calculates summary statistics for CDC data.
    
    Args:
        df: CDC dataframe
        
    Returns:
        dict: Summary statistics
    """
    logger.info("=" * 60)
    logger.info("CDC SUMMARY STATISTICS")
    logger.info("=" * 60)
    
    try:
        # Identify metadata vs death count columns
        metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 'Province_State', 'Country_Region', 'Lat', 'Long_']
        
        # Get only numeric columns that are not in metadata
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        death_cols = [col for col in numeric_cols if col not in metadata_cols]
        
        if not death_cols:
            logger.warning("No death count columns found")
            return {}
        
        # Create a dataframe with just death counts
        deaths_df = df[death_cols].copy()
        
        # Calculate statistics - convert to Python int/float to avoid numpy type issues
        total_deaths = int(deaths_df.sum().sum())
        avg_deaths_per_county = float(deaths_df.sum(axis=1).mean())
        max_deaths = int(deaths_df.sum(axis=1).max())
        min_deaths = int(deaths_df.sum(axis=1).min())
        num_states = int(df['Province_State'].nunique())
        
        stats = {
            "Total Deaths (2020-2024)": total_deaths,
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


def cdc_state_analysis(df):
    """
    Analyzes CDC data by state.
    
    Args:
        df: CDC dataframe
        
    Returns:
        pd.DataFrame: Deaths by state
    """
    logger.info("=" * 60)
    logger.info("CDC STATE-LEVEL ANALYSIS")
    logger.info("=" * 60)
    
    try:
        metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 'Province_State', 'Country_Region', 'Lat', 'Long_']
        
        # Get numeric columns for death counts
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        death_cols = [col for col in numeric_cols if col not in metadata_cols]
        
        if not death_cols:
            logger.warning("No death count columns found")
            return pd.Series()
        
        # Sum deaths across all dates for each state
        state_deaths = df.groupby('Province_State')[death_cols].sum().sum(axis=1).sort_values(ascending=False)
        
        logger.info("Top 10 States by Total COVID-19 Deaths:")
        for i, (state, deaths) in enumerate(state_deaths.head(10).items(), 1):
            deaths_int = int(deaths)
            logger.info(f"{i}. {state}: {deaths_int} deaths")
        
        return state_deaths
    
    except Exception as e:
        logger.error(f"Error in state analysis: {e}")
        return pd.Series()


def cdc_temporal_analysis(df):
    """
    Analyzes CDC data over time.
    
    Args:
        df: CDC dataframe
        
    Returns:
        pd.DataFrame: Deaths by date
    """
    logger.info("=" * 60)
    logger.info("CDC TEMPORAL ANALYSIS")
    logger.info("=" * 60)
    
    try:
        metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 'Province_State', 'Country_Region', 'Lat', 'Long_']
        
        # Get numeric columns for death counts
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        death_cols = [col for col in numeric_cols if col not in metadata_cols]
        
        if not death_cols:
            logger.warning("No death count columns found")
            return pd.Series()
        
        # Sum deaths across all counties for each date
        daily_deaths = df[death_cols].sum(axis=0).sort_index()
        
        # Find peak
        peak_date = daily_deaths.idxmax()
        peak_deaths = int(daily_deaths.max())
        
        logger.info(f"Peak Death Date: {peak_date}")
        logger.info(f"Peak Daily Deaths: {peak_deaths}")
        logger.info(f"Data spans {len(death_cols)} time periods")
        
        return daily_deaths
    
    except Exception as e:
        logger.error(f"Error in temporal analysis: {e}")
        return pd.Series()


def who_summary_statistics(df):
    """
    Calculates summary statistics for WHO data.
    
    Args:
        df: WHO dataframe
        
    Returns:
        dict: Summary statistics
    """
    logger.info("=" * 60)
    logger.info("WHO SUMMARY STATISTICS")
    logger.info("=" * 60)
    
    try:
        stats = {
            "Total Rows": len(df),
            "Total Columns": len(df.columns),
            "Columns": str(list(df.columns))
        }
        
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        
        return stats
    
    except Exception as e:
        logger.error(f"Error in WHO statistics: {e}")
        return {}


def create_pivot_tables(cdc_df):
    """
    Creates pivot tables for Excel export.
    
    Args:
        cdc_df: CDC dataframe
    """
    logger.info("=" * 60)
    logger.info("CREATING PIVOT TABLES")
    logger.info("=" * 60)
    
    try:
        metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 'Province_State', 'Country_Region', 'Lat', 'Long_']
        
        # Get numeric columns
        numeric_cols = cdc_df.select_dtypes(include=[np.number]).columns
        death_cols = [col for col in numeric_cols if col not in metadata_cols]
        
        if not death_cols:
            logger.warning("No death columns for pivot table")
            return None
        
        # Create pivot: Deaths by State
        state_pivot = pd.DataFrame({
            'State': cdc_df['Province_State'],
            'Total Deaths': cdc_df[death_cols].sum(axis=1),
            'Counties': 1
        }).groupby('State').agg({'Total Deaths': 'sum', 'Counties': 'count'}).sort_values('Total Deaths', ascending=False)
        
        # Export to Excel
        excel_path = os.path.join(OUTPUTS_DIR, "eda_analysis.xlsx")
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            state_pivot.to_excel(writer, sheet_name='Deaths by State')
        
        logger.info(f"Exported pivot tables to {excel_path}")
        return state_pivot
    
    except Exception as e:
        logger.warning(f"Could not create Excel file: {e}")
        return None


def create_visualizations(cdc_df):
    """
    Creates visualizations from CDC data.
    
    Args:
        cdc_df: CDC dataframe
    """
    logger.info("=" * 60)
    logger.info("CREATING VISUALIZATIONS")
    logger.info("=" * 60)
    
    try:
        metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 'Province_State', 'Country_Region', 'Lat', 'Long_']
        
        # Get numeric columns
        numeric_cols = cdc_df.select_dtypes(include=[np.number]).columns
        death_cols = [col for col in numeric_cols if col not in metadata_cols]
        
        if not death_cols:
            logger.warning("No death columns for visualization")
            return
        
        # Visualization 1: Top 15 States by Death Count
        fig, ax = plt.subplots(figsize=(12, 8))
        state_deaths = cdc_df.groupby('Province_State')[death_cols].sum().sum(axis=1).sort_values(ascending=False).head(15)
        state_deaths.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_xlabel('Total COVID-19 Deaths')
        ax.set_ylabel('State')
        ax.set_title('Top 15 States by Total COVID-19 Deaths (2020-2024)')
        plt.tight_layout()
        
        viz1_path = os.path.join(OUTPUTS_DIR, "top_states.png")
        plt.savefig(viz1_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization: {viz1_path}")
        plt.close()
        
        # Visualization 2: Cumulative deaths over time
        fig, ax = plt.subplots(figsize=(14, 6))
        daily_deaths = cdc_df[death_cols].sum(axis=0)
        cumulative_deaths = daily_deaths.cumsum()
        ax.plot(range(len(cumulative_deaths)), cumulative_deaths.values, linewidth=2, color='darkred')
        ax.set_xlabel('Time Period')
        ax.set_ylabel('Cumulative Deaths')
        ax.set_title('Cumulative COVID-19 Deaths Over Time (US)')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        viz2_path = os.path.join(OUTPUTS_DIR, "cumulative_deaths.png")
        plt.savefig(viz2_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization: {viz2_path}")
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
        total = cdc_stats.get("Total Deaths (2020-2024)", 0)
        counties = cdc_stats.get("Number of Counties", 0)
        insights.append(f"Total COVID-19 Deaths (2020-2024): {total:,} across {counties} US counties")
        
        # Insight 2: State concentration
        if len(state_deaths) >= 3:
            top_3_deaths = state_deaths.head(3).sum()
            pct = (top_3_deaths / total * 100) if total > 0 else 0
            top_3_states = ", ".join(state_deaths.head(3).index)
            insights.append(f"Top 3 states ({top_3_states}) account for {pct:.1f}% of total deaths")
        
        # Insight 3: Average impact
        avg = cdc_stats.get("Average Deaths per County", 0)
        insights.append(f"Average deaths per county: {avg:.0f}")
        
        for i, insight in enumerate(insights, 1):
            logger.info(f"{i}. {insight}")
    
    except Exception as e:
        logger.warning(f"Error generating insights: {e}")


def main():
    """
    Main function to orchestrate EDA process.
    """
    logger.info("=" * 60)
    logger.info("STARTING EXPLORATORY DATA ANALYSIS")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # Load data
        cdc_df, who_df = load_cleaned_data()
        
        # CDC Analysis
        cdc_stats = cdc_summary_statistics(cdc_df)
        state_deaths = cdc_state_analysis(cdc_df)
        temporal_deaths = cdc_temporal_analysis(cdc_df)
        
        # WHO Analysis
        who_stats = who_summary_statistics(who_df)
        
        # Create pivot tables (Excel export)
        create_pivot_tables(cdc_df)
        
        # Create visualizations
        create_visualizations(cdc_df)
        
        # Generate insights
        generate_insights(cdc_stats, state_deaths, temporal_deaths)
        
        # Summary
        logger.info("=" * 60)
        logger.info("EXPLORATORY DATA ANALYSIS COMPLETE")
        logger.info("=" * 60)
        logger.info("✓ Summary statistics calculated")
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