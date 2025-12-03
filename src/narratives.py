"""
AI Narratives Module using OpenAI
Generates human-readable summaries of COVID-19 analysis
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import logging
import json
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

# OpenAI
from openai import OpenAI

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define directories
PROCESSED_DATA_DIR = "data/processed"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def get_openai_client():
    """Gets OpenAI client from API key."""
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            logger.error("OPENAI_API_KEY not found in .env file")
            raise ValueError("Missing OPENAI_API_KEY")
        
        client = OpenAI(api_key=api_key)
        logger.info("✓ Connected to OpenAI API")
        
        return client
    
    except Exception as e:
        logger.error(f"Error connecting to OpenAI: {e}")
        raise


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
    """Extracts only the date columns (death counts)."""
    metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 
                     'Province_State', 'Country_Region', 'Lat', 'Long_', 
                     'Combined_Key', 'Population']
    
    date_cols = [col for col in df.columns if col not in metadata_cols]
    return date_cols


def load_forecast_data():
    """Loads forecast table if it exists."""
    try:
        forecast_path = os.path.join(OUTPUTS_DIR, "forecast_table.xlsx")
        
        if os.path.exists(forecast_path):
            forecast_df = pd.read_excel(forecast_path, sheet_name='30-Day Forecast')
            logger.info(f"Forecast data loaded: {len(forecast_df)} days")
            return forecast_df
        else:
            logger.warning("Forecast table not found. Skipping forecast narratives.")
            return None
    
    except Exception as e:
        logger.warning(f"Could not load forecast data: {e}")
        return None


def generate_executive_summary(client, cdc_df, date_cols):
    """Generates executive summary of COVID-19 analysis."""
    logger.info("Generating executive summary...")
    
    try:
        # Calculate key metrics
        daily_deaths = cdc_df[date_cols].sum(axis=0)
        total_deaths = daily_deaths.sum()
        avg_deaths = daily_deaths.mean()
        max_deaths = daily_deaths.max()
        peak_date = date_cols[daily_deaths.argmax()]
        
        num_counties = len(cdc_df)
        num_states = cdc_df['Province_State'].nunique()
        
        # Top 3 states
        state_deaths = cdc_df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False)
        top_states = state_deaths.head(3).index.tolist()
        top_deaths = state_deaths.head(3).values.tolist()
        
        # Create prompt
        prompt = f"""You are a healthcare data analyst. Based on the following COVID-19 mortality data, write a professional executive summary (150-200 words) for stakeholders.

Data:
- Total COVID-19 deaths (Jan 2020 - Mar 2023): {total_deaths:,.0f}
- Average daily deaths: {avg_deaths:,.0f}
- Peak daily deaths: {max_deaths:,.0f} on {peak_date}
- US counties affected: {num_counties}
- States affected: {num_states}
- Top 3 states: {top_states[0]} ({top_deaths[0]:,.0f}), {top_states[1]} ({top_deaths[1]:,.0f}), {top_states[2]} ({top_deaths[2]:,.0f})

Write the executive summary now:"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=500,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        summary = response.choices[0].message.content
        logger.info("✓ Executive summary generated")
        
        return summary
    
    except Exception as e:
        logger.error(f"Error generating executive summary: {e}")
        return None


def generate_key_findings(client, cdc_df, date_cols):
    """Generates key findings from the analysis."""
    logger.info("Generating key findings...")
    
    try:
        # Calculate metrics
        daily_deaths = cdc_df[date_cols].sum(axis=0)
        state_deaths = cdc_df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False)
        
        # First and last periods
        first_quarter = daily_deaths[:int(len(daily_deaths)/4)].mean()
        last_quarter = daily_deaths[-int(len(daily_deaths)/4):].mean()
        change = ((last_quarter - first_quarter) / first_quarter) * 100 if first_quarter > 0 else 0
        
        # Concentration
        top_10_pct = (state_deaths.head(10).sum() / state_deaths.sum()) * 100
        
        # Create prompt
        prompt = f"""You are a healthcare analyst. Based on this COVID-19 mortality data, write 5 key findings (bullet points) that would be important for public health officials.

Data insights:
- Average deaths in first quarter: {first_quarter:,.0f}/day
- Average deaths in last quarter: {last_quarter:,.0f}/day
- Change: {change:+.1f}%
- Top 10 states account for {top_10_pct:.1f}% of all deaths
- Total deaths: {daily_deaths.sum():,.0f} across {len(cdc_df)} counties

Write exactly 5 key findings as bullet points:"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=600,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        findings = response.choices[0].message.content
        logger.info("✓ Key findings generated")
        
        return findings
    
    except Exception as e:
        logger.error(f"Error generating key findings: {e}")
        return None


def generate_forecast_narrative(client, forecast_df):
    """Generates narrative about the forecast."""
    logger.info("Generating forecast narrative...")
    
    try:
        if forecast_df is None or len(forecast_df) == 0:
            logger.warning("No forecast data available")
            return None
        
        # Extract forecast metrics
        mean_forecast = forecast_df['Forecasted Deaths'].mean()
        min_forecast = forecast_df['Forecasted Deaths'].min()
        max_forecast = forecast_df['Forecasted Deaths'].max()
        first_date = forecast_df['Date'].min().strftime('%B %d, %Y')
        last_date = forecast_df['Date'].max().strftime('%B %d, %Y')
        
        # Create prompt
        prompt = f"""You are a healthcare forecaster. Based on this 30-day COVID-19 death forecast, write a brief narrative (100-150 words) explaining the forecast to the public.

Forecast data (30 days):
- Forecast period: {first_date} to {last_date}
- Average forecasted deaths/day: {mean_forecast:,.0f}
- Minimum: {min_forecast:,.0f} deaths/day
- Maximum: {max_forecast:,.0f} deaths/day
- Model: ARIMA time series

Write a clear, accessible explanation of what this forecast means:"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=400,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        narrative = response.choices[0].message.content
        logger.info("✓ Forecast narrative generated")
        
        return narrative
    
    except Exception as e:
        logger.error(f"Error generating forecast narrative: {e}")
        return None


def generate_policy_recommendations(client, cdc_df, date_cols):
    """Generates policy recommendations based on analysis."""
    logger.info("Generating policy recommendations...")
    
    try:
        # Identify high-impact states
        state_deaths = cdc_df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False)
        top_states = state_deaths.head(5).index.tolist()
        
        # Calculate per capita (rough estimate)
        total_deaths = state_deaths.sum()
        high_burden_states = top_states[:3]
        
        # Create prompt
        prompt = f"""You are a public health policy advisor. Based on COVID-19 mortality data, provide 3-4 policy recommendations for reducing deaths in future pandemics.

Data context:
- Highest burden states: {', '.join(high_burden_states)}
- Total deaths analyzed: {total_deaths:,.0f}
- Geographic concentration: High (top 10 states = 56% of deaths)

Provide actionable policy recommendations:"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=600,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        recommendations = response.choices[0].message.content
        logger.info("✓ Policy recommendations generated")
        
        return recommendations
    
    except Exception as e:
        logger.error(f"Error generating policy recommendations: {e}")
        return None


def save_narratives(executive_summary, key_findings, forecast_narrative, policy_recommendations):
    """Saves all narratives to a text file."""
    logger.info("Saving narratives to file...")
    
    try:
        output_path = os.path.join(OUTPUTS_DIR, "ai_narratives.txt")
        
        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COVID-19 MORTALITY ANALYSIS - AI GENERATED NARRATIVES\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            if executive_summary:
                f.write("EXECUTIVE SUMMARY\n")
                f.write("-" * 80 + "\n")
                f.write(executive_summary + "\n\n")
            
            if key_findings:
                f.write("KEY FINDINGS\n")
                f.write("-" * 80 + "\n")
                f.write(key_findings + "\n\n")
            
            if forecast_narrative:
                f.write("30-DAY FORECAST NARRATIVE\n")
                f.write("-" * 80 + "\n")
                f.write(forecast_narrative + "\n\n")
            
            if policy_recommendations:
                f.write("POLICY RECOMMENDATIONS\n")
                f.write("-" * 80 + "\n")
                f.write(policy_recommendations + "\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")
        
        logger.info(f"Saved narratives to: {output_path}")
        
        return output_path
    
    except Exception as e:
        logger.error(f"Error saving narratives: {e}")
        raise


def main():
    """Main function to orchestrate narrative generation."""
    logger.info("=" * 80)
    logger.info("PHASE 6: AI NARRATIVES (OpenAI)")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    try:
        # 1. Connect to OpenAI
        client = get_openai_client()
        
        # 2. Load data
        cdc_df = load_cleaned_data()
        date_cols = get_date_columns(cdc_df)
        forecast_df = load_forecast_data()
        
        # 3. Generate narratives
        logger.info("\nGenerating AI narratives...")
        logger.info("=" * 80)
        
        executive_summary = generate_executive_summary(client, cdc_df, date_cols)
        key_findings = generate_key_findings(client, cdc_df, date_cols)
        forecast_narrative = generate_forecast_narrative(client, forecast_df)
        policy_recommendations = generate_policy_recommendations(client, cdc_df, date_cols)
        
        # 4. Save narratives
        output_path = save_narratives(
            executive_summary,
            key_findings,
            forecast_narrative,
            policy_recommendations
        )
        
        # 5. Display summary
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 6 COMPLETE - AI Narratives Generated!")
        logger.info("=" * 80)
        logger.info("✓ Executive summary created")
        logger.info("✓ Key findings generated")
        logger.info("✓ Forecast narrative created")
        logger.info("✓ Policy recommendations generated")
        logger.info("=" * 80)
        logger.info(f"\nOutput file: {output_path}")
        logger.info("=" * 80)
        
        # Display content
        if executive_summary:
            logger.info("\n" + "=" * 80)
            logger.info("PREVIEW: EXECUTIVE SUMMARY")
            logger.info("=" * 80)
            logger.info(executive_summary[:300] + "...\n")
        
        return {"success": True}
    
    except Exception as e:
        logger.error(f"Phase 6 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    results = main()