"""
Time Series Forecasting Module using ARIMA
Predicts future COVID-19 deaths
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import logging
import warnings

# For ARIMA
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

# For plotting
import plotly.graph_objects as go
import plotly.express as px

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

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
    """Extracts only the date columns (death counts)."""
    metadata_cols = ['UID', 'iso2', 'iso3', 'code3', 'FIPS', 'Admin2', 
                     'Province_State', 'Country_Region', 'Lat', 'Long_', 
                     'Combined_Key', 'Population']
    
    date_cols = [col for col in df.columns if col not in metadata_cols]
    return date_cols


def prepare_time_series(df, date_cols):
    """
    Prepares time series data for ARIMA.
    
    This takes daily deaths and creates a clean time series.
    """
    logger.info("Preparing time series data...")
    
    try:
        # Calculate daily deaths (sum across all counties)
        daily_deaths = df[date_cols].sum(axis=0)
        
        # Create dataframe
        ts_df = pd.DataFrame({
            'Date': pd.to_datetime(date_cols),
            'Deaths': daily_deaths.values
        })
        
        # Sort by date (ensure chronological order)
        ts_df = ts_df.sort_values('Date').reset_index(drop=True)
        
        logger.info(f"Time series prepared: {len(ts_df)} days")
        logger.info(f"Date range: {ts_df['Date'].min().date()} to {ts_df['Date'].max().date()}")
        logger.info(f"Average daily deaths: {ts_df['Deaths'].mean():,.0f}")
        logger.info(f"Max daily deaths: {ts_df['Deaths'].max():,.0f}")
        
        return ts_df
    
    except Exception as e:
        logger.error(f"Error preparing time series: {e}")
        raise


def check_stationarity(series):
    """
    Checks if time series is stationary.
    
    Why this matters:
    - ARIMA works best with stationary data
    - Stationary = constant mean, variance, autocorrelation
    - Non-stationary = trends, seasonality
    
    ADF Test:
    - p-value < 0.05: Series is stationary
    - p-value >= 0.05: Series is non-stationary
    """
    logger.info("=" * 60)
    logger.info("STATIONARITY TEST (Augmented Dickey-Fuller)")
    logger.info("=" * 60)
    
    try:
        result = adfuller(series)
        
        logger.info(f"ADF Statistic: {result[0]:.6f}")
        logger.info(f"P-value: {result[1]:.6f}")
        logger.info(f"Lags Used: {result[2]}")
        logger.info(f"Observations: {result[3]}")
        
        if result[1] <= 0.05:
            logger.info("✓ Result: Series is STATIONARY (good for ARIMA)")
            return True
        else:
            logger.warning("✗ Result: Series is NON-STATIONARY (needs differencing)")
            return False
    
    except Exception as e:
        logger.error(f"Error in stationarity test: {e}")
        return False


def find_best_arima_params(series, p_range=range(0, 5), d_range=range(0, 2), q_range=range(0, 5)):
    """
    Finds best ARIMA parameters using grid search.
    
    ARIMA(p, d, q):
    - p: Number of autoregressive terms (0-4)
    - d: Number of differencing (0-1)
    - q: Number of moving average terms (0-4)
    
    This tests all combinations and finds which gives best fit.
    """
    logger.info("=" * 60)
    logger.info("FINDING BEST ARIMA PARAMETERS (Grid Search)")
    logger.info("=" * 60)
    
    try:
        best_aic = np.inf
        best_params = None
        
        logger.info(f"Testing combinations: p={list(p_range)}, d={list(d_range)}, q={list(q_range)}")
        logger.info("This may take a minute...")
        
        count = 0
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = ARIMA(series, order=(p, d, q))
                        results = model.fit()
                        
                        if results.aic < best_aic:
                            best_aic = results.aic
                            best_params = (p, d, q)
                        
                        count += 1
                    except:
                        continue
        
        logger.info(f"Tested {count} combinations")
        logger.info(f"✓ Best ARIMA{best_params} with AIC: {best_aic:.2f}")
        
        return best_params
    
    except Exception as e:
        logger.error(f"Error finding best parameters: {e}")
        logger.warning("Using default ARIMA(1, 1, 1)")
        return (1, 1, 1)


def fit_arima_model(series, order=(1, 1, 1)):
    """
    Fits ARIMA model to time series data.
    
    Returns:
        ARIMA model object (can be used for predictions)
    """
    logger.info("=" * 60)
    logger.info(f"FITTING ARIMA MODEL: ARIMA{order}")
    logger.info("=" * 60)
    
    try:
        model = ARIMA(series, order=order)
        results = model.fit()
        
        logger.info(f"✓ Model fitted successfully")
        logger.info(f"AIC: {results.aic:.2f}")
        logger.info(f"BIC: {results.bic:.2f}")
        logger.info(f"Log-Likelihood: {results.llf:.2f}")
        
        return results
    
    except Exception as e:
        logger.error(f"Error fitting ARIMA model: {e}")
        raise


def forecast_deaths(model, steps=30):
    """
    Forecasts deaths for next N days.
    
    Args:
        model: Fitted ARIMA model
        steps: Number of days to forecast (default 30)
    
    Returns:
        DataFrame with forecast and confidence intervals
    """
    logger.info("=" * 60)
    logger.info(f"FORECASTING NEXT {steps} DAYS")
    logger.info("=" * 60)
    
    try:
        # Get forecast
        forecast_result = model.get_forecast(steps=steps)
        forecast_df = forecast_result.summary_frame()
        
        logger.info(f"✓ Forecast generated for {steps} days")
        logger.info(f"Mean forecast: {forecast_df['mean'].mean():,.0f} deaths/day")
        logger.info(f"Min forecast: {forecast_df['mean'].min():,.0f} deaths/day")
        logger.info(f"Max forecast: {forecast_df['mean'].max():,.0f} deaths/day")
        
        return forecast_df
    
    except Exception as e:
        logger.error(f"Error forecasting: {e}")
        raise


def create_forecast_chart(ts_df, forecast_df, model_order):
    """
    Creates interactive chart with historical data and forecast.
    
    Shows:
    - Historical deaths (blue line)
    - Forecasted deaths (red line)
    - Confidence interval (shaded red area)
    """
    logger.info("Creating forecast visualization...")
    
    try:
        # Prepare data
        historical = ts_df.copy()
        
        # Create forecast dates
        last_date = historical['Date'].max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(len(forecast_df))]
        
        # Create figure
        fig = go.Figure()
        
        # Add historical data
        fig.add_trace(go.Scatter(
            x=historical['Date'],
            y=historical['Deaths'],
            mode='lines',
            name='Historical Deaths',
            line=dict(color='blue', width=2),
            fill='tozeroy',
            fillcolor='rgba(0, 0, 255, 0.1)'
        ))
        
        # Add forecast
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_df['mean'],
            mode='lines',
            name='Forecast',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        # Add upper confidence interval
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_df['mean_ci_upper'],
            mode='lines',
            name='Upper CI',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # Add lower confidence interval + fill
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_df['mean_ci_lower'],
            mode='lines',
            name='Lower CI',
            line=dict(width=0),
            fillcolor='rgba(255, 0, 0, 0.2)',
            fill='tonexty',
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # Update layout
        fig.update_layout(
            title=f'COVID-19 Deaths Forecast (ARIMA{model_order})',
            xaxis_title='Date',
            yaxis_title='Daily Deaths',
            height=600,
            hovermode='x unified',
            legend=dict(x=0, y=1, bgcolor='rgba(255,255,255,0.8)'),
            font=dict(size=12)
        )
        
        # Save
        output_path = os.path.join(OUTPUTS_DIR, "forecast_30days.html")
        fig.write_html(output_path)
        logger.info(f"Saved forecast chart: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating forecast chart: {e}")
        raise


def create_forecast_table(ts_df, forecast_df):
    """
    Creates Excel table with forecast results.
    
    Shows:
    - Date
    - Predicted deaths
    - Upper bound (95% CI)
    - Lower bound (95% CI)
    """
    logger.info("Creating forecast table...")
    
    try:
        # Get last date
        last_date = ts_df['Date'].max()
        
        # Create forecast dates
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(len(forecast_df))]
        
        # Create table dataframe with fillna(0) to handle NaN values
        table_df = pd.DataFrame({
            'Date': forecast_dates,
            'Forecasted Deaths': forecast_df['mean'].fillna(0).round(0).astype(int),
            'Upper Bound (95% CI)': forecast_df['mean_ci_upper'].fillna(0).round(0).astype(int),
            'Lower Bound (95% CI)': forecast_df['mean_ci_lower'].fillna(0).round(0).astype(int),
            'Confidence Width': (forecast_df['mean_ci_upper'] - forecast_df['mean_ci_lower']).fillna(0).round(0).astype(int)
        })
        
        # Export to Excel
        excel_path = os.path.join(OUTPUTS_DIR, "forecast_table.xlsx")
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            table_df.to_excel(writer, sheet_name='30-Day Forecast', index=False)
        
        logger.info(f"Saved forecast table: {excel_path}")
        logger.info(f"\nForecast Summary:")
        logger.info(table_df.to_string(index=False))
        
        return table_df
    
    except Exception as e:
        logger.error(f"Error creating forecast table: {e}")
        raise


def generate_forecast_insights(ts_df, forecast_df, model_order):
    """
    Generates text insights about the forecast.
    """
    logger.info("=" * 60)
    logger.info("FORECAST INSIGHTS")
    logger.info("=" * 60)
    
    try:
        # Calculate metrics
        historical_mean = ts_df['Deaths'].mean()
        forecast_mean = forecast_df['mean'].mean()
        change_pct = ((forecast_mean - historical_mean) / historical_mean) * 100
        
        forecast_max = forecast_df['mean'].max()
        forecast_min = forecast_df['mean'].min()
        
        historical_max = ts_df['Deaths'].max()
        
        # Generate insights
        insights = []
        
        insights.append(f"\n1. Model Used: ARIMA{model_order}")
        
        insights.append(f"\n2. Historical vs Forecast Comparison:")
        insights.append(f"   - Historical average deaths/day: {historical_mean:,.0f}")
        insights.append(f"   - Forecasted average deaths/day: {forecast_mean:,.0f}")
        insights.append(f"   - Change: {change_pct:+.1f}%")
        
        if change_pct > 0:
            insights.append(f"   → Deaths are predicted to INCREASE")
        elif change_pct < 0:
            insights.append(f"   → Deaths are predicted to DECREASE")
        else:
            insights.append(f"   → Deaths are predicted to REMAIN STABLE")
        
        insights.append(f"\n3. Forecast Range:")
        insights.append(f"   - Minimum forecast: {forecast_min:,.0f} deaths/day")
        insights.append(f"   - Maximum forecast: {forecast_max:,.0f} deaths/day")
        insights.append(f"   - Range: {forecast_max - forecast_min:,.0f} deaths/day")
        
        insights.append(f"\n4. Confidence:")
        insights.append(f"   - 95% confidence interval provided")
        insights.append(f"   - Uncertainty increases over time")
        insights.append(f"   - Most reliable for first 7-10 days")
        
        insights.append(f"\n5. Historical Context:")
        insights.append(f"   - Historical peak: {historical_max:,.0f} deaths/day")
        if forecast_max < historical_max:
            insights.append(f"   - Forecast is below historical peak ✓")
        else:
            insights.append(f"   - Forecast exceeds historical peak ⚠")
        
        for insight in insights:
            logger.info(insight)
        
    except Exception as e:
        logger.warning(f"Error generating insights: {e}")


def main():
    """Main function to orchestrate forecasting."""
    logger.info("=" * 60)
    logger.info("PHASE 5: TIME SERIES FORECASTING (ARIMA)")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # 1. Load and prepare data
        cdc_df = load_cleaned_data()
        date_cols = get_date_columns(cdc_df)
        ts_df = prepare_time_series(cdc_df, date_cols)
        
        # 2. Check stationarity
        check_stationarity(ts_df['Deaths'].values)
        
        # 3. Find best ARIMA parameters
        best_params = find_best_arima_params(ts_df['Deaths'].values)
        
        # 4. Fit ARIMA model
        model_results = fit_arima_model(ts_df['Deaths'].values, order=best_params)
        
        # 5. Forecast next 30 days
        forecast_df = forecast_deaths(model_results, steps=30)
        
        # 6. Create visualizations
        create_forecast_chart(ts_df, forecast_df, best_params)
        
        # 7. Create table
        create_forecast_table(ts_df, forecast_df)
        
        # 8. Generate insights
        generate_forecast_insights(ts_df, forecast_df, best_params)
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 5 COMPLETE - Forecasting Done!")
        logger.info("=" * 60)
        logger.info("✓ Stationarity test completed")
        logger.info("✓ Best ARIMA parameters found")
        logger.info("✓ Model fitted")
        logger.info("✓ 30-day forecast generated")
        logger.info("✓ Interactive chart created")
        logger.info("✓ Excel table exported")
        logger.info("=" * 60)
        logger.info(f"\nOutput files saved to: {OUTPUTS_DIR}/")
        logger.info("- forecast_30days.html (interactive chart)")
        logger.info("- forecast_table.xlsx (forecast numbers)")
        logger.info("=" * 60)
        
        return {"success": True}
    
    except Exception as e:
        logger.error(f"Phase 5 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    results = main()