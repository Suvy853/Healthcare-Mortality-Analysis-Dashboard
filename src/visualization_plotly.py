"""
Interactive Visualization Module using Plotly
Creates interactive dashboards from cleaned CDC data
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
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


def create_top_states_chart(df, date_cols):
    """
    Creates interactive bar chart of top 15 states.
    
    Why this chart matters:
    - Shows which states had most deaths
    - Easy to compare states
    - Hover for exact numbers
    - Click legend to toggle states
    """
    logger.info("Creating top states chart...")
    
    try:
        # Calculate deaths by state
        state_deaths = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False).head(15)
        
        # Create dataframe for plotting
        plot_df = pd.DataFrame({
            'State': state_deaths.index,
            'Deaths': state_deaths.values
        })
        
        # Create interactive bar chart
        fig = px.bar(
            plot_df,
            x='Deaths',
            y='State',
            orientation='h',  # Horizontal bar chart (easier to read state names)
            title='Top 15 States by Total COVID-19 Deaths (Jan 2020 - Mar 2023)',
            labels={'Deaths': 'Total Deaths', 'State': 'State'},
            color='Deaths',  # Color bars by death count (gradient)
            color_continuous_scale='Reds',  # Red gradient (makes sense for deaths)
        )
        
        # Customize layout
        fig.update_layout(
            height=600,
            showlegend=False,
            hovermode='closest',
            font=dict(size=12),
            xaxis_title='Total Deaths',
            yaxis_title='State'
        )
        
        # Add data labels on bars
        fig.update_traces(
            textposition='outside',
            text=plot_df['Deaths'].apply(lambda x: f'{x/1e6:.1f}M')  # Format as millions
        )
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "top_states_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive chart: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating top states chart: {e}")
        raise


def create_cumulative_deaths_chart(df, date_cols):
    """
    Creates interactive line chart of cumulative deaths over time.
    
    Why this chart matters:
    - Shows pandemic trajectory
    - Cumulative = all deaths up to that date
    - Hover for exact date and deaths
    - Zoom to see specific time periods
    """
    logger.info("Creating cumulative deaths chart...")
    
    try:
        # Calculate daily deaths (sum across all counties)
        daily_deaths = df[date_cols].sum(axis=0)
        
        # Convert to cumulative
        cumulative_deaths = daily_deaths.cumsum()
        
        # Create dataframe for plotting
        plot_df = pd.DataFrame({
            'Date': date_cols,
            'Cumulative Deaths': cumulative_deaths.values
        })
        
        # Convert date strings to datetime for proper x-axis
        plot_df['Date'] = pd.to_datetime(plot_df['Date'])
        
        # Create interactive line chart
        fig = px.line(
            plot_df,
            x='Date',
            y='Cumulative Deaths',
            title='Cumulative COVID-19 Deaths Over Time (US)',
            labels={'Cumulative Deaths': 'Cumulative Deaths', 'Date': 'Date'},
            markers=True,  # Show dots on line
        )
        
        # Customize layout
        fig.update_layout(
            height=500,
            hovermode='x unified',  # Show all values on hover
            font=dict(size=12),
        )
        
        # Customize trace (line properties go here, not in layout!)
        fig.update_traces(
            fill='tozeroy',
            fillcolor='rgba(255, 0, 0, 0.2)',
            line=dict(color='darkred', width=2)
        )
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "cumulative_deaths_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive chart: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating cumulative deaths chart: {e}")
        raise


def create_daily_deaths_chart(df, date_cols):
    """
    Creates interactive line chart of daily deaths.
    
    Why this chart matters:
    - Shows daily trend (not cumulative)
    - Can see peaks and valleys
    - Identify outbreak waves
    - Hover for specific dates
    """
    logger.info("Creating daily deaths chart...")
    
    try:
        # Calculate daily deaths (sum across all counties)
        daily_deaths = df[date_cols].sum(axis=0)
        
        # Create dataframe for plotting
        plot_df = pd.DataFrame({
            'Date': date_cols,
            'Daily Deaths': daily_deaths.values
        })
        
        # Convert date strings to datetime
        plot_df['Date'] = pd.to_datetime(plot_df['Date'])
        
        # Create interactive line chart
        fig = px.line(
            plot_df,
            x='Date',
            y='Daily Deaths',
            title='Daily COVID-19 Deaths Over Time (US)',
            labels={'Daily Deaths': 'Daily Deaths', 'Date': 'Date'},
        )
        
        # Customize layout
        fig.update_layout(
            height=500,
            hovermode='x unified',
            font=dict(size=12),
        )
        
        # Customize trace (line properties go here!)
        fig.update_traces(
            fill='tozeroy',
            fillcolor='rgba(255, 140, 0, 0.2)',
            line=dict(color='orange', width=2)
        )
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "daily_deaths_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive chart: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating daily deaths chart: {e}")
        raise


def create_state_comparison_chart(df, date_cols):
    """
    Creates interactive line chart comparing top 5 states over time.
    
    Why this chart matters:
    - Compare multiple states directly
    - See which states peaked first/last
    - Understand regional differences
    - Click legend to toggle states
    """
    logger.info("Creating state comparison chart...")
    
    try:
        # Get top 5 states by total deaths
        state_totals = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False).head(5)
        top_states = state_totals.index.tolist()
        
        # Prepare data for line chart
        plot_data = []
        for state in top_states:
            state_data = df[df['Province_State'] == state][date_cols].sum(axis=0)
            
            for i, date in enumerate(date_cols):
                plot_data.append({
                    'Date': date,
                    'State': state,
                    'Deaths': state_data[date]
                })
        
        plot_df = pd.DataFrame(plot_data)
        plot_df['Date'] = pd.to_datetime(plot_df['Date'])
        
        # Create interactive line chart
        fig = px.line(
            plot_df,
            x='Date',
            y='Deaths',
            color='State',  # Different color for each state
            title='COVID-19 Deaths Over Time - Top 5 States',
            labels={'Deaths': 'Deaths', 'Date': 'Date'},
            markers=True,
        )
        
        # Customize layout
        fig.update_layout(
            height=600,
            hovermode='x unified',
            font=dict(size=12),
        )
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "state_comparison_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive chart: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating state comparison chart: {e}")
        raise


def create_heatmap_chart(df, date_cols):
    """
    Creates heatmap of top states over time.
    
    Why this chart matters:
    - Show patterns by state and date
    - Darker = more deaths
    - Easy to spot peaks
    - See regional waves
    """
    logger.info("Creating heatmap chart...")
    
    try:
        # Get top 10 states
        state_totals = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False).head(10)
        top_states = state_totals.index.tolist()
        
        # Create matrix: rows = states, columns = dates
        heatmap_data = []
        for state in top_states:
            state_data = df[df['Province_State'] == state][date_cols].sum(axis=0).values
            heatmap_data.append(state_data)
        
        # Convert to numpy array
        heatmap_array = np.array(heatmap_data)
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_array,
            x=date_cols,
            y=top_states,
            colorscale='Reds',
            hovertemplate='<b>%{y}</b><br>Date: %{x}<br>Deaths: %{z:,.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='COVID-19 Deaths Heatmap - Top 10 States Over Time',
            xaxis_title='Date',
            yaxis_title='State',
            height=600,
            font=dict(size=10)
        )
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "deaths_heatmap_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive heatmap: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating heatmap: {e}")
        raise


def create_dashboard(df, date_cols):
    """
    Creates a comprehensive dashboard combining multiple charts.
    
    This is like a master dashboard that shows everything at once.
    """
    logger.info("Creating comprehensive dashboard...")
    
    try:
        from plotly.subplots import make_subplots
        
        # Get top 5 states
        state_totals = df.groupby('Province_State')[date_cols].sum().sum(axis=1).sort_values(ascending=False).head(5)
        top_5_df = pd.DataFrame({
            'State': state_totals.index,
            'Deaths': state_totals.values
        })
        
        # Get daily deaths
        daily_deaths = df[date_cols].sum(axis=0)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Top 5 States', 'Daily Deaths Trend', 'State Distribution', 'Deaths Over Time'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "pie"}, {"type": "scatter"}]]
        )
        
        # Subplot 1: Top 5 states (bar)
        fig.add_trace(
            go.Bar(x=top_5_df['State'], y=top_5_df['Deaths'], name='Deaths', marker_color='indianred'),
            row=1, col=1
        )
        
        # Subplot 2: Daily deaths (line)
        fig.add_trace(
            go.Scatter(x=list(range(len(daily_deaths))), y=daily_deaths.values, mode='lines', name='Daily Deaths',
                      fill='tozeroy', line=dict(color='orange')),
            row=1, col=2
        )
        
        # Subplot 3: Pie chart
        fig.add_trace(
            go.Pie(labels=top_5_df['State'], values=top_5_df['Deaths'], name='Deaths'),
            row=2, col=1
        )
        
        # Subplot 4: Cumulative (line)
        cumulative = daily_deaths.cumsum()
        fig.add_trace(
            go.Scatter(x=list(range(len(cumulative))), y=cumulative.values, mode='lines', name='Cumulative',
                      fill='tozeroy', line=dict(color='darkred')),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(height=800, title_text="COVID-19 Mortality Analysis Dashboard", showlegend=False)
        
        # Save as HTML
        output_path = os.path.join(OUTPUTS_DIR, "dashboard_interactive.html")
        fig.write_html(output_path)
        logger.info(f"Saved interactive dashboard: {output_path}")
        
        return fig
    
    except Exception as e:
        logger.error(f"Error creating dashboard: {e}")
        raise


def main():
    """Main function to orchestrate all visualizations."""
    logger.info("=" * 60)
    logger.info("PHASE 4: CREATING INTERACTIVE VISUALIZATIONS")
    logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # Load data
        cdc_df = load_cleaned_data()
        date_cols = get_date_columns(cdc_df)
        
        # Create all visualizations
        logger.info("\nGenerating interactive charts...")
        
        create_top_states_chart(cdc_df, date_cols)
        create_cumulative_deaths_chart(cdc_df, date_cols)
        create_daily_deaths_chart(cdc_df, date_cols)
        create_state_comparison_chart(cdc_df, date_cols)
        create_heatmap_chart(cdc_df, date_cols)
        create_dashboard(cdc_df, date_cols)
        
        # Summary
        logger.info("=" * 60)
        logger.info("PHASE 4 COMPLETE - Interactive Visualizations Created")
        logger.info("=" * 60)
        logger.info("✓ Top states bar chart (interactive)")
        logger.info("✓ Cumulative deaths line chart (interactive)")
        logger.info("✓ Daily deaths line chart (interactive)")
        logger.info("✓ State comparison chart (interactive)")
        logger.info("✓ Deaths heatmap (interactive)")
        logger.info("✓ Comprehensive dashboard")
        logger.info("=" * 60)
        logger.info(f"All files saved to: {OUTPUTS_DIR}/")
        logger.info("\nTo view: Open any .html file in your browser!")
        logger.info("=" * 60)
        
        return {"success": True}
    
    except Exception as e:
        logger.error(f"Phase 4 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    results = main()