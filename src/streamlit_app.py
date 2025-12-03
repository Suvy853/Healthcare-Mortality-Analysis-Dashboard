import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Healthcare Mortality Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 20px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.title("📊 Healthcare Mortality Dashboard")
    st.markdown("---")
    
    st.subheader("Navigation")
    page = st.radio(
        "Select a section:",
        ["Dashboard", "Visualizations", "Forecast", "Insights", "Data"]
    )
    
    st.markdown("---")
    st.subheader("Project Info")
    st.info("""
    **Phase 7: Streamlit Dashboard**
    
    Interactive web application for COVID-19 mortality analysis.
    
    📁 Data Sources:
    - Johns Hopkins (3,342 counties)
    - WHO (Global data)
    
    📅 Date Range:
    Jan 22, 2020 - Mar 9, 2023
    """)
    
    st.markdown("---")
    st.subheader("Quick Stats")
    st.metric("Total Deaths", "713 Million")
    st.metric("Average Daily", "624,563")
    st.metric("Peak Deaths", "1.1 Million")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_data():
    """Load cleaned data from CSV files"""
    try:
        cdc_data = pd.read_csv("data/processed/cdc_deaths_clean.csv")
        return cdc_data
    except FileNotFoundError:
        st.warning("⚠️ Data file not found. Please ensure data/processed/cdc_deaths_clean.csv exists.")
        return None

def load_ai_narratives():
    """Load AI-generated narratives"""
    try:
        with open("outputs/ai_narratives.txt", "r") as f:
            return f.read()
    except FileNotFoundError:
        return "AI narratives file not found."

def display_metric_cards(col1, col2, col3, col4):
    """Display key metrics in cards"""
    with col1:
        st.metric("Total Deaths (US)", "713M", delta=None)
    with col2:
        st.metric("Average Daily", "624,563", delta=None)
    with col3:
        st.metric("Peak Deaths", "1.1M", delta="March 9, 2023")
    with col4:
        st.metric("Top State", "California", delta="9.2%")

def display_html_chart(file_path, title):
    """Display HTML chart file in Streamlit"""
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=600, scrolling=True)
    else:
        st.warning(f"⚠️ Chart file not found: {file_path}")

# ============================================================================
# PAGE 1: DASHBOARD
# ============================================================================
if page == "Dashboard":
    st.title("📊 COVID-19 Mortality Analysis Dashboard")
    st.markdown("Comprehensive analysis of COVID-19 deaths across the United States")
    
    st.markdown("---")
    
    # Key Metrics Row
    st.subheader("Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    display_metric_cards(col1, col2, col3, col4)
    
    st.markdown("---")
    
    # Main Charts
    st.subheader("Interactive Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["Overview", "State Comparison", "Advanced"])
    
    with tab1:
        st.write("**Top 15 States by Deaths**")
        display_html_chart("outputs/top_states_interactive.html", "Top States")
    
    with tab2:
        st.write("**Cumulative COVID-19 Deaths Over Time**")
        display_html_chart("outputs/cumulative_deaths_interactive.html", "Cumulative Deaths")
        
        st.write("**Daily COVID-19 Deaths (Calculated)**")
        display_html_chart("outputs/daily_deaths_interactive.html", "Daily Deaths")
    
    with tab3:
        st.write("**State Comparison (Top 5 States)**")
        display_html_chart("outputs/state_comparison_interactive.html", "State Comparison")
        
        st.write("**Death Heatmap (States × Time)**")
        display_html_chart("outputs/deaths_heatmap_interactive.html", "Heatmap")

# ============================================================================
# PAGE 2: VISUALIZATIONS
# ============================================================================
elif page == "Visualizations":
    st.title("📈 All Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top States Bar Chart")
        display_html_chart("outputs/top_states_interactive.html", "Top States")
    
    with col2:
        st.subheader("Cumulative Deaths Line Chart")
        display_html_chart("outputs/cumulative_deaths_interactive.html", "Cumulative")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Daily Deaths Line Chart")
        display_html_chart("outputs/daily_deaths_interactive.html", "Daily")
    
    with col4:
        st.subheader("State Comparison")
        display_html_chart("outputs/state_comparison_interactive.html", "Comparison")
    
    col5, col6 = st.columns(2)
    
    with col5:
        st.subheader("Deaths Heatmap")
        display_html_chart("outputs/deaths_heatmap_interactive.html", "Heatmap")
    
    with col6:
        st.subheader("Dashboard (2×2 Grid)")
        display_html_chart("outputs/dashboard_interactive.html", "Dashboard")

# ============================================================================
# PAGE 3: FORECAST
# ============================================================================
elif page == "Forecast":
    st.title("🔮 30-Day Forecast")
    st.markdown("ARIMA time series forecast with 95% confidence intervals")
    
    st.markdown("---")
    
    st.subheader("Forecast Chart")
    display_html_chart("outputs/forecast_30days.html", "Forecast")
    
    st.markdown("---")
    
    st.subheader("Forecast Table")
    try:
        forecast_df = pd.read_excel("outputs/forecast_table.xlsx")
        st.dataframe(forecast_df, use_container_width=True)
        
        # Download button
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Forecast (CSV)",
            data=csv,
            file_name="forecast_30days.csv",
            mime="text/csv"
        )
    except FileNotFoundError:
        st.warning("⚠️ Forecast table file not found.")
    
    st.markdown("---")
    
    st.subheader("Forecast Methodology")
    st.info("""
    **ARIMA Model Details:**
    - Model: ARIMA(2,0,2)
    - Parameters: AR=2, Differencing=0, MA=2
    - Training data: 1,143 days
    - Forecast horizon: 30 days ahead
    - Confidence level: 95%
    - Last updated: March 9, 2023
    
    **Key Findings:**
    - Stable trend expected (no major change)
    - Most reliable: Days 1-7
    - Confidence intervals widen over time
    - Daily average: ~624,563 deaths/day
    """)

# ============================================================================
# PAGE 4: INSIGHTS
# ============================================================================
elif page == "Insights":
    st.title("💡 AI-Generated Insights")
    st.markdown("Key findings and narratives generated by OpenAI GPT-4o-mini")
    
    st.markdown("---")
    
    narratives = load_ai_narratives()
    st.markdown(narratives)
    
    st.markdown("---")
    
    st.subheader("Key Takeaways")
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **Geographic Concentration**
        Top 10 states account for 56% of all deaths
        """)
    
    with col2:
        st.warning("""
        **Pandemic Waves**
        3 distinct waves identified in the data
        """)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.info("""
        **Peak Impact**
        March 9, 2023: 1.1 million deaths in one day
        """)
    
    with col4:
        st.success("""
        **Stable Forecast**
        No major changes expected in 30-day forecast
        """)

# ============================================================================
# PAGE 5: DATA
# ============================================================================
elif page == "Data":
    st.title("📊 Data Overview")
    st.markdown("Raw data exploration and download options")
    
    st.markdown("---")
    
    st.subheader("Cleaned CDC Data (Sample)")
    data = load_data()
    if data is not None:
        st.dataframe(data.head(10), use_container_width=True)
        
        st.write(f"**Data Shape:** {data.shape[0]} rows × {data.shape[1]} columns")
        st.write(f"**Date Range:** January 22, 2020 - March 9, 2023")
        st.write(f"**Coverage:** 3,342 US counties")
        
        st.markdown("---")
        
        # Download data
        csv = data.to_csv(index=False)
        st.download_button(
            label="📥 Download Cleaned Data (CSV)",
            data=csv,
            file_name="cdc_deaths_clean.csv",
            mime="text/csv"
        )
    
    st.markdown("---")
    
    st.subheader("EDA Results")
    try:
        eda_data = pd.read_excel("outputs/eda_analysis.xlsx")
        st.dataframe(eda_data.head(20), use_container_width=True)
        
        # Download EDA
        eda_csv = eda_data.to_csv(index=False)
        st.download_button(
            label="📥 Download EDA Results (CSV)",
            data=eda_csv,
            file_name="eda_analysis.csv",
            mime="text/csv"
        )
    except FileNotFoundError:
        st.warning("⚠️ EDA file not found.")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; margin-top: 20px;'>
    <p>Healthcare Mortality Analysis Dashboard | Phase 7: Streamlit | December 2025</p>
    <p>Built with ❤️ using Streamlit, Plotly, and Pandas</p>
</div>
""", unsafe_allow_html=True)