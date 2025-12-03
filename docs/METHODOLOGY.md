# Project Methodology

Technical approach for each phase.

## Phase 1: Data Retrieval

**Objective**: Download COVID-19 data from Johns Hopkins.

**Tools**: Python (requests, pandas)

**Process**:
1. Connect to Johns Hopkins GitHub repository
2. Download deaths dataset (CSV file)
3. Save to `data/raw/cdc_deaths.csv`
4. Verify file integrity

**Output**: 3,342 rows × 1,155 columns

## Phase 2: Data Cleaning

**Objective**: Prepare data for analysis.

**Issues Fixed**:
- Removed duplicates
- Handled missing values
- Fixed data types
- Validated integrity

**Output**: `data/processed/cdc_deaths_clean.csv`

## Phase 3: Exploratory Data Analysis

**Objective**: Understand data patterns.

**Analysis**:
- Summary statistics
- Geographic analysis (top states)
- Temporal trends
- Correlation analysis

**Output**: `outputs/eda_analysis.xlsx` + PNG charts

## Phase 4: Interactive Visualization

**Objective**: Create explorable dashboards.

**Tools**: Plotly

**Charts Created**:
1. Top states bar chart
2. Cumulative deaths line chart
3. Daily deaths line chart
4. State comparison
5. Heatmap
6. Dashboard (combined)

**Output**: 6 interactive HTML files

**Features**:
- Hover tooltips
- Zoom and pan
- Download as PNG
- Toggle series

## Phase 5: Time Series Forecasting

**Objective**: Predict next 30 days.

**Model**: ARIMA(2,0,2)

**Process**:
1. Prepare time series (1,143 daily values)
2. Test stationarity (ADF test)
3. Grid search best parameters
4. Fit model to historical data
5. Generate 30-day forecast

**Output**: 
- `outputs/forecast_30days.html` (chart)
- `outputs/forecast_table.xlsx` (numbers)

**Results**:
- Average: 624,563 deaths/day
- 95% confidence intervals provided

## Phase 6: AI Narratives

**Objective**: Generate text summaries.

**Tools**: OpenAI GPT-4 API

**Process**:
1. Calculate data metrics
2. Create prompts for AI
3. Make API calls
4. Process responses
5. Save to file

**Narratives Generated**:
1. Executive summary (150-200 words)
2. Key findings (5 bullet points)
3. Forecast narrative (100-150 words)
4. Policy recommendations (3-4 points)

**Output**: `outputs/ai_narratives.txt`

## Phase 7: Streamlit Dashboard

**Objective**: Create interactive web app.

**Features**:
- Filter by state
- Date range selector
- Interactive charts
- Forecast visualization
- AI narratives
- Download buttons

**Command**: `streamlit run src/streamlit_app.py`

**Access**: http://localhost:8501

## Phase 8: Cloud Deployment

**Objective**: Deploy to public cloud.

**Platform**: Google Cloud Run

**Process**:
1. Create Dockerfile
2. Build container
3. Push to Google Cloud
4. Deploy on Cloud Run
5. Get public URL

---

