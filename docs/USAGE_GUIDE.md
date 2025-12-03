# Usage Guide

## Running Individual Phases

### Phase 1: Data Retrieval
```bash
python src/data_retrieval.py
```
Output: `data/raw/cdc_deaths.csv`

### Phase 2: Data Cleaning
```bash
python src/data_cleaning.py
```
Output: `data/processed/cdc_deaths_clean.csv`

### Phase 3: Analysis
```bash
python src/analysis.py
```
Output: `outputs/eda_analysis.xlsx` + PNG charts

### Phase 4: Visualization
```bash
python src/visualization_plotly.py
```
Output: 6 interactive HTML files in `outputs/`

### Phase 5: Forecasting
```bash
python src/forecasting.py
```
Output: `outputs/forecast_30days.html` + `outputs/forecast_table.xlsx`

### Phase 6: AI Narratives
```bash
python src/narratives.py
```
Output: `outputs/ai_narratives.txt`

### Phase 7: Dashboard
```bash
streamlit run src/streamlit_app.py
```
Access: http://localhost:8501

## Viewing Results

### HTML Files
Open in web browser - fully interactive.

### Excel Files
Open with Excel or LibreOffice.

### Text Reports
Open with any text editor.

---
