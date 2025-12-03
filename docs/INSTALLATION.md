# Installation Guide

## Prerequisites

- Python 3.13+
- Git
- Text editor (VS Code)
- OpenAI API key (for Phase 6)

## Step 1: Clone Repository
```bash
git clone <your-repo-url>
cd healthcare-mortality-dashboard
```

## Step 2: Create Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate.bat

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

Look for `(.venv)` in terminal.

## Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

## Step 4: Set Up Environment Variables

Create `.env` file:
```
OPENAI_API_KEY=sk-proj-your-api-key-here
```

## Step 5: Verify Installation
```bash
python -c "import pandas; print('Pandas OK')"
python -c "import plotly; print('Plotly OK')"
```

---

