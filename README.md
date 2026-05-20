# RegressionX — DataVerse

A dark-themed, fully interactive regression analysis suite built with Streamlit and Python.

## Pages
- 🏠 Home — overview
- 📈 Linear Regression — live slider predictions, residual plot, auto insights
- 🔢 Multiple Regression — feature importance, actual vs predicted, residuals
- 🔬 Outlier Detector — boxplot, z-score, IQR with visual highlights
- 📂 Upload Your Data — drop any CSV/Excel and run regression on your columns
- 📖 Theory Guide — full explanations of every concept with formulas

## How to Run

### Step 1 — Open folder in VS Code
Open the `RegressionX` folder: File → Open Folder

### Step 2 — Open terminal
Press Ctrl + ` (backtick)

### Step 3 — Create virtual environment
```
python -m venv venv
```

### Step 4 — Activate virtual environment
Windows:
```
venv\Scripts\activate
```
Mac/Linux:
```
source venv/bin/activate
```

### Step 5 — Install dependencies
```
pip install -r requirements.txt
```

### Step 6 — Run the app
```
streamlit run app.py
```

App opens at http://localhost:8501

## Folder Structure
```
RegressionX/
├── app.py              ← Main entry point (run this)
├── requirements.txt
├── README.md
└── modules/
    ├── __init__.py
    ├── home.py
    ├── linear.py
    ├── multiple.py
    ├── outlier.py
    ├── upload.py
    └── theory.py
```
