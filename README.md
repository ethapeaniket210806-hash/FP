# FP

























\\\\# ✈️ AeroPredict: Flight Delay Prediction Using Classification Techniques















An end-to-end Machine Learning web application designed for academic evaluation and live demonstration in Data Science. Built from scratch with Python, Flask, scikit-learn, Pandas, NumPy, Plotly.js, and a custom vanilla CSS design system.















\\\\---















\\\\## 📋 Table of Contents







1\\\\. \\\\\\\[Project Overview \\\\\\\& Problem Statement](#1-project-overview--problem-statement)







2\\\\. \\\\\\\[Academic Objectives \\\\\\\& Target Definition](#2-academic-objectives--target-definition)







3\\\\. \\\\\\\[Technology Stack](#3-technology-stack)







4\\\\. \\\\\\\[Dataset Specifications](#4-dataset-specifications)







5\\\\. \\\\\\\[Strict Data Leakage Prevention Protocol](#5-strict-data-leakage-prevention-protocol)







6\\\\. \\\\\\\[Four Evaluated Classification Algorithms](#6-four-evaluated-classification-algorithms)







7\\\\. \\\\\\\[Benchmark Evaluation Results](#7-benchmark-evaluation-results)







8\\\\. \\\\\\\[Why ROC-AUC Over Raw Accuracy](#8-why-roc-auc-over-raw-accuracy)







9\\\\. \\\\\\\[System Architecture \\\\\\\& Folder Structure](#9-system-architecture--folder-structure)







10\\\\. \\\\\\\[Web Application Features Tour](#10-web-application-features-tour)







11\\\\. \\\\\\\[Step-by-Step Windows PowerShell \\\\\\\& VS Code Setup](#11-step-by-step-windows-powershell--vs-code-setup)







12\\\\. \\\\\\\[Running Automated Test Suite](#12-running-automated-test-suite)







13\\\\. \\\\\\\[Limitations \\\\\\\& Real-World Disclosures](#13-limitations--real-world-disclosures)







14\\\\. \\\\\\\[Future Scope \\\\\\\& Production Roadmap](#14-future-scope--production-roadmap)















\\\\---















\\\\## 1. Project Overview \\\\\\\& Problem Statement















Commercial flight delays represent a multi-billion dollar challenge for global aviation logistics, causing cascading schedule disruptions, passenger dissatisfaction, and elevated operational costs. Delays are non-linear events influenced by seasonal weather patterns, origin and destination hub congestion, day-of-week travel demand, carrier turnaround cycles, and departure time slots.















\\\\\\\*\\\\\\\*AeroPredict\\\\\\\*\\\\\\\* formulates flight delay forecasting as a supervised binary classification problem using genuine records from the official \\\\\\\*\\\\\\\*2015 U.S. Department of Transportation (DOT) Bureau of Transportation Statistics dataset\\\\\\\*\\\\\\\* sourced from Kaggle.















Four distinct machine learning classification algorithms are benchmarked on the identical test partition:







1\\\\. \\\\\\\*\\\\\\\*Decision Tree Classifier\\\\\\\*\\\\\\\*







2\\\\. \\\\\\\*\\\\\\\*Random Forest Classifier (Selected Best Model)\\\\\\\*\\\\\\\*







3\\\\. \\\\\\\*\\\\\\\*Logistic Regression\\\\\\\*\\\\\\\*







4\\\\. \\\\\\\*\\\\\\\*Gaussian Naive Bayes\\\\\\\*\\\\\\\*















The system is deployed via an aviation-themed \\\\\\\*\\\\\\\*Flask web application\\\\\\\*\\\\\\\* crafted with Semantic HTML5, modern vanilla CSS (Dark Forest Green \\\\\\\& Neon Palette), and interactive Plotly.js visualizations (Zero Streamlit, Zero Paid APIs).















\\\\---















\\\\## 2. Academic Objectives \\\\\\\& Target Definition















In accordance with official Federal Aviation Administration (FAA) and Bureau of Transportation Statistics (BTS) standards:







\\\\- \\\\\\\*\\\\\\\*Class 1 (Delayed)\\\\\\\*\\\\\\\*: Gate arrival delay strictly greater than 15 minutes (`ARRIVAL\\\\\\\_DELAY > 15`).







\\\\- \\\\\\\*\\\\\\\*Class 0 (On-Time)\\\\\\\*\\\\\\\*: Gate arrival delay 15 minutes or less (`ARRIVAL\\\\\\\_DELAY <= 15`).















Flights that were cancelled (`CANCELLED == 1`) or diverted (`DIVERTED == 1`) are systematically excluded prior to model training, as their operations terminated without a conventional arrival delay duration.















\\\\---















\\\\## 3. Technology Stack















\\\\- \\\\\\\*\\\\\\\*Backend Framework:\\\\\\\*\\\\\\\* Python 3.13, Flask 2.3+







\\\\- \\\\\\\*\\\\\\\*Machine Learning \\\\\\\& Preprocessing:\\\\\\\*\\\\\\\* scikit-learn 1.9+, Pandas 2.3+, NumPy 1.26+, Joblib 1.3+







\\\\- \\\\\\\*\\\\\\\*Interactive Visualizations:\\\\\\\*\\\\\\\* Plotly.js (Zero static image graphs)







\\\\- \\\\\\\*\\\\\\\*Frontend Architecture:\\\\\\\*\\\\\\\* Semantic HTML5, CSS3 Custom Properties (Dark Forest Green `#050807`, `#0A110D`, `#0D1711`, Neon Green `#00FF88`, `#39FF14`), Vanilla JavaScript ES6+







\\\\- \\\\\\\*\\\\\\\*Testing Framework:\\\\\\\*\\\\\\\* pytest 9.1+







\\\\- \\\\\\\*\\\\\\\*Storage / Serialization:\\\\\\\*\\\\\\\* Parquet (PyArrow), Joblib binary models, JSON configuration















\\\\---















\\\\## 4. Dataset Specifications















The application connects to the official Kaggle US DOT 2015 Flight Delays dataset:







\\\\- `flights.csv` (564 MB, 5,819,079 flight operations)







\\\\- `airlines.csv` (14 major US commercial air carriers)







\\\\- `airports.csv` (322 domestic airports with geographic coordinates)















\\\\### Delay Reason Columns







The dataset contains five post-flight delay breakdown columns:







\\\\- `AIRLINE\\\\\\\_DELAY` (Carrier turnaround, maintenance, crew scheduling)







\\\\- `WEATHER\\\\\\\_DELAY` (Thunderstorms, blizzards, low visibility)







\\\\- `AIR\\\\\\\_SYSTEM\\\\\\\_DELAY` (National Aviation System / FAA ATC congestion)







\\\\- `LATE\\\\\\\_AIRCRAFT\\\\\\\_DELAY` (Cascading turnaround delay from prior leg)







\\\\- `SECURITY\\\\\\\_DELAY` (TSA terminal breach, screening delays)















\\\\---















\\\\## 5. Strict Data Leakage Prevention Protocol















A critical flaw in many flight delay machine learning projects is \\\\\\\*\\\\\\\*target leakage\\\\\\\*\\\\\\\* — incorporating variables that only become measurable after flight departure. AeroPredict strictly separates pre-departure inputs from post-departure outcomes:















| Feature Name | Type | Status | Academic Justification |







| :--- | :--- | :--- | :--- |







| `MONTH` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Scheduled seasonal weather \\\\\\\& holiday demand |







| `DAY` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Scheduled day of month travel dynamics |







| `DAY\\\\\\\_OF\\\\\\\_WEEK` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Scheduled weekday business vs weekend patterns |







| `SCHEDULED\\\\\\\_DEPARTURE\\\\\\\_HOUR` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Scheduled departure time slot (0-23) |







| `SCHEDULED\\\\\\\_TIME` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Scheduled gate-to-gate duration in minutes |







| `DISTANCE` | Numerical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Great-circle route distance in miles |







| `AIRLINE` | Categorical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Carrier fleet scheduling and operational efficiency |







| `ORIGIN\\\\\\\_AIRPORT\\\\\\\_TOP` | Categorical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Top 30 departure hub + 'OTHER' |







| `DESTINATION\\\\\\\_AIRPORT\\\\\\\_TOP` | Categorical | \\\\\\\*\\\\\\\*ALLOWED\\\\\\\*\\\\\\\* | Top 30 arrival hub + 'OTHER' |







| `DEPARTURE\\\\\\\_DELAY` | Numerical | \\\\\\\*\\\\\\\*EXCLUDED (LEAKAGE)\\\\\\\*\\\\\\\* | Occurs post-schedule; reveals departure disruption |







| `DEPARTURE\\\\\\\_TIME` | Numerical | \\\\\\\*\\\\\\\*EXCLUDED (LEAKAGE)\\\\\\\*\\\\\\\* | Actual departure timestamp |







| `TAXI\\\\\\\_OUT` / `WHEELS\\\\\\\_OFF` | Numerical | \\\\\\\*\\\\\\\*EXCLUDED (LEAKAGE)\\\\\\\*\\\\\\\* | Post-gate airport operations |







| `ARRIVAL\\\\\\\_TIME` / `ARRIVAL\\\\\\\_DELAY`| Numerical | \\\\\\\*\\\\\\\*EXCLUDED (LEAKAGE)\\\\\\\*\\\\\\\* | Ground truth target derivation |







| Delay Reason Columns | Numerical | \\\\\\\*\\\\\\\*EXCLUDED (LEAKAGE)\\\\\\\*\\\\\\\* | Post-flight BTS root causes |















\\\\---















\\\\## 6. Four Evaluated Classification Algorithms















1\\\\. \\\\\\\*\\\\\\\*Decision Tree Classifier (`max\\\\\\\_depth=12`, `min\\\\\\\_samples\\\\\\\_leaf=10`, `class\\\\\\\_weight='balanced'`):\\\\\\\*\\\\\\\*







\\\&#x20;  Non-linear partitioner applying Gini impurity reduction. Produces white-box decision boundaries.







2\\\\. \\\\\\\*\\\\\\\*Random Forest Classifier (`n\\\\\\\_estimators=100`, `max\\\\\\\_depth=14`, `class\\\\\\\_weight='balanced'`):\\\\\\\*\\\\\\\*







\\\&#x20;  Bagging ensemble of 100 decorrelated trees. Reduces variance and handles non-linear feature interactions.







3\\\\. \\\\\\\*\\\\\\\*Logistic Regression (`max\\\\\\\_iter=1000`, `class\\\\\\\_weight='balanced'`, solver=`lbfgs`):\\\\\\\*\\\\\\\*







\\\&#x20;  L2-regularized linear probabilistic model providing transparent baseline odds ratios.







4\\\\. \\\\\\\*\\\\\\\*Gaussian Naive Bayes:\\\\\\\*\\\\\\\*







\\\&#x20;  Fast probabilistic classifier assuming feature conditional independence under Gaussian distributions.















\\\\---















\\\\## 7. Benchmark Evaluation Results















All models were evaluated on the exact same stratified test partition (24,000 samples, 18.86% delayed base rate):















| Classifier Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Training Time |







| :--- | :---: | :---: | :---: | :---: | :---: | :---: |







| \\\\\\\*\\\\\\\*Random Forest (Selected Best)\\\\\\\*\\\\\\\* | 62.85% | 28.37% | \\\\\\\*\\\\\\\*63.60%\\\\\\\*\\\\\\\* | \\\\\\\*\\\\\\\*0.3924\\\\\\\*\\\\\\\* | \\\\\\\*\\\\\\\*0.6874\\\\\\\*\\\\\\\* | 4.55s |







| \\\\\\\*\\\\\\\*Decision Tree\\\\\\\*\\\\\\\* | 66.39% | 28.87% | 53.39% | 0.3747 | 0.6605 | 1.71s |







| \\\\\\\*\\\\\\\*Logistic Regression\\\\\\\*\\\\\\\* | 59.92% | 25.70% | 59.49% | 0.3590 | 0.6403 | 2.07s |







| \\\\\\\*\\\\\\\*Gaussian Naive Bayes\\\\\\\*\\\\\\\* | 61.74% | 24.13% | 47.96% | 0.3210 | 0.5908 | \\\\\\\*\\\\\\\*0.21s\\\\\\\*\\\\\\\* |















\\\\---















\\\\## 8. Why ROC-AUC Over Raw Accuracy















In commercial flight operations, flight delays exhibit an inherent class imbalance (\\\\\\\~18.8% delayed vs \\\\\\\~81.2% on-time). 







A naive dummy model that predicts "On-Time" for every single flight would achieve an \\\\\\\*\\\\\\\*81.2% accuracy\\\\\\\*\\\\\\\* while detecting exactly \\\\\\\*\\\\\\\*0%\\\\\\\*\\\\\\\* of delayed flights. 







ROC-AUC evaluates discrimination capacity across all operational decision thresholds, making \\\\\\\*\\\\\\\*Random Forest\\\\\\\*\\\\\\\* (ROC-AUC: 0.6874, Recall: 63.60%) the most reliable model for practical aviation operations.















\\\\---















\\\\## 9. System Architecture \\\\\\\& Folder Structure















```







flight/







├── app.py                      # Flask web server \\\\\\\& REST API routes







├── config.py                   # Central configuration \\\\\\\& relative path bindings







├── requirements.txt            # Python dependencies







├── README.md                   # Complete documentation







├── train\\\\\\\_pipeline.py           # Standalone training script







│







├── dataset/                    # Raw Kaggle CSV files







│   ├── flights.csv             # 564 MB full dataset







│   ├── airlines.csv            # Carrier lookup







│   └── airports.csv            # Hub coordinates lookup







│







├── data/







│   └── processed/







│       ├── processed\\\\\\\_flights.parquet     # Clean benchmark dataset (120,000 records)







│       └── delay\\\\\\\_reasons\\\\\\\_cache.parquet   # Delay cause dataset (100,000 records)







│







├── src/







│   ├── data\\\\\\\_loader.py          # Data ingestion \\\\\\\& validation







│   ├── data\\\\\\\_preprocessing.py   # Scikit-learn ColumnTransformer pipeline







│   ├── feature\\\\\\\_engineering.py  # Leakage prevention \\\\\\\& airport bucketing







│   ├── train\\\\\\\_models.py         # Model training \\\\\\\& timing







│   ├── evaluate\\\\\\\_models.py      # Metric calculations \\\\\\\& ROC curves







│   ├── prediction.py           # Live inference service \\\\\\\& explainability







│   ├── chart\\\\\\\_service.py        # Power BI-style dashboard engine







│   └── delay\\\\\\\_reasons\\\\\\\_service.py# 7 historical delay cause charts







│







├── models/







│   ├── decision\\\\\\\_tree.joblib







│   ├── random\\\\\\\_forest.joblib







│   ├── logistic\\\\\\\_regression.joblib







│   ├── gaussian\\\\\\\_nb.joblib







│   ├── preprocessor.joblib







│   ├── top\\\\\\\_airports.json







│   ├── model\\\\\\\_metrics.json







│   └── metadata.json







│







├── templates/







│   ├── base.html               # Common layout, sidebar, dark theme Plotly defaults







│   ├── index.html              # Home landing page with airport hero cover image







│   ├── dashboard.html          # Interactive Power BI-style analytics dashboard







│   ├── prediction.html         # Live flight prediction \\\\\\\& feature explainability







│   ├── models.html             # 4-model benchmark \\\\\\\& ROC curves







│   ├── delay\\\\\\\_analysis.html     # Historical delay reasons breakdown (7 charts)







│   └── about.html              # Methodology, architecture \\\\\\\& FAA guidelines







│







├── static/







│   ├── css/







│   │   └── style.css           # Custom dark forest green \\\\\\\& neon CSS







│   ├── js/







│   │   ├── main.js             # Mobile navigation \\\\\\\& toast alerts







│   │   ├── dashboard.js        # Power BI filter controller \\\\\\\& Plotly charts







│   │   ├── prediction.js       # Live prediction \\\\\\\& feature influence chart







│   │   └── delay\\\\\\\_analysis.js   # Delay reasons controller (7 charts + table)







│   └── images/







│       └── airport-hero.png    # High-resolution airport cover image







│







└── tests/







\\\&#x20;   ├── conftest.py             # Pytest discovery configuration







\\\&#x20;   ├── test\\\\\\\_api.py             # Route \\\\\\\& API integration tests







\\\&#x20;   ├── test\\\\\\\_data\\\\\\\_pipeline.py   # Data validation \\\\\\\& leakage tests







\\\&#x20;   ├── test\\\\\\\_models.py          # Model persistence \\\\\\\& metric tests







\\\&#x20;   ├── test\\\\\\\_prediction.py      # Inference \\\\\\\& explainability tests







\\\&#x20;   └── test\\\\\\\_delay\\\\\\\_reasons.py   # Delay reasons \\\\\\\& 7 charts tests







```















\\\\---















\\\\## 10. Web Application Features Tour















1\\\\. \\\\\\\*\\\\\\\*Home / Landing Page (`/`):\\\\\\\*\\\\\\\*







\\\&#x20;  - High-impact aviation header showcasing the integrated `airport-hero.png` cover image.







\\\&#x20;  - Core statistics: FAA threshold, 4 trained algorithms, best model highlight, zero data leakage confirmation.







2\\\\. \\\\\\\*\\\\\\\*Interactive Power BI Dashboard (`/dashboard`):\\\\\\\*\\\\\\\*







\\\&#x20;  - Multi-dimensional slicers: Airline, Month, Day of Week, Origin Airport, Destination Airport, Delay Status.







\\\&#x20;  - Dynamic KPIs: Total Volume, Delayed Flights, On-Time Flights, Delay Percentage.







\\\&#x20;  - 8 interactive Plotly charts: Distribution Donut, Monthly Trend, Airline Comparison, Day of Week, Origin Hubs, Destination Hubs, Hourly Diurnal Curve, Distance vs Delay.







\\\&#x20;  - Dynamic Carrier Punctuality \\\\\\\& Volume Table that updates on filter change.







3\\\\. \\\\\\\*\\\\\\\*Flight Prediction Studio (`/predict`):\\\\\\\*\\\\\\\*







\\\&#x20;  - User-selectable algorithm across all 4 trained models.







\\\&#x20;  - Strict pre-departure parameters with input validation.







\\\&#x20;  - Output: Predicted Status (Delayed / On-Time), Delay Probability bar, Confidence Score, Risk level badge.







\\\&#x20;  - Feature Influence Chart: Interactive Plotly horizontal bar chart of feature weights.







\\\&#x20;  - Academic disclaimer note.







4\\\\. \\\\\\\*\\\\\\\*Model Comparison (`/models`):\\\\\\\*\\\\\\\*







\\\&#x20;  - Comparative performance matrix across Accuracy, Precision, Recall, F1, ROC-AUC, Training Time.







\\\&#x20;  - Interactive ROC Curves comparison chart.







\\\&#x20;  - Global Random Forest Feature Importance chart.







5\\\\. \\\\\\\*\\\\\\\*Historical Delay Reasons (`/delay-analysis`):\\\\\\\*\\\\\\\*







\\\&#x20;  - 7 interactive Plotly charts:







\\\&#x20;    1. Total delay minutes by reason (Bar chart)







\\\&#x20;    2. Number of flights affected by each reason (Bar chart)







\\\&#x20;    3. Percentage contribution of each recorded reason (Donut chart)







\\\&#x20;    4. Delay reasons by month (Stacked bar chart)







\\\&#x20;    5. Delay reasons by airline (Stacked horizontal bar chart)







\\\&#x20;    6. Delay reasons by origin airport (Stacked horizontal bar chart)







\\\&#x20;    7. Delay reasons by destination airport (Stacked horizontal bar chart)







\\\&#x20;  - Dynamic Delay Reason Impact Summary Table.







6\\\\. \\\\\\\*\\\\\\\*About \\\\\\\& Methodology (`/about`):\\\\\\\*\\\\\\\*







\\\&#x20;  - Comprehensive technical documentation, mathematical intuition, and FAA definitions.















\\\\---















\\\\## 11. Step-by-Step Windows PowerShell \\\\\\\& VS Code Setup















\\\\### Step 1: Open Terminal in Project Folder







```powershell







cd "c:\\\\\\\\Users\\\\\\\\pranj\\\\\\\\OneDrive\\\\\\\\Desktop\\\\\\\\flight"







```















\\\\### Step 2: Create \\\\\\\& Activate Virtual Environment (Optional but Recommended)







```powershell







python -m venv venv







.\\\\\\\\venv\\\\\\\\Scripts\\\\\\\\Activate.ps1







```















\\\\### Step 3: Install Required Dependencies







```powershell







pip install -r requirements.txt







```















\\\\### Step 4: Run Training \\\\\\\& Preprocessing Pipeline (Optional - Already Pre-Trained)







```powershell







python train\\\\\\\_pipeline.py







```















\\\\### Step 5: Start Flask Web Server







```powershell







python app.py







```







Open your browser and navigate to: \\\\\\\*\\\\\\\*`http://127.0.0.1:5000`\\\\\\\*\\\\\\\*















\\\\---















\\\\## 12. Running Automated Test Suite















Execute all 31 unit and integration tests:







```powershell







pytest







```







To run tests with detailed verbosity:







```powershell







pytest -v







```















\\\\---















\\\\## 13. Limitations \\\\\\\& Real-World Disclosures















1\\\\. \\\\\\\*\\\\\\\*Weather Forecast Granularity:\\\\\\\*\\\\\\\* The pre-departure models utilize historical seasonal month indicators and hub locations rather than live METAR Doppler radar radar data.







2\\\\. \\\\\\\*\\\\\\\*Air Traffic Control Flow Programs:\\\\\\\*\\\\\\\* Real-time Ground Delay Programs (GDP) instituted by the FAA Air Traffic Control System Command Center (ATCSCC) are dynamic tactical interventions that occur hours before wheels-up.







3\\\\. \\\\\\\*\\\\\\\*Imbalance Constraints:\\\\\\\*\\\\\\\* In commercial aviation, \\\\\\\~81% of flights operate on-time. Precision reflects this operational trade-off to maintain high recall on delayed flights.















\\\\---















\\\\## 14. Future Scope \\\\\\\& Production Roadmap















\\\\- Integration with live ADS-B flight radar tracking APIs.







\\\\- Extreme Gradient Boosting (XGBoost) and LightGBM model additions.







\\\\- Tail-number airframe turnaround route history tracking.







\\\\- Real-time NOAA National Weather Service airport METAR/TAF weather feeds.













