# Mobile Usage Addiction Prediction

## Project Overview
Mobile Usage Addiction Prediction is a Machine Learning project designed to analyze mobile usage patterns and predict mobile addiction levels.

The project includes data preprocessing, feature selection, model training, hyperparameter tuning, experiment tracking, data versioning, data drift detection, and deployment using Streamlit and Docker.

## Objectives
- Analyze mobile usage behavior.
- Predict mobile addiction scores and categories.
- Compare and evaluate Machine Learning models.
- Track experiments using MLflow.
- Manage datasets and pipelines using DVC.
- Detect changes in input data using Evidently AI.
- Deploy the application using Streamlit and Docker.

## Technologies Used
- Python
- Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn
- MLflow
- DVC
- Evidently AI
- Streamlit
- Docker
- Git and GitHub

## Machine Learning Models

### Classification
- Logistic Regression
- Best Accuracy: 99.75%
- Cross-validation Accuracy: 99.31%

### Regression
- Random Forest Regressor
- Test R² Score: 97.12%
- Cross-validation R² Score: 95.65%
- MAE: 0.161889
- RMSE: 0.276781

## MLOps Implementation

### 1. MLflow
Used for experiment tracking and recording model performance.

### 2. DVC
Used for dataset versioning and pipeline management.

### 3. Data Drift Detection
Implemented using Evidently AI.

The drift report compares reference data with simulated current data for demonstration purposes.

Detected drifted features:
- Daily_Usage_Hours
- Screen_Time_Before_Bed

Overall dataset drift was not detected because the drifted feature share (11.765%) was below the configured threshold (50%).

Report location: `reports/drift/data_drift_report.html`

### 4. Docker
Created a Docker image and tested the application inside a Docker container.

### 5. Streamlit Deployment
The application is deployed using Streamlit Community Cloud.

**Live Application:**  
https://mobile-usage-addiction-prediction-ofqvofluqchwf55dj8rhzz.streamlit.app/

## Project Structure

```text
Mobile-Usage-Addiction-Prediction/
│
├── data/
├── models/
├── saved_models/
├── reports/
│   └── drift/
│       └── data_drift_report.html
├── src/
│   ├── classification.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── hyperparameter_tuning.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── regression.py
│   └── data_drift.py
│
├── app.py
├── dvc.yaml
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Priya-2527-2005/Mobile-Usage-Addiction-Prediction.git
cd Mobile-Usage-Addiction-Prediction
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Streamlit Application

```bash
streamlit run app.py
```

### 6. Run Data Drift Detection

```bash
python src/data_drift.py
```

The HTML report will be generated inside `reports/drift/`.

## Docker Execution

Build Docker image:

```bash
docker build -t mobile-addiction-prediction .
```

Run Docker container:

```bash
docker run -p 8501:8501 mobile-addiction-prediction
```

Open: http://localhost:8501

## Author
Priya Vasanthi Sudani

GitHub: https://github.com/Priya-2527-2005

LinkedIn: https://www.linkedin.com/in/sudani-priyasavanthi-08387a2aa/
