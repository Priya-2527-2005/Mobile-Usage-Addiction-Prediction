
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_phone_addiction_dataset.csv"
REPORT_DIR = BASE_DIR / "reports" / "drift"

# Load reference dataset
reference_data = pd.read_csv(DATA_PATH)

# Select numerical input features (exclude target and identifier)
features = [
    "Age",
    "Daily_Usage_Hours",
    "Sleep_Hours",
    "Interllectual_Performance",
    "Social_Interactions",
    "Exercise_Hours",
    "Anxiety_Level",
    "Depression_Level",
    "Self_Esteem",
    "Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day",
    "Apps_Used_Daily",
    "Time_on_Social_Media",
    "Time_on_Gaming",
    "Time_on_Education",
    "Family_Communication",
    "Weekend_Usage_Hours"
]

reference_data = reference_data[features].copy()

# Create simulated current data for demonstration
current_data = reference_data.copy()

# Simulate a change in mobile usage patterns
current_data["Daily_Usage_Hours"] = (
    current_data["Daily_Usage_Hours"] * 1.25
)

current_data["Screen_Time_Before_Bed"] = (
    current_data["Screen_Time_Before_Bed"] * 1.20
)

# Generate data drift report
report = Report([
    DataDriftPreset()
])

result = report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Save HTML report
REPORT_DIR.mkdir(parents=True, exist_ok=True)

report_path = REPORT_DIR / "data_drift_report.html"
result.save_html(str(report_path))

print("Data Drift Detection completed!")
print(f"Report saved at: {report_path}")
print("Note: Current data is simulated for demonstration.")
