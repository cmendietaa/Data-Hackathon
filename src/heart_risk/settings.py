"""Project-wide constants for schema and labels."""

TARGET_COL = "Heart_Disease"
TARGET_POSITIVE = "Yes"
TARGET_NEGATIVE = "No"

YES_NO_COLS = ["Smoker", "Diabetic"]

CATEGORICAL_COLS = ["Gender", "Smoker", "Diabetic"]
NUMERIC_COLS = [
    "Age",
    "Height_cm",
    "Weight_kg",
    "BMI",
    "Daily_Steps",
    "Calories_Intake",
    "Hours_of_Sleep",
    "Heart_Rate",
    "Exercise_Hours_per_Week",
    "Alcohol_Consumption_per_Week",
    "Systolic_BP",
    "Diastolic_BP",
    "Pulse_Pressure",
]

DROP_COLS = ["ID", "Blood_Pressure"]
