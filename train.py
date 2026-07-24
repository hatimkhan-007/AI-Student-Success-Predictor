import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================
# Initialize the Random Forest Model
# ============================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ============================
# Load the Dataset
# ============================

df = pd.read_csv("data/Student_performance_data _.csv")

# ============================
# Feature Selection
# ============================

features = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
    "GPA"
]

X = df[features]
y = df["GradeClass"]

# ============================
# Split the Dataset
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# ============================
# Feature Scaling
# ============================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================
# Train the Model
# ============================

model.fit(X_train, y_train)

# ============================
# Make Predictions
# ============================

y_pred = model.predict(X_test)

# ============================
# Model Evaluation
# ============================

accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================
# Feature Importance Analysis
# ============================

importance = model.feature_importances_
feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})
feature_importance_df = feature_importance_df.sort_values(
    by="Importance", ascending=False
)

print("\nFeature Importance:")
print(feature_importance_df)

# ============================
# Save the Trained Model (Updated path)
# ============================

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("=" * 50)
print("Model and Scaler Saved Successfully")
print("=" * 50)