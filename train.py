import joblib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================
# Initialize the Random Forest Model
# ============================

# Create a Random Forest Classifier with 100 decision trees.
# random_state ensures the same results every time the code is executed.
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ============================
# Load the Dataset
# ============================

# Read the dataset from the CSV file.
df = pd.read_csv("../data/Student_performance_data _.csv")

# ============================
# Exploratory Data Analysis (EDA)
# ============================

# Display the first 3 rows of the dataset.
# print(df.head(3))

# Display the number of rows and columns.
# print(df.shape)

# Display missing values for each cell.
# print(df.isnull())

# Count missing values in each column.
# print(df.isnull().sum())

# Count the total number of missing values.
# print(df.isnull().sum().sum())

# ============================
# Feature Selection
# ============================

# List of input features used for prediction.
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

# Separate the input features (X) and target variable (y).
X = df[features]
y = df["GradeClass"]

# ============================
# Split the Dataset
# ============================

# Split the dataset into training (80%) and testing (20%) sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================
# Feature Scaling
# ============================

# Initialize the StandardScaler.
scaler = StandardScaler()

# Learn the scaling parameters from the training data
# and transform the training data.
X_train = scaler.fit_transform(X_train)

# Apply the same scaling parameters to the testing data.
X_test = scaler.transform(X_test)

# ============================
# Train the Model
# ============================

# Train the Random Forest model using the training data.
model.fit(
    X_train,
    y_train
)

# ============================
# Make Predictions
# ============================

# Predict the target values for the testing dataset.
y_pred = model.predict(X_test)

# Display the first 10 predicted values.
print("First 10 Predictions:")
print(y_pred[:10])

# ============================
# Model Evaluation
# ============================

# Calculate the overall accuracy.
accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("=" * 50)

# Generate the confusion matrix.
cm = confusion_matrix(
    y_test,
    y_pred
)

print("Confusion Matrix:")
print(cm)

# Display the confusion matrix as a heatmap.
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")

plt.show()

# Display precision, recall, F1-score, and support.
print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# Display the unique target classes.
print("Unique Grade Classes:")
print(df["GradeClass"].unique())

# Display the number of samples in each class.
print("\nGrade Class Distribution:")
print(df["GradeClass"].value_counts())

# ============================
# Feature Importance Analysis
# ============================

# Extract the importance score of each feature.
importance = model.feature_importances_

# Create a DataFrame containing feature names
# and their corresponding importance scores.
feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort features from highest to lowest importance.
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display the feature importance table.
print("\nFeature Importance:")
print(feature_importance_df)

# Visualize feature importance.
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance_df["Feature"],
    feature_importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance")

# Display the most important feature at the top.
plt.gca().invert_yaxis()

plt.show()

# ============================
# Save the Trained Model
# ============================

# Save the trained Random Forest model.
joblib.dump(
    model,
    "model.pkl"
)

# Save the fitted StandardScaler.
joblib.dump(
    scaler,
    "scaler.pkl"
)

print("=" * 50)
print("Model and Scaler Saved Successfully")
print("=" * 50)