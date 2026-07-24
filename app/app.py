import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# Column order/names must match exactly what train.py used
FEATURE_NAMES = [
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
    "GPA",
]

# Initialize Flask App
app = Flask(__name__)

# Load Trained Model & Scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# Home Page
@app.route("/")
def home():
    return render_template("index.html")

# About Page
@app.route("/about")
def about():
    return render_template("about.html")

# Working Page
@app.route("/working")
def working():
    return render_template("working.html")

# Contact Page
@app.route("/contact")
def contact():
    return render_template("contact.html")

# Prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get data from HTML form
        age = float(request.form["age"])
        gender = int(request.form["gender"])
        ethnicity = int(request.form["ethnicity"])
        parental_education = int(request.form["parental_education"])
        study_time = float(request.form["study_time"])
        absences = float(request.form["absences"])
        tutoring = int(request.form["tutoring"])
        parental_support = int(request.form["parental_support"])
        extracurricular = int(request.form["extracurricular"])
        sports = int(request.form["sports"])
        music = int(request.form["music"])
        volunteering = int(request.form["volunteering"])
        gpa = float(request.form["gpa"])

        # Create feature row
        student = pd.DataFrame([[
            age, gender, ethnicity, parental_education, study_time,
            absences, tutoring, parental_support, extracurricular,
            sports, music, volunteering, gpa
        ]], columns=FEATURE_NAMES)

        # Scale input
        student_scaled = scaler.transform(student)

        # Predict
        prediction = model.predict(student_scaled)
        predicted_class = int(prediction[0])

        # Grade mapping
        grade_map = {
            0: "A (Excellent)",
            1: "B (Good)",
            2: "C (Average)",
            3: "D (Below Average)",
            4: "F (Fail)"
        }
        
        result = grade_map.get(predicted_class, "Unknown")
        
        return render_template(
            "index.html",
            prediction=result,
            prediction_class=predicted_class
        )

    except Exception as e:
        print(f"Error: {e}")
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)