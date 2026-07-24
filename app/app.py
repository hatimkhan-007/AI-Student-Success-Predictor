import joblib
import numpy as np

from flask import Flask, render_template, request

# ============================
# Initialize Flask Application
# ============================

app = Flask(__name__)

# ============================
# Load the Trained Model
# ============================

# Load the trained Random Forest model.
model = joblib.load("model.pkl")

# Load the fitted StandardScaler.
scaler = joblib.load("scaler.pkl")

# ============================
# Home Route
# ============================

# Display the home page.
@app.route("/")
def home():
    return render_template("index.html")


# ============================
# Prediction Route
# ============================

@app.route("/predict", methods=["POST"])
def predict():

    # Get user input from the HTML form.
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

    # Create a feature array in the same order used during training.
    student = np.array([[
        age,
        gender,
        ethnicity,
        parental_education,
        study_time,
        absences,
        tutoring,
        parental_support,
        extracurricular,
        sports,
        music,
        volunteering,
        gpa
    ]])

    # Scale the user input using the saved scaler.
    student = scaler.transform(student)

    # Predict the student's grade class.
    prediction = model.predict(student)

    # Display the prediction on the web page.
    return render_template(
        "index.html",
        prediction=int(prediction[0])
    )


# ============================
# Run the Flask Application
# ============================

if __name__ == "__main__":
    app.run(
        debug=True
    )