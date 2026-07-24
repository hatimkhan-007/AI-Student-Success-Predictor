import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Initialize the Random Forest Classifier model with 100 estimators and a random state for reproducibility
model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42
)

# Load the dataset
df = pd.read_csv("../data/Student_performance_data _.csv")

# Helps in data cleaning and understanding the data better
# print(df.head(3))
# print(df.shape)
# print(df.isnull())
# print(df.isnull().sum())
# print(df.isnull().sum().sum())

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

# Define the features (X) and target variable (y)
X = df[features]
y = df['GradeClass']

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y,
    test_size=0.2, 
    random_state=42
)

# Standardize the features
scaler = StandardScaler()

# Fit the scaler on the training data and transform both training and test data into standardized form
X_train = scaler.fit_transform(X_train)
# Transform the test data using the same scaler fitted on the training data
X_test = scaler.transform(X_test)

# Train the model on the training data
model.fit(
    X_train, 
    y_train
)

y_pred = model.predict(X_test)

# this is the predicted values of the test set
print(y_pred[:10])  # Print the first 10 predicted values

#these are the shapes of the dataframes
# print("X_test shape:", X_test.shape)
# print("y_test shape:", y_test.shape)
# print("X_train shape:", X_train.shape)
# print("y_train shape:", y_train.shape)
# print("df shape:", df.shape)

