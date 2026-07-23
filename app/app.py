import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("../data/Student_performance_data _.csv")

print(df.head(3))
print(df.shape)
print(df.isnull())
print(df.isnull().sum())
print(df.isnull().sum().sum())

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

x = df[features]
y = df['GradeClass']

