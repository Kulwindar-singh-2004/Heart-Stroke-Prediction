import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, mean_absolute_error, mean_squared_error, log_loss,
    f1_score, confusion_matrix
)

# -------------------------------
# TITLE
# -------------------------------
st.set_page_config(page_title="Stroke Prediction", layout="wide")
st.title("🧠 Advanced Stroke Prediction Dashboard")

# -------------------------------
# Load CSV file directly
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv('healthcare-dataset-stroke-data.csv')

df = load_data()

# -------------------------------
# Data Preprocessing
# -------------------------------
df.drop('id', axis=1, inplace=True)
df['bmi'] = df['bmi'].fillna(df['bmi'].mode()[0])
df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0})
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0, 'Other': 2})
df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0})
df['smoking_status'] = df['smoking_status'].map({
    'formerly smoked': 0, 'never smoked': 1, 'smokes': 2, 'Unknown': 3
})
df['work_type'] = df['work_type'].map({
    'Private': 0, 'Self-employed': 1, 'children': 2, 'Govt_job': 3, 'Never_worked': 4
})
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 12, 19, 30, 60, 100],
    labels=[0, 1, 2, 3, 4]
)
df.drop('age', axis=1, inplace=True)
df.rename(columns={'age_group': 'age'}, inplace=True)

# -------------------------------
# Layout: Sidebar + Main
# -------------------------------
with st.sidebar:
    st.header('📝 Predict Stroke for a New Patient')
    gender = st.selectbox('Gender', [0, 1, 2], format_func=lambda x: ['Female', 'Male', 'Other'][x])
    age = st.selectbox('Age Group', [0, 1, 2, 3, 4], format_func=lambda x: ['0-12', '13-19', '20-30', '31-60', '61+'][x])
    hypertension = st.selectbox('Hypertension', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    heart_disease = st.selectbox('Heart Disease', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    ever_married = st.selectbox('Ever Married', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    work_type = st.selectbox('Work Type', [0, 1, 2, 3, 4],
                             format_func=lambda x: ['Private', 'Self-employed', 'children', 'Govt_job', 'Never_worked'][x])
    Residence_type = st.selectbox('Residence Type', [0, 1], format_func=lambda x: 'Urban' if x == 1 else 'Rural')
    avg_glucose_level = st.slider('Avg Glucose Level', float(df['avg_glucose_level'].min()), float(df['avg_glucose_level'].max()), float(df['avg_glucose_level'].mean()))
    bmi = st.slider('BMI', float(df['bmi'].min()), float(df['bmi'].max()), float(df['bmi'].mean()))
    smoking_status = st.selectbox('Smoking Status', [0, 1, 2, 3], format_func=lambda x: ['formerly smoked', 'never smoked', 'smokes', 'Unknown'][x])

    user_input = [[
        gender, age, hypertension, heart_disease, ever_married,
        work_type, Residence_type, avg_glucose_level, bmi, smoking_status
    ]]

# -------------------------------
# Split Data
# -------------------------------
X = df.drop('stroke', axis=1)
y = df['stroke']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Train Models
# -------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=500),
    'SVM': SVC(),
    'Decision Tree': DecisionTreeClassifier(),
    'KNN': KNeighborsClassifier()
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=1)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    ll = log_loss(y_test, y_pred)

    results.append({
        'Model': name,
        'Accuracy': acc,
        'F1 Score': f1,
        'MAE': mae,
        'MSE': mse,
        'Log Loss': ll
    })

    predictions[name] = model.predict(df[X_columns], y)[0]

# -------------------------------
# Metrics Table
# -------------------------------
st.subheader('📈 Model Comparison Table')
results_df = pd.DataFrame(results).round(4)
st.dataframe(results_df, use_container_width=True)

# -------------------------------
# Altair Chart
# -------------------------------
st.subheader('📊 Accuracy Comparison')
chart = alt.Chart(results_df).mark_bar().encode(
    x='Model',
    y='Accuracy',
    color='Model',
    tooltip=['Model', 'Accuracy']
).properties(height=400)
st.altair_chart(chart, use_container_width=True)

# -------------------------------
# User Prediction Result
# -------------------------------
st.sidebar.header('🔮 Prediction Result')
st.sidebar.write(f"**Logistic Regression:** {'Stroke' if predictions['Logistic Regression'] else 'No Stroke'}")
st.sidebar.write(f"**SVM:** {'Stroke' if predictions['SVM'] else 'No Stroke'}")
st.sidebar.write(f"**Decision Tree:** {'Stroke' if predictions['Decision Tree'] else 'No Stroke'}")
st.sidebar.write(f"**KNN:** {'Stroke' if predictions['KNN'] else 'No Stroke'}")

# -------------------------------
# EDA Chart with Altair
# -------------------------------
st.subheader('🔍 Additional Insights')

eda_chart = alt.Chart(df).mark_circle(size=60).encode(
    x='avg_glucose_level',
    y='bmi',
    color=alt.Color('stroke:N', legend=alt.Legend(title="Stroke")),
    tooltip=['avg_glucose_level', 'bmi', 'stroke']
).properties(title="BMI vs Glucose Level colored by Stroke", height=400)
st.altair_chart(eda_chart, use_container_width=True)

# -------------------------------
# Raw Data Option
# -------------------------------
with st.expander('See Raw Data'):
    st.write(df.head())
