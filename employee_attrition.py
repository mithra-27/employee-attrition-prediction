import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# Title
st.title("👨‍💼 Employee Attrition Prediction System")

# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("HR_Employee_Attrition.csv")  # Change filename if needed
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.write(df.head())

# Data Preprocessing
df = df.drop(["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"], axis=1)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

# Split features & target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Handle imbalance using SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
st.subheader("✅ Model Accuracy")
st.write(f"Accuracy: {acc:.2f}")

# Confusion Matrix
st.subheader("📉 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
st.pyplot(fig)

# Feature Importance
st.subheader("📊 Feature Importance")
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

fig2, ax2 = plt.subplots()
importance.head(10).plot(kind='barh', ax=ax2)
ax2.set_title("Top 10 Important Features")
st.pyplot(fig2)

# -----------------------------
# Prediction Section
# -----------------------------
st.subheader("🔮 Predict Employee Attrition")

# User Inputs (example fields)
age = st.slider("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 50000, 10000)
job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 2)
years_at_company = st.slider("Years at Company", 0, 40, 5)

# Create input dataframe (match feature count)
input_data = np.zeros((1, X.shape[1]))
input_df = pd.DataFrame(input_data, columns=X.columns)

# Assign user values (modify based on dataset columns)
if "Age" in input_df.columns:
    input_df["Age"] = age
if "MonthlyIncome" in input_df.columns:
    input_df["MonthlyIncome"] = monthly_income
if "JobSatisfaction" in input_df.columns:
    input_df["JobSatisfaction"] = job_satisfaction
if "YearsAtCompany" in input_df.columns:
    input_df["YearsAtCompany"] = years_at_company

# Scale input
input_scaled = scaler.transform(input_df)

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Employee is likely to leave!")
        st.write("💡 Recommendation: Improve job satisfaction, salary, and work-life balance.")
    else:
        st.success("✅ Employee is likely to stay.")
        st.write("💡 Recommendation: Maintain current engagement strategies.")
