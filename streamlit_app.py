import streamlit as st
import requests

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/predict"

st.title("💓 Heart Disease Prediction Dashboard")
st.write("Enter patient clinical data below:")

# -------------------
# Patient Input Fields
# -------------------

age = st.slider("Age", 20, 100, 50)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 250, 120)
chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0,1])
restecg = st.selectbox("Resting ECG (0-2)", [0,1,2])
thalach = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina?", [0,1])
oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, step=0.1)
slope = st.selectbox("Slope of ST segment (0-2)", [0,1,2])
ca = st.selectbox("Number of major vessels colored by fluoroscopy (0-3)", [0,1,2,3])
thal = st.selectbox("Thalassemia (1-3)", [1,2,3])

# -------------------
# Send data to API
# -------------------
if st.button("Predict"):

    # Prepare payload
    data = {
        "age": age,
        "sex": 1 if sex=="Male" else 0,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    try:
        response = requests.post(API_URL, json=data)
        response.raise_for_status()  # Raise exception for HTTP errors
        result = response.json()

        st.subheader("Prediction Result")
        st.write(f"**Diagnosis:** {result['diagnosis']}")
        st.write(f"**Prediction Score:** {result['prediction_score']:.2f}")

    except requests.exceptions.RequestException as e:
        st.error(f"API error: {e}")