from fastapi import FastAPI
import tensorflow as tf
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="Heart Disease Prediction Service")

model = None
scaler = None


@app.on_event("startup")
def load_artifacts():
    global model, scaler
    model = tf.keras.models.load_model("models/heart_model.h5")
    scaler = joblib.load("models/scaler.pkl")


class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running"}


@app.post("/predict")
def predict(data: PatientData):

    input_data = np.array([list(data.dict().values())])
    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)[0][0]

    result = "High Risk" if prediction > 0.5 else "Low Risk"

    return {
        "prediction_score": float(prediction),
        "diagnosis": result
    }