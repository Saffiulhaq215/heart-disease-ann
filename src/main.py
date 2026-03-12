from fastapi import FastAPI
import tensorflow as tf
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="Heart Disease Prediction Service")

# Load production artifacts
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

@app.post("/predict")
def predict(data: PatientData):
    # Convert input to array and scale it
    input_data = np.array([list(data.dict().values())])
    scaled_data = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(scaled_data)[0][0]
    result = "High Risk" if prediction > 0.5 else "Low Risk"
    
    return {
        "prediction_score": float(prediction),
        "diagnosis": result
    }