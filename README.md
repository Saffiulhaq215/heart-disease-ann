# Heart Disease Prediction using ANN

This project predicts the risk of heart disease using an **Artificial Neural Network (ANN)**. It includes a **FastAPI backend** and a **Streamlit dashboard** for interactive predictions.

## 🚀 Features

- **ANN Model** trained on UCI Cleveland Heart Disease Dataset
- **FastAPI API** for predictions
- **Streamlit Dashboard** for interactive input and visualization
- Scaler `.pkl` and trained model `.h5` used for consistent preprocessing
- Docker-ready for deployment

## 📊 Dataset Features

- `age` – Age of patient
- `sex` – Gender (0: Female, 1: Male)
- `cp` – Chest pain type (0-3)
- `trestbps` – Resting blood pressure
- `chol` – Serum cholesterol
- `fbs` – Fasting blood sugar > 120 mg/dl
- `restecg` – Resting ECG results (0-2)
- `thalach` – Maximum heart rate achieved
- `exang` – Exercise induced angina (0: No, 1: Yes)
- `oldpeak` – ST depression induced by exercise
- `slope` – Slope of ST segment
- `ca` – Number of major vessels (0-3)
- `thal` – Thalassemia (1-3)

## 💻 How to Run

### 1. Clone the repo

```bash
git clone https://github.com/Saffiulhaq215/heart-disease-ann.git
cd heart-disease-ann