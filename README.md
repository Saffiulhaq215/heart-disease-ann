## 🚀 Key Engineering Features

### 1. Robust Preprocessing Pipeline
Artificial Neural Networks are sensitive to feature scales.  
This pipeline includes a **synchronized scaler**. The `StandardScaler` used during training is saved as a `.pkl` file and reloaded by the API. This ensures real time user inputs are transformed exactly the same way as the training data.

### 2. High Performance API
The model is served using **FastAPI**, which provides:

- **Automatic validation**  
  Uses **Pydantic** to ensure incoming patient data falls within valid clinical ranges.

- **Auto documentation**  
  Interactive Swagger UI available at `/docs`.

### 3. Containerization
The entire environment is packaged inside a **Docker image**.  
This removes environment specific issues and makes deployment simple and consistent.

---

## 🏃 How to Run

### Prerequisites

- Python installed
- Docker (optional)

### Installation and Execution

#### 1. Clone the repository
```bash
git clone <your-repository-url>
cd <repository-folder>