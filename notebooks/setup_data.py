import pandas as pd
import os

def download_data():
    # URL for the processed Cleveland dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    # Define column names based on UCI documentation
    columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
               "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    
    # Load data
    df = pd.read_csv(url, names=columns, na_values="?")
    
    # Clean missing values (UCI heart data often has '?' for missing)
    df = df.dropna()
    
    # Convert target to binary (UCI has 0-4, we want 0 or 1)
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    
    # Save to your data folder
    os.makedirs('data', exist_ok=True)
    df.to_csv("data/heart.csv", index=False)
    print("Data successfully prepared in data/heart.csv")

if __name__ == "__main__":
    download_data()