import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load Data (Using a standard dataset like UCI Heart Disease)
# For now, we assume data/heart.csv exists
df = pd.read_csv("data/heart.csv")
X = df.drop("target", axis=1)
y = df["target"]

# 2. Preprocessing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 3. Build ANN Architecture
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid') # Binary classification
])

# 4. Compile and Train
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train_scaled, y_train, epochs=50, batch_size=8, verbose=0)

# 5. Save Model and Scaler (Production Setup)
model.save("models/heart_model.h5")
joblib.dump(scaler, "models/scaler.pkl")
print("ANN Model and Scaler saved successfully.")