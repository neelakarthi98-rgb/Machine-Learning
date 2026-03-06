import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ----------------------------
# 1️⃣ Create Sample Dataset
# ----------------------------
data = {
    "amount": [100, 120, 130, 150, 200, 250, 300, 5000, 110, 140, 160, 7000,20000],
    "transaction_time": [10, 12, 14, 15, 18, 20, 22, 2, 11, 13, 16, 3,5],
    
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# ----------------------------
# 2️⃣ Feature Scaling
# ----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# ----------------------------
# 3️⃣ Train Isolation Forest Model
# ----------------------------
model = IsolationForest(
    n_estimators=100,
    contamination=0.15,  # 25% anomalies expected
    random_state=42
)

model.fit(scaled_data)

# ----------------------------
# 4️⃣ Predict Anomalies
# ----------------------------
df["anomaly"] = model.predict(scaled_data)

# Convert output:
# -1 = Anomaly
# 1 = Normal
df["anomaly"] = df["anomaly"].map({1: 0, -1: 1})

print("\nResults:")
print(df)

