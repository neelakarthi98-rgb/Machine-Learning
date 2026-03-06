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
    "customer_age": [25, 30, 35, 28, 40, 45, 50, 23, 29, 33, 38, 22,20],
    "previous_transactions": [5, 3, 6, 2, 10, 15, 20, 1, 4, 5, 7, 1,2]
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

