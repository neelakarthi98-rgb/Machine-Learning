import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Create Sample Network Data
# -----------------------------
data = {
    'duration': [0, 0, 2, 3, 1, 0, 10, 12, 1, 0],
    'src_bytes': [491, 146, 232, 199, 420, 0, 9999, 12000, 300, 250],
    'dst_bytes': [0, 0, 8153, 420, 0, 0, 50, 100, 200, 150],
    'wrong_fragment': [0, 0, 0, 0, 0, 0, 3, 4, 0, 0],
    'urgent': [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# -----------------------------
# 2. Feature Scaling
# -----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# -----------------------------
# 3. Train Isolation Forest
# -----------------------------
model = IsolationForest(contamination=0.2, random_state=42)
model.fit(scaled_data)

# -----------------------------
# 4. Predict Anomalies
# -----------------------------
df['anomaly'] = model.predict(scaled_data)

# Convert output:
# -1 → Attack
#  1 → Normal
df['anomaly'] = df['anomaly'].map({1: 0, -1: 1})

print("\nResults:")
print(df)

# -----------------------------
# 5. Visualize
# -----------------------------
plt.scatter(df['src_bytes'], df['dst_bytes'], c=df['anomaly'])
plt.xlabel("Source Bytes")
plt.ylabel("Destination Bytes")
plt.title("Network Intrusion Detection")
plt.show()