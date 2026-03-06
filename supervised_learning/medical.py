# ===============================
# MEDICAL DIAGNOSIS PREDICTION
# ===============================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1️⃣ Load Dataset
# You can replace this with your own medical dataset CSV
df = pd.read_csv("diabetes.csv")

print("Dataset Preview:")
print(df.head())

# 2️⃣ Split Features & Target
X = df.drop("Outcome", axis=1)   # Features
y = df["Outcome"]                # Target (0 = No disease, 1 = Disease)

# 3️⃣ Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5️⃣ Prediction
y_pred = model.predict(X_test)

# 6️⃣ Evaluation
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7️⃣ Predict New Patient
new_patient = pd.DataFrame(
    [[6,148,72,35,0,33.6,0.627,50]],
    columns=X.columns
)
prediction = model.predict(new_patient)

if prediction[0] == 1:
    print("\n⚠ Patient Likely Has Diabetes")
else:
    print("\n✅ Patient Likely Healthy")