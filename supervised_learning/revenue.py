import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np

# -----------------------------------
# Step 1: Create Sample Revenue Dataset
# -----------------------------------
data = {
    'Month': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Revenue': [20000, 25000, 27000, 32000, 36000, 42000, 48000, 52000, 55000, 60000]
}

df = pd.DataFrame(data)

# -----------------------------------
# Step 2: Define Features (X) and Target (y)
# -----------------------------------
X = df[['Month']]
y = df['Revenue']

# -----------------------------------
# Step 3: Split Data
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------------
# Step 4: Train Model
# -----------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------------
# Step 5: Make Predictions
# -----------------------------------
predictions = model.predict(X_test)

print("Actual Revenue:", list(y_test))
print("Predicted Revenue:", predictions)

# -----------------------------------
# Step 6: Predict New Expected Revenue
# -----------------------------------
new_month = np.array([[12]])   # Example: Month = 12
expected_revenue = model.predict(new_month)

print("\nIf Month is 12,")
print("Expected Revenue is:", expected_revenue[0])