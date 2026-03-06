# Step 1: Import Libraries
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Step 2: Create Sample Employee Data
data = {
    'experience': [2, 5, 1, 7, 3, 10, 4, 6, 8, 2],
    'projects_completed': [5, 20, 3, 25, 10, 40, 15, 22, 30, 6],
    'average_rating': [3.2, 4.5, 2.8, 4.8, 3.9, 4.9, 4.0, 4.3, 4.7, 3.0],
    'training_hours': [10, 40, 8, 50, 20, 60, 30, 45, 55, 12],
    'attendance_percentage': [85, 95, 80, 98, 88, 99, 92, 96, 97, 83]
}

df = pd.DataFrame(data)

# Step 3: Feature Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Step 4: Apply KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['Performance_Group'] = kmeans.fit_predict(scaled_data)

# Step 5: Display Results
print("\nEmployee Performance Groups:\n")
print(df)

# Step 6: Visualization (2 Features Example)
plt.scatter(df['experience'], df['projects_completed'], 
            c=df['Performance_Group'])
plt.xlabel("Experience")
plt.ylabel("Projects Completed")
plt.title("Employee Performance Clusters")
plt.show()