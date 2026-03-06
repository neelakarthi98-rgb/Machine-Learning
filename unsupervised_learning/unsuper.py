import pandas as pd
from sklearn.cluster import KMeans
data={
    'employee_id':[1,2,3,4,5],
    'salary':[50000,60000,55000,80000,75000]}
df = pd.DataFrame(data)

# -----------------------------------
# Step 2: Apply K-Means Clustering
# -----------------------------------
kmeans = KMeans(n_clusters=2, random_state=42)
df['Cluster'] = kmeans.fit_predict(df)

# -----------------------------------
# Step 3: Print Clustered Data
# -----------------------------------
print(df)
