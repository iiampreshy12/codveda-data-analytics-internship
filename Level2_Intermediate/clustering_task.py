import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import  StandardScaler
from  sklearn.cluster import KMeans

# Load  data
df = pd.read_csv("1_iris.csv")

# Use only the numeric features for clustering (drop species - we're pretending we don't know it)
X = df.drop('species', axis=1)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method - find optimal number of clusters
inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method for Oprtimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.savefig('elbow_method.png')

# Apply KMeans with the optimal k
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to the dataframe
df['cluster'] = clusters

# Visualize the clusters in 2D (using petal length and width)
plt.figure()
sns.scatterplot(data=df, x='petal_length', y='petal_width', hue='cluster', palette='Set2')
plt.title('K-Means Clusters (k=3)')
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.savefig('clusters_scatter.png')
plt.show()

# Compare clusters to actual species (sanity check)
print(df.groupby(['cluster', 'species']).size())