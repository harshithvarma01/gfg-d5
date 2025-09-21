# Customer Segmentation with Clustering 

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import scipy.cluster.hierarchy as sch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sns.set_style('whitegrid')

# Step 2: Load Dataset
# Replace 'Mall_Customers.csv' with your local path if needed
df = pd.read_csv("Mall_Customers.csv")
print("Dataset loaded successfully.")
print(df.head())

# Drop CustomerID as it's not needed
df.drop('CustomerID', axis=1, inplace=True)

# Step 3: EDA
# 3.1 Univariate Analysis
fig, axes = plt.subplots(1,3, figsize=(20,6))
sns.histplot(ax=axes[0], data=df, x='Age', kde=True, bins=20, hue='Genre').set_title('Age Distribution')
sns.histplot(ax=axes[1], data=df, x='Annual Income (k$)', kde=True, bins=20, hue='Genre').set_title('Annual Income Distribution')
sns.histplot(ax=axes[2], data=df, x='Spending Score (1-100)', kde=True, bins=20, hue='Genre').set_title('Spending Score Distribution')
plt.show()

# 3.2 Pairplot
sns.pairplot(df, vars=['Age','Annual Income (k$)','Spending Score (1-100)'], hue='Genre', diag_kind='kde')
plt.suptitle('Pair Plot of Customer Features', y=1.02)
plt.show()

# 3.3 3D Plot
fig = px.scatter_3d(df,
                    x='Annual Income (k$)',
                    y='Spending Score (1-100)',
                    z='Age',
                    color='Genre',
                    title='3D View of Customer Data')
fig.show()

# Step 4: Segmentation Model 1 - Income & Spending Score
X1 = df[['Annual Income (k$)','Spending Score (1-100)']]
scaler1 = StandardScaler()
X1_scaled = scaler1.fit_transform(X1)

# Elbow Method
wcss1 = []
for k in range(1,11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X1_scaled)
    wcss1.append(kmeans.inertia_)
plt.figure(figsize=(10,6))
plt.plot(range(1,11), wcss1, marker='o', linestyle='--')
plt.title('Elbow Method - Income & Spending')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# KMeans Clustering
kmeans1 = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
df['Income_Cluster'] = kmeans1.fit_predict(X1_scaled)

# Visualization
plt.figure(figsize=(12,8))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Income_Cluster', palette='viridis', s=100, alpha=0.8, edgecolor='black')
plt.title('Customer Segments by Income & Spending')
plt.legend(title='Cluster')
plt.show()

# Cluster Profiles
cluster_profiles1 = df.groupby('Income_Cluster')[['Age','Annual Income (k$)','Spending Score (1-100)']].mean().round(2)
cluster_profiles1['Size'] = df['Income_Cluster'].value_counts()
print("--- Income-Based Cluster Profiles ---")
print(cluster_profiles1)

# Step 5: Segmentation Model 2 - Age & Spending Score
X2 = df[['Age','Spending Score (1-100)']]
scaler2 = StandardScaler()
X2_scaled = scaler2.fit_transform(X2)

# Elbow Method
wcss2 = []
for k in range(1,11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X2_scaled)
    wcss2.append(kmeans.inertia_)
plt.figure(figsize=(10,6))
plt.plot(range(1,11), wcss2, marker='o', linestyle='--')
plt.title('Elbow Method - Age & Spending')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# KMeans Clustering
kmeans2 = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
df['Age_Cluster'] = kmeans2.fit_predict(X2_scaled)

# Visualization
plt.figure(figsize=(12,8))
sns.scatterplot(data=df, x='Age', y='Spending Score (1-100)',
                hue='Age_Cluster', palette='magma', s=100, alpha=0.8, edgecolor='black')
plt.title('Customer Segments by Age & Spending')
plt.legend(title='Cluster')
plt.show()

# Cluster Profiles
cluster_profiles2 = df.groupby('Age_Cluster')[['Age','Annual Income (k$)','Spending Score (1-100)']].mean().round(2)
cluster_profiles2['Size'] = df['Age_Cluster'].value_counts()
print("--- Age-Based Cluster Profiles ---")
print(cluster_profiles2)

# Step 6: Hierarchical Clustering (Optional)
plt.figure(figsize=(20,10))
dendrogram = sch.dendrogram(sch.linkage(X1_scaled, method='ward'))
plt.title('Dendrogram - Income & Spending')
plt.xlabel('Customers')
plt.ylabel('Euclidean Distances')
plt.axhline(y=6, color='r', linestyle='--')
plt.show()
