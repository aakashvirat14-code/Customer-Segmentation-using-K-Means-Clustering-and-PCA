import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data=pd.read_csv("C:\imagecon\Dataset\kmeans_customer_dataset.csv")
data

x=data.iloc[:,[1,2,3]].values
x

from sklearn.decomposition import PCA
pca=PCA(n_components=2)
x=pca.fit_transform(x)
x
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x=sc.fit_transform(x)

#elbow metthod
from sklearn.cluster import KMeans
wcss=[]
for i in range (1,20):
    k_means=KMeans(n_clusters=i,init="k-means++",random_state=0)
    k_means.fit(x)
    wcss.append(k_means.inertia_)
    
plt.figure(dpi=300)
plt.plot(range(1,20),wcss)
plt.show()

#model training
k_means=KMeans(n_clusters=5,init="k-means++",random_state=0)
y=k_means.fit_predict(x)

#check cluster assing
print(y[:20])
print(set(y))
from sklearn.metrics import silhouette_score

score = silhouette_score(x, y)
print("Silhouette Score:", score)

#visualize
plt.figure(dpi=500)
plt.scatter(x[:,0], x[:,1] )

plt.scatter(x[y==0,0],x[y==0,1],c="red",s=10,label="cluster 1")
plt.scatter(x[y==1,0],x[y==1,1],c="green",s=10,label="cluster 2")
plt.scatter(x[y==2,0],x[y==2,1],c="purple",s=10,label="cluster 3")
plt.scatter(x[y==3,0],x[y==3,1],c="black",s=10,label="cluster 4")
plt.scatter(x[y==4,0],x[y==4,1],c="orange",s=10,label="cluster 5")

plt.scatter(k_means.cluster_centers_[:,0],k_means.cluster_centers_[:,1],c="yellow",s=200,label="centroid")
plt.legend()
plt.show()
