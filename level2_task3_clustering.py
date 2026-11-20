"""
Codveda Data Analytics Internship
Level 2 - Task 3: K-Means Clustering
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from common import load_iris, out, NUM_COLS, SP_COLORS

iris = load_iris()
num_cols = NUM_COLS
sp_colors = SP_COLORS

print("\n=== LEVEL 2, TASK 3: K-Means Clustering ===")

X_cl = iris[num_cols].values
scaler_cl = StandardScaler()
X_cl_sc = scaler_cl.fit_transform(X_cl)

inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_cl_sc).inertia_ for k in range(1,11)]
km = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = km.fit_predict(X_cl_sc)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_cl_sc)
print(f"Cluster sizes: {dict(pd.Series(labels).value_counts())}")
print(f"PCA explained variance: {pca.explained_variance_ratio_.round(3)}")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Level 2 - Task 3: K-Means Clustering (Iris)', fontsize=15, fontweight='bold')

axes[0,0].plot(range(1,11), inertias, 'bo-', lw=2, markersize=8)
axes[0,0].axvline(x=3, color='red', linestyle='--', lw=2, label='Optimal k=3')
axes[0,0].set_title('Elbow Method', fontweight='bold'); axes[0,0].set_xlabel('K'); axes[0,0].set_ylabel('Inertia'); axes[0,0].legend()

cl_colors = ['#e74c3c','#2ecc71','#3498db']
for c in range(3):
    mask = labels==c
    axes[0,1].scatter(X_pca[mask,0], X_pca[mask,1], c=cl_colors[c], label=f'Cluster {c}', alpha=0.7, s=60, edgecolors='black', lw=0.3)
cp = pca.transform(km.cluster_centers_)
axes[0,1].scatter(cp[:,0], cp[:,1], c='black', marker='*', s=300, zorder=5, label='Centroids')
axes[0,1].set_title('K-Means Clusters (PCA)', fontweight='bold'); axes[0,1].legend()

for sp, grp in iris.groupby('species'):
    idx = grp.index
    axes[0,2].scatter(X_pca[idx,0], X_pca[idx,1], c=sp_colors[sp], label=sp, alpha=0.7, s=60, edgecolors='black', lw=0.3)
axes[0,2].set_title('True Species (PCA)', fontweight='bold'); axes[0,2].legend()

for c in range(3):
    mask = labels==c
    axes[1,0].scatter(iris.iloc[mask]['sepal_length'], iris.iloc[mask]['sepal_width'], c=cl_colors[c], label=f'Cluster {c}', alpha=0.7, s=60)
axes[1,0].set_title('Sepal: Length vs Width', fontweight='bold'); axes[1,0].legend()

for c in range(3):
    mask = labels==c
    axes[1,1].scatter(iris.iloc[mask]['petal_length'], iris.iloc[mask]['petal_width'], c=cl_colors[c], label=f'Cluster {c}', alpha=0.7, s=60)
axes[1,1].set_title('Petal: Length vs Width', fontweight='bold'); axes[1,1].legend()

cluster_orig = pd.DataFrame(scaler_cl.inverse_transform(km.cluster_centers_), columns=num_cols)
x_b = np.arange(4); w = 0.25
for c in range(3):
    axes[1,2].bar(x_b+c*w, cluster_orig.iloc[c], w, label=f'Cluster {c}', color=cl_colors[c], edgecolor='black', lw=0.5)
axes[1,2].set_xticks(x_b+w); axes[1,2].set_xticklabels(['S.Len','S.Wid','P.Len','P.Wid'])
axes[1,2].set_title('Cluster Feature Means', fontweight='bold'); axes[1,2].legend()

plt.tight_layout()
plt.savefig(out('L2_T3_Clustering.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L2_T3_Clustering.png")
