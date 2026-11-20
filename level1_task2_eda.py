"""
Codveda Data Analytics Internship
Level 1 - Task 2: Exploratory Data Analysis (EDA)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import load_iris, out, NUM_COLS, SP_COLORS

iris = load_iris()
num_cols = NUM_COLS
sp_colors = SP_COLORS

print("\n=== LEVEL 1, TASK 2: Exploratory Data Analysis ===")

num_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
print("Summary Statistics:")
print(iris.describe().round(3))
print(f"\nMode:\n{iris[num_cols].mode().iloc[0].round(3)}")
print(f"\nCorrelation Matrix:\n{iris[num_cols].corr().round(3)}")

fig, axes = plt.subplots(3, 4, figsize=(18, 14))
fig.suptitle('Level 1 - Task 2: EDA (Iris Dataset)', fontsize=16, fontweight='bold')
sp_colors = {'setosa': '#e74c3c', 'versicolor': '#2ecc71', 'virginica': '#3498db'}

for i, col in enumerate(num_cols):
    # Histograms
    for sp, grp in iris.groupby('species'):
        axes[0, i].hist(grp[col], alpha=0.7, label=sp, color=sp_colors[sp], bins=15, edgecolor='white')
    axes[0, i].set_title(f'Histogram: {col}', fontweight='bold')
    axes[0, i].legend(fontsize=7)
    # Boxplots
    data = [iris[iris['species']==s][col].values for s in ['setosa','versicolor','virginica']]
    bp = axes[1, i].boxplot(data, labels=['setosa','versicolor','virginica'], patch_artist=True)
    for patch, c in zip(bp['boxes'], ['#e74c3c','#2ecc71','#3498db']):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    axes[1, i].set_title(f'Boxplot: {col}', fontweight='bold')
    axes[1, i].tick_params(axis='x', rotation=15)

scatter_pairs = [('sepal_length','sepal_width'),('sepal_length','petal_length'),('petal_length','petal_width')]
for i, (x,y) in enumerate(scatter_pairs):
    for sp, grp in iris.groupby('species'):
        axes[2, i].scatter(grp[x], grp[y], label=sp, color=sp_colors[sp], alpha=0.7, s=40)
    axes[2, i].set_xlabel(x); axes[2, i].set_ylabel(y)
    axes[2, i].set_title(f'{x} vs {y}', fontweight='bold'); axes[2, i].legend(fontsize=7)

corr = iris[num_cols].corr()
im = axes[2, 3].imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
axes[2, 3].set_xticks(range(4)); axes[2, 3].set_yticks(range(4))
short = ['S.Len','S.Wid','P.Len','P.Wid']
axes[2, 3].set_xticklabels(short, rotation=45, fontsize=8)
axes[2, 3].set_yticklabels(short, fontsize=8)
for ii in range(4):
    for jj in range(4):
        axes[2,3].text(jj, ii, f'{corr.iloc[ii,jj]:.2f}', ha='center', va='center', fontsize=9, fontweight='bold')
plt.colorbar(im, ax=axes[2,3])
axes[2,3].set_title('Correlation Heatmap', fontweight='bold')

plt.tight_layout()
plt.savefig(out('L1_T2_EDA.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L1_T2_EDA.png")
