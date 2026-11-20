"""
Codveda Data Analytics Internship
Level 1 - Task 3: Basic Data Visualization
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from common import load_iris, load_stock, load_churn, out, SP_COLORS

iris = load_iris()
stock = load_stock()
churn_train, churn_test = load_churn()
sp_colors = SP_COLORS

print("\n=== LEVEL 1, TASK 3: Basic Data Visualization ===")

churn = pd.concat([churn_train, churn_test], ignore_index=True)
churn['is_churn'] = churn['Churn'].map({True:1, False:0, 'True':1, 'False':0})

fig = plt.figure(figsize=(20, 16))
fig.suptitle('Level 1 - Task 3: Basic Data Visualization', fontsize=18, fontweight='bold')

# Bar plots
ax1 = fig.add_subplot(3, 3, 1)
sc = iris['species'].value_counts()
bars = ax1.bar(sc.index, sc.values, color=['#e74c3c','#2ecc71','#3498db'], edgecolor='black')
ax1.set_title('Species Count', fontweight='bold'); ax1.set_xlabel('Species'); ax1.set_ylabel('Count')
for b in bars: ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, str(int(b.get_height())), ha='center', fontweight='bold')

ax2 = fig.add_subplot(3, 3, 2)
cc = churn['Churn'].value_counts()
bars2 = ax2.bar(cc.index, cc.values, color=['#27ae60','#e74c3c'], edgecolor='black')
ax2.set_title('Churn Distribution', fontweight='bold'); ax2.set_xlabel('Churn'); ax2.set_ylabel('Count')
for b in bars2: ax2.text(b.get_x()+b.get_width()/2, b.get_height()+5, str(int(b.get_height())), ha='center', fontweight='bold')

ax3 = fig.add_subplot(3, 3, 3)
avg = iris.groupby('species')['petal_length'].mean()
bars3 = ax3.bar(avg.index, avg.values, color=['#e74c3c','#2ecc71','#3498db'], edgecolor='black')
ax3.set_title('Avg Petal Length by Species', fontweight='bold'); ax3.set_xlabel('Species'); ax3.set_ylabel('cm')
for b in bars3: ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{b.get_height():.2f}', ha='center', fontweight='bold')

# Line charts
ax4 = fig.add_subplot(3, 3, 4)
aapl = stock[stock['symbol']=='AAPL'].sort_values('date').tail(252)
ax4.plot(aapl['date'], aapl['close'], color='#3498db', lw=1.5, label='Close')
ax4.fill_between(aapl['date'], aapl['close'], alpha=0.2, color='#3498db')
ax4.set_title('AAPL Close Price (Last Year)', fontweight='bold'); ax4.set_xlabel('Date'); ax4.set_ylabel('Price ($)')
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=7)

ax5 = fig.add_subplot(3, 3, 5)
for sym, col in zip(['AAPL','MSFT','GOOG'],['#3498db','#e74c3c','#2ecc71']):
    d = stock[stock['symbol']==sym].sort_values('date').tail(252)
    if len(d) > 10:
        norm = d['close'] / d['close'].iloc[0] * 100
        ax5.plot(d['date'], norm, label=sym, color=col, lw=1.5)
ax5.set_title('Normalized Stock Prices', fontweight='bold'); ax5.set_xlabel('Date'); ax5.set_ylabel('Norm Price')
ax5.legend(); plt.setp(ax5.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=7)

ax6 = fig.add_subplot(3, 3, 6)
intl = churn.groupby('International plan')['is_churn'].mean() * 100
ax6.plot(intl.index, intl.values, 'o-', color='#e67e22', lw=2, markersize=10)
ax6.set_title('Churn % by International Plan', fontweight='bold'); ax6.set_xlabel('International Plan'); ax6.set_ylabel('Churn Rate (%)')

# Scatter plots
ax7 = fig.add_subplot(3, 3, 7)
for sp, grp in iris.groupby('species'):
    ax7.scatter(grp['sepal_length'], grp['sepal_width'], label=sp, color=sp_colors[sp], alpha=0.7, s=60, edgecolors='black', lw=0.4)
ax7.set_title('Sepal: Length vs Width', fontweight='bold'); ax7.set_xlabel('Sepal Length'); ax7.set_ylabel('Sepal Width'); ax7.legend(title='Species')

ax8 = fig.add_subplot(3, 3, 8)
for sp, grp in iris.groupby('species'):
    ax8.scatter(grp['petal_length'], grp['petal_width'], label=sp, color=sp_colors[sp], alpha=0.7, s=60, edgecolors='black', lw=0.4)
ax8.set_title('Petal: Length vs Width', fontweight='bold'); ax8.set_xlabel('Petal Length'); ax8.set_ylabel('Petal Width'); ax8.legend(title='Species')

ax9 = fig.add_subplot(3, 3, 9)
for cv, grp in churn.groupby('Churn'):
    color = '#e74c3c' if str(cv) == 'True' else '#2ecc71'
    ax9.scatter(grp['Total day minutes'], grp['Total day charge'], label=f'Churn={cv}', color=color, alpha=0.3, s=10)
ax9.set_title('Day Minutes vs Day Charge', fontweight='bold'); ax9.set_xlabel('Total Day Minutes'); ax9.set_ylabel('Total Day Charge'); ax9.legend()

plt.tight_layout()
plt.savefig(out('L1_T3_Visualization.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L1_T3_Visualization.png")
