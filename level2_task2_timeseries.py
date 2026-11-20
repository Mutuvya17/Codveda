"""
Codveda Data Analytics Internship
Level 2 - Task 2: Time Series Analysis
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from common import load_stock, out

stock = load_stock()

print("\n=== LEVEL 2, TASK 2: Time Series Analysis ===")

stock['date'] = pd.to_datetime(stock['date'])
aapl = stock[stock['symbol']=='AAPL'].sort_values('date').copy()
aapl.set_index('date', inplace=True)
aapl_ts = aapl['close'].resample('D').ffill().dropna().iloc[-756:]

ma_7 = aapl_ts.rolling(7).mean()
ma_30 = aapl_ts.rolling(30).mean()
ma_90 = aapl_ts.rolling(90).mean()

aapl_weekly = aapl_ts.resample('W').mean().dropna()
decomp = seasonal_decompose(aapl_weekly, model='additive', period=52)

fig, axes = plt.subplots(3, 2, figsize=(18, 15))
fig.suptitle('Level 2 - Task 2: Time Series Analysis (AAPL)', fontsize=15, fontweight='bold')

axes[0,0].plot(aapl_ts.index, aapl_ts.values, color='#bdc3c7', lw=0.8, alpha=0.7, label='Daily')
axes[0,0].plot(ma_7.index, ma_7.values, color='#3498db', lw=1.5, label='7d MA')
axes[0,0].plot(ma_30.index, ma_30.values, color='#e74c3c', lw=2, label='30d MA')
axes[0,0].plot(ma_90.index, ma_90.values, color='#2ecc71', lw=2.5, label='90d MA')
axes[0,0].set_title('AAPL with Moving Averages', fontweight='bold'); axes[0,0].legend()
plt.setp(axes[0,0].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

vol_data = stock[stock['symbol']=='AAPL'].sort_values('date').tail(252)
axes[0,1].bar(vol_data['date'], vol_data['volume']/1e6, color='#9b59b6', alpha=0.7, width=0.8)
axes[0,1].set_title('AAPL Volume (Millions)', fontweight='bold')
plt.setp(axes[0,1].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

axes[1,0].plot(decomp.trend.index, decomp.trend.values, color='#e74c3c', lw=2)
axes[1,0].set_title('Trend Component', fontweight='bold')
plt.setp(axes[1,0].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

axes[1,1].plot(decomp.seasonal.index, decomp.seasonal.values, color='#2ecc71', lw=1.5)
axes[1,1].set_title('Seasonal Component', fontweight='bold')
plt.setp(axes[1,1].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

axes[2,0].plot(decomp.resid.index, decomp.resid.values, color='#e67e22', lw=1, alpha=0.8)
axes[2,0].axhline(0, color='black', linestyle='--', lw=1)
axes[2,0].set_title('Residual Component', fontweight='bold')
plt.setp(axes[2,0].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

roll_mean = aapl_ts.rolling(30).mean()
roll_std = aapl_ts.rolling(30).std()
axes[2,1].plot(aapl_ts.index, aapl_ts.values, color='#bdc3c7', lw=0.8, alpha=0.7, label='Price')
axes[2,1].plot(roll_mean.index, roll_mean.values, color='#3498db', lw=2, label='30d Mean')
axes[2,1].fill_between(roll_mean.index, roll_mean-2*roll_std, roll_mean+2*roll_std, alpha=0.2, color='#3498db', label='±2σ')
axes[2,1].set_title('Rolling Mean ± 2 Std Dev', fontweight='bold'); axes[2,1].legend()
plt.setp(axes[2,1].xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)

plt.tight_layout()
plt.savefig(out('L2_T2_TimeSeries.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L2_T2_TimeSeries.png")
