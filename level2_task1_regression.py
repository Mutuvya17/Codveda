"""
Codveda Data Analytics Internship
Level 2 - Task 1: Regression Analysis
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import load_house, out, BOSTON_COLS

house = load_house()
boston_cols = BOSTON_COLS

print("\n=== LEVEL 2, TASK 1: Regression Analysis ===")

X = house.drop('MEDV', axis=1)
y = house['MEDV']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler_reg = StandardScaler()
X_train_sc = scaler_reg.fit_transform(X_train)
X_test_sc = scaler_reg.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_sc, y_train)
y_pred = lr.predict(X_test_sc)

print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")

coef_df = pd.DataFrame({'Feature': boston_cols[:-1], 'Coefficient': lr.coef_}).sort_values('Coefficient', key=abs, ascending=False)
print(f"Top 5 features:\n{coef_df.head(5).to_string(index=False)}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Level 2 - Task 1: Linear Regression (Boston House Prices)', fontsize=15, fontweight='bold')

axes[0,0].scatter(y_test, y_pred, alpha=0.6, color='#3498db', edgecolors='black', lw=0.3, s=50)
axes[0,0].plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()], 'r--', lw=2, label='Perfect Fit')
axes[0,0].set_title(f'Actual vs Predicted (R²={r2_score(y_test,y_pred):.3f})', fontweight='bold')
axes[0,0].set_xlabel('Actual'); axes[0,0].set_ylabel('Predicted'); axes[0,0].legend()

residuals = y_test - y_pred
axes[0,1].scatter(y_pred, residuals, alpha=0.6, color='#e74c3c', edgecolors='black', lw=0.3, s=50)
axes[0,1].axhline(0, color='black', linestyle='--', lw=1.5)
axes[0,1].set_title('Residual Plot', fontweight='bold'); axes[0,1].set_xlabel('Predicted'); axes[0,1].set_ylabel('Residual')

cs = coef_df.sort_values('Coefficient')
axes[1,0].barh(cs['Feature'], cs['Coefficient'], color=['#e74c3c' if v<0 else '#2ecc71' for v in cs['Coefficient']], edgecolor='black', lw=0.5)
axes[1,0].axvline(0, color='black', lw=1)
axes[1,0].set_title('Feature Coefficients (Standardized)', fontweight='bold'); axes[1,0].set_xlabel('Coefficient')

axes[1,1].hist(residuals, bins=25, color='#9b59b6', edgecolor='black', lw=0.5, alpha=0.8)
axes[1,1].axvline(residuals.mean(), color='red', linestyle='--', lw=2, label=f'Mean={residuals.mean():.2f}')
axes[1,1].set_title('Residual Distribution', fontweight='bold'); axes[1,1].set_xlabel('Residual'); axes[1,1].set_ylabel('Frequency'); axes[1,1].legend()

plt.tight_layout()
plt.savefig(out('L2_T1_Regression.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L2_T1_Regression.png")
