"""
Codveda Data Analytics Internship
Level 1 - Task 1: Data Cleaning and Preprocessing
"""

import numpy as np
import pandas as pd

from common import load_iris, load_stock, out

iris = load_iris()
stock = load_stock()

print("\n=== LEVEL 1, TASK 1: Data Cleaning & Preprocessing ===")

# Introduce artificial issues for demonstration
iris_dirty = iris.copy()
np.random.seed(42)
mask_rows = np.random.choice(iris_dirty.index, 10, replace=False)
iris_dirty.loc[mask_rows[:5], 'sepal_length'] = np.nan
iris_dirty.loc[mask_rows[5:], 'petal_width'] = np.nan
iris_dirty = pd.concat([iris_dirty, iris_dirty.iloc[:5]], ignore_index=True)
iris_dirty.loc[0:10, 'species'] = iris_dirty.loc[0:10, 'species'].str.upper()

print(f"Before cleaning - Shape: {iris_dirty.shape}, Missing: {iris_dirty.isnull().sum().sum()}, Duplicates: {iris_dirty.duplicated().sum()}")

# Step 1: Impute missing values with median
for col in ['sepal_length', 'petal_width']:
    iris_dirty[col].fillna(iris_dirty[col].median(), inplace=True)

# Step 2: Remove duplicates
iris_dirty.drop_duplicates(inplace=True)

# Step 3: Standardize categorical values
iris_dirty['species'] = iris_dirty['species'].str.lower().str.strip()

print(f"After cleaning - Shape: {iris_dirty.shape}, Missing: {iris_dirty.isnull().sum().sum()}")
print(f"Species: {iris_dirty['species'].unique()}")

# Clean stock data (handle missing via forward fill)
stock_clean = stock.sort_values(['symbol', 'date'])
stock_clean[['open','high','low','close','volume']] = stock_clean.groupby('symbol')[['open','high','low','close','volume']].ffill()
stock_clean.dropna(inplace=True)
print(f"Stock cleaned: {stock_clean.shape}")

iris_dirty.to_csv(out('iris_cleaned.csv'), index=False)
stock_clean.to_csv(out('stock_cleaned.csv'), index=False)
print("Task 1 outputs saved.")
