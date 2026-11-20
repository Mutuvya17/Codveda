"""
Shared data loading and constants for the Codveda Data Analytics tasks.
Place the source datasets inside the data/ folder (see README).
"""
import os
import warnings
import pandas as pd

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_COLS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
SP_COLORS = {'setosa': '#e74c3c', 'versicolor': '#2ecc71', 'virginica': '#3498db'}
BOSTON_COLS = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
               'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']


def _path(name):
    return os.path.join(DATA_DIR, name)


def out(name):
    """Path inside the outputs/ folder."""
    return os.path.join(OUTPUT_DIR, name)


def load_iris():
    return pd.read_excel(_path('1__iris.xlsx'))


def load_stock():
    return pd.read_excel(_path('2__Stock_Prices_Data_Set.xlsx'))


def load_sentiment():
    return pd.read_excel(_path('3__Sentiment_dataset.xlsx'))


def load_house():
    """House dataset is stored space-separated in a single column."""
    df_raw = pd.read_excel(_path('4__house_Prediction_Data_Set.xlsx'), header=0)
    col = df_raw.columns[0]
    rows = [str(v).strip().split() for v in df_raw[col]]
    return (pd.DataFrame(rows, columns=BOSTON_COLS)
            .apply(pd.to_numeric, errors='coerce')
            .dropna())


def load_churn():
    train = pd.read_excel(_path('churn-bigml-80.xlsx'))
    test = pd.read_excel(_path('churn-bigml-20.xlsx'))
    return train, test
