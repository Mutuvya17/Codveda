# Codveda Data Analytics Internship

Solutions to the Codveda Data Analytics internship tasks (Levels 1-3), one script per task.
The full write-up of methods and findings is in [`docs/Codveda_Data_Analytics_Report.md`](docs/Codveda_Data_Analytics_Report.md).

## Structure

| Script | Task | Output |
|---|---|---|
| `level1_task1_cleaning.py` | L1 T1 - Data cleaning & preprocessing | `iris_cleaned.csv`, `stock_cleaned.csv` |
| `level1_task2_eda.py` | L1 T2 - Exploratory data analysis | `L1_T2_EDA.png` |
| `level1_task3_visualization.py` | L1 T3 - Basic data visualization | `L1_T3_Visualization.png` |
| `level2_task1_regression.py` | L2 T1 - Regression analysis | `L2_T1_Regression.png` |
| `level2_task2_timeseries.py` | L2 T2 - Time series analysis | `L2_T2_TimeSeries.png` |
| `level2_task3_clustering.py` | L2 T3 - K-Means clustering | `L2_T3_Clustering.png` |
| `level3_task1_classification.py` | L3 T1 - Churn classification | `L3_T1_Classification.png` |
| `level3_task3_sentiment.py` | L3 T3 - NLP sentiment analysis | `L3_T3_Sentiment.png` |

`common.py` holds the shared dataset loaders and constants. All outputs are written to `outputs/`.

## Setup

```bash
pip install -r requirements.txt
```

Place the datasets in `data/`:

- `1__iris.xlsx`
- `2__Stock_Prices_Data_Set.xlsx`
- `3__Sentiment_dataset.xlsx`
- `4__house_Prediction_Data_Set.xlsx`
- `churn-bigml-80.xlsx`
- `churn-bigml-20.xlsx`

## Run

```bash
python level2_task3_clustering.py   # a single task
python run_all.py                   # everything
```
