"""Run every task script in order."""
import runpy

SCRIPTS = [
    'level1_task1_cleaning.py',
    'level1_task2_eda.py',
    'level1_task3_visualization.py',
    'level2_task1_regression.py',
    'level2_task2_timeseries.py',
    'level2_task3_clustering.py',
    'level3_task1_classification.py',
    'level3_task3_sentiment.py',
]

for script in SCRIPTS:
    print(f'\n>>> {script}')
    runpy.run_path(script, run_name='__main__')
