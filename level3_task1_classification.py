"""
Codveda Data Analytics Internship
Level 3 - Task 1: Predictive Modeling (Churn Classification)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import load_churn, out

churn_train, churn_test = load_churn()

print("\n=== LEVEL 3, TASK 1: Classification - Churn Prediction ===")

def preprocess_churn(df):
    df = df.copy()
    le = LabelEncoder()
    for col in ['State', 'International plan', 'Voice mail plan']:
        df[col] = le.fit_transform(df[col].astype(str))
    df['Churn'] = df['Churn'].map({True:1, False:0, 'True':1, 'False':0})
    return df

train_cl = preprocess_churn(churn_train)
test_cl = preprocess_churn(churn_test)
feat_cols = [c for c in train_cl.columns if c != 'Churn']
X_tr, y_tr = train_cl[feat_cols], train_cl['Churn']
X_te, y_te = test_cl[feat_cols], test_cl['Churn']

scaler_clf = StandardScaler()
X_tr_sc = scaler_clf.fit_transform(X_tr)
X_te_sc = scaler_clf.transform(X_te)

models_clf = {
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}
results_clf = {}
for name, model in models_clf.items():
    model.fit(X_tr_sc, y_tr)
    y_pr = model.predict(X_te_sc)
    results_clf[name] = {
        'Accuracy': accuracy_score(y_te, y_pr),
        'Precision': precision_score(y_te, y_pr),
        'Recall': recall_score(y_te, y_pr),
        'F1': f1_score(y_te, y_pr),
        'y_pred': y_pr, 'model': model
    }
    print(f"{name} - Acc:{results_clf[name]['Accuracy']:.3f} F1:{results_clf[name]['F1']:.3f}")

# Grid search
gs = GridSearchCV(RandomForestClassifier(random_state=42),
                  {'n_estimators':[50,100],'max_depth':[5,10,None],'min_samples_split':[2,5]},
                  cv=5, scoring='f1', n_jobs=-1)
gs.fit(X_tr_sc, y_tr)
best_rf = gs.best_estimator_
y_best = best_rf.predict(X_te_sc)
print(f"Tuned RF - Best params: {gs.best_params_}")
print(f"Tuned RF - F1: {f1_score(y_te, y_best):.4f}")

fi_df = pd.DataFrame({'Feature':feat_cols,'Importance':best_rf.feature_importances_}).sort_values('Importance',ascending=False).head(10)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Level 3 - Task 1: Churn Classification', fontsize=15, fontweight='bold')

metrics = ['Accuracy','Precision','Recall','F1']
x = np.arange(len(metrics)); w = 0.25; cl = ['#3498db','#e74c3c','#2ecc71']
for i,(name,c) in enumerate(zip(list(results_clf.keys()),cl)):
    axes[0,0].bar(x+i*w, [results_clf[name][m] for m in metrics], w, label=name, color=c, edgecolor='black', lw=0.5, alpha=0.85)
axes[0,0].set_xticks(x+w); axes[0,0].set_xticklabels(metrics); axes[0,0].set_ylim(0,1.1)
axes[0,0].set_title('Model Comparison', fontweight='bold'); axes[0,0].legend(fontsize=8)

for i,(name,ax_pos) in enumerate(zip(list(results_clf.keys()),[(0,1),(0,2),(1,0)])):
    ax = axes[ax_pos]
    cm = confusion_matrix(y_te, results_clf[name]['y_pred'])
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['No Churn','Churn']); ax.set_yticklabels(['No Churn','Churn'])
    for ii in range(2):
        for jj in range(2):
            ax.text(jj,ii,str(cm[ii,jj]),ha='center',va='center',fontsize=14,fontweight='bold',
                   color='white' if cm[ii,jj]>cm.max()/2 else 'black')
    ax.set_title(f'CM: {name}', fontweight='bold'); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

axes[1,1].barh(fi_df['Feature'][::-1], fi_df['Importance'][::-1], color='#3498db', edgecolor='black', lw=0.5)
axes[1,1].set_title('Top 10 Feature Importances', fontweight='bold'); axes[1,1].set_xlabel('Importance')

cd = y_te.value_counts()
axes[1,2].pie(cd.values, labels=['No Churn','Churn'], autopct='%1.1f%%', colors=['#2ecc71','#e74c3c'],
              startangle=90, wedgeprops={'edgecolor':'black','linewidth':0.7})
axes[1,2].set_title('Churn Distribution (Test Set)', fontweight='bold')

plt.tight_layout()
plt.savefig(out('L3_T1_Classification.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L3_T1_Classification.png")
