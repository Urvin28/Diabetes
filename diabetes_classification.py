import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    recall_score,
    precision_score,
    average_precision_score,
    precision_recall_curve,
)
import xgboost as xgb
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\15512\Downloads\archive (4)\diabetes_dataset.csv")

leak_cols = [
    'diabetes_risk_score',
    'hba1c',
    'insulin_level',
    'diabetes_stage',
    'diagnosed_diabetes',
    'glucose_fasting',
    'glucose_postprandial'
]

X = df.drop(columns=leak_cols)
y = df['diagnosed_diabetes']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# identify categorical and numerical columns
cat_cols = [c for c in X_train.columns if X_train[c].dtype == 'object']
num_cols = [c for c in X_train.columns if c not in cat_cols]

# preprocessing: impute + scale numeric, one-hot encode categorical
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols),
    ],
    remainder='drop'
)

# pipeline with XGBoost classifier
base_clf = xgb.XGBClassifier(eval_metric='aucpr', random_state=42, verbosity=0, n_jobs=1)
pipeline = Pipeline([('preprocessor', preprocessor), ('clf', base_clf)])

# set up randomized search for AUPRC
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
param_dist = {
    'clf__n_estimators': [100, 200, 500],
    'clf__max_depth': [3, 5, 7],
    'clf__learning_rate': [0.01, 0.03, 0.1],
    'clf__subsample': [0.6, 0.8, 1.0],
    'clf__colsample_bytree': [0.6, 0.8, 1.0],
    'clf__scale_pos_weight': [scale_pos_weight],
}

y_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=5,
    scoring='average_precision',
    n_jobs=1,
    cv=cv,
    verbose=1,
    random_state=42,
    refit=True,
)

print('Starting RandomizedSearchCV (AUPRC) — reduced scope to be fast')
try:
    search.fit(X_train, y_train)
    print('Best params:', search.best_params_)
    best_pipeline = search.best_estimator_
except Exception as e:
    print('RandomizedSearchCV failed or was interrupted:', e)
    print('Falling back to fitting the pipeline with default parameters (fast).')
    pipeline.set_params(clf__scale_pos_weight=scale_pos_weight)
    pipeline.fit(X_train, y_train)
    best_pipeline = pipeline
y_prob = best_pipeline.predict_proba(X_test)[:, 1]

auprc = average_precision_score(y_test, y_prob)
roc = roc_auc_score(y_test, y_prob)
print(f'AUPRC (Average Precision): {auprc:.4f}')
print(f'ROC AUC: {roc:.4f}')

# Precision-recall curve
precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(8,6))
plt.plot(recall, precision, label=f'PR curve (AUPRC={auprc:.4f})', color='blue', lw=2)

# choose a threshold that gives recall >= 0.90 (if possible), else choose the one maximizing F1
thresholds = np.linspace(0.05, 0.95, 100)
best_t = 0.5
best_precision = 0.0
best_recall = 0.0
for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    r = recall_score(y_test, y_pred_t, pos_label=1)
    p = precision_score(y_test, y_pred_t, pos_label=1, zero_division=0)
    if r >= 0.90 and p > best_precision:
        best_precision = p
        best_recall = r
        best_t = t

if best_t == 0.5:
    # fallback: choose threshold that maximizes F1
    from sklearn.metrics import f1_score
    best_f1 = -1
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        f1 = f1_score(y_test, y_pred_t)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

plt.axvline(x=best_t, color='green', linestyle='--', label=f'Chosen threshold ({best_t:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.show()

# final classification report at chosen threshold
y_pred = (y_prob >= best_t).astype(int)
print(f'Chosen threshold: {best_t:.2f}')
print(classification_report(y_test, y_pred))


