"""
Financial Health Prediction — V5b: Multi-seed averaging with exact baseline thresholds.
V4b is the best local (0.892). This adds ONLY multi-seed averaging
while keeping the exact same 15-step threshold grid and 5-fold CV.
"""

import pandas as pd
import numpy as np
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
import lightgbm as lgb

import warnings
warnings.filterwarnings("ignore")

DATA_PATH = "data/"
start_time = time.time()

# ============================================================
# LOAD DATA
# ============================================================
train = pd.read_csv(DATA_PATH + "Train.csv")
test = pd.read_csv(DATA_PATH + "Test.csv")
sample_sub = pd.read_csv(DATA_PATH + "SampleSubmission.csv")

TARGET = "Target"
ID = "ID"

print(f"Train: {train.shape}, Test: {test.shape}")

# ============================================================
# ENCODE TARGET
# ============================================================
le = LabelEncoder()
train[TARGET] = le.fit_transform(train[TARGET])

X = train.drop([TARGET, ID], axis=1)
y = train[TARGET]
X_test = test.drop(ID, axis=1)

# ============================================================
# FEATURE ENGINEERING — exact V4b baseline
# ============================================================
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col + "_missing"] = X[col].isnull().astype(int)
        X_test[col + "_missing"] = X_test[col].isnull().astype(int)

num_cols = X.select_dtypes(include=np.number).columns
X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X_test[num_cols] = X_test[num_cols].fillna(X[num_cols].median())

cat_cols = X.select_dtypes(include="object").columns
for col in cat_cols:
    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)
    if X[col].nunique() <= 5:
        dummies_train = pd.get_dummies(X[col], prefix=col)
        dummies_test = pd.get_dummies(X_test[col], prefix=col)
        dummies_test = dummies_test.reindex(columns=dummies_train.columns, fill_value=0)
        X = pd.concat([X.drop(columns=[col]), dummies_train], axis=1)
        X_test = pd.concat([X_test.drop(columns=[col]), dummies_test], axis=1)
    else:
        le_col = LabelEncoder()
        combined = pd.concat([X[col], X_test[col]])
        le_col.fit(combined)
        X[col] = le_col.transform(X[col])
        X_test[col] = le_col.transform(X_test[col])

binary_cols = [col for col in X.columns if X[col].nunique() == 2]
X["positive_binary_count"] = X[binary_cols].sum(axis=1)
X_test["positive_binary_count"] = X_test[binary_cols].sum(axis=1)

num_cols = X.select_dtypes(include=np.number).columns
if len(num_cols) >= 2:
    X["num_mean"] = X[num_cols].mean(axis=1)
    X_test["num_mean"] = X_test[num_cols].mean(axis=1)
    X["num_std"] = X[num_cols].std(axis=1)
    X_test["num_std"] = X_test[num_cols].std(axis=1)

for col in X.columns:
    try:
        X[col] = pd.to_numeric(X[col])
    except (ValueError, TypeError):
        pass
for col in X_test.columns:
    try:
        X_test[col] = pd.to_numeric(X_test[col])
    except (ValueError, TypeError):
        pass

X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
X_test.columns = X_test.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)

X = X.loc[:, ~X.columns.duplicated()]
X_test = X_test.loc[:, ~X_test.columns.duplicated()]

common_cols = X.columns.intersection(X_test.columns)
X = X[common_cols]
X_test = X_test[common_cols]

print(f"Total features: {X.shape[1]}")

# ============================================================
# STRATEGY 1: Single seed 42, 5-fold (exact V4b)
# ============================================================
print(f"\n{'='*60}")
print("STRATEGY 1: Single seed 42, 5-fold (exact V4b)")
print(f"{'='*60}")

np.random.seed(42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_s1 = np.zeros((len(X), 3))
test_s1 = np.zeros((len(X_test), 3))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=64,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        objective="multiclass", verbose=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
              eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(200, verbose=False)])
    
    oof_s1[val_idx] = model.predict_proba(X_val)
    test_s1 += model.predict_proba(X_test) / 5

    fold_score = f1_score(y_val, np.argmax(model.predict_proba(X_val), axis=1), average="macro")
    print(f"  Fold {fold+1}: {fold_score:.4f}")

# ============================================================
# STRATEGY 2: 3-seed avg, 5-fold each
# ============================================================
print(f"\n{'='*60}")
print("STRATEGY 2: 3-seed averaging, 5-fold each")
print(f"{'='*60}")

SEEDS = [42, 123, 456]
oof_s2 = np.zeros((len(X), 3))
test_s2 = np.zeros((len(X_test), 3))

for SEED in SEEDS:
    np.random.seed(SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_tmp = np.zeros((len(X), 3))
    test_tmp = np.zeros((len(X_test), 3))
    scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=64,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            objective="multiclass", verbose=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
        
        oof_tmp[val_idx] = model.predict_proba(X_val)
        test_tmp += model.predict_proba(X_test) / 5
        scores.append(f1_score(y_val, np.argmax(model.predict_proba(X_val), axis=1), average="macro"))
    
    print(f"  Seed {SEED}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    oof_s2 += oof_tmp / len(SEEDS)
    test_s2 += test_tmp / len(SEEDS)

# ============================================================
# THRESHOLD OPTIMIZATION — exact baseline 15-step grid
# ============================================================
def optimize_thresholds_15(y_true, probs):
    """Exact baseline threshold optimization: 15 steps."""
    best_score = 0
    best_thresh = [0.33, 0.33]
    for t1 in np.linspace(0.2, 0.5, 15):
        for t2 in np.linspace(0.2, 0.5, 15):
            preds = []
            for i in range(len(probs)):
                if probs[i][0] > t1:
                    preds.append(0)
                elif probs[i][1] > t2:
                    preds.append(1)
                else:
                    preds.append(2)
            score = f1_score(y_true, preds, average="macro")
            if score > best_score:
                best_score = score
                best_thresh = [t1, t2]
    return best_score, best_thresh

def apply_threshold(probs, thresh, le_obj):
    preds = []
    for i in range(len(probs)):
        if probs[i][0] > thresh[0]:
            preds.append(0)
        elif probs[i][1] > thresh[1]:
            preds.append(1)
        else:
            preds.append(2)
    return le_obj.inverse_transform(preds)

# Optimize for both strategies
s1_score, s1_thresh = optimize_thresholds_15(y, oof_s1)
s2_score, s2_thresh = optimize_thresholds_15(y, oof_s2)

print(f"\n{'='*60}")
print("RESULTS")
print(f"{'='*60}")
print(f"S1 (single seed 42): OOF F1={s1_score:.4f}, t={s1_thresh}")
print(f"S2 (3-seed avg):     OOF F1={s2_score:.4f}, t={s2_thresh}")

# Generate submissions for both
import os
best_sub_path = DATA_PATH + "submission_0.93_attack.csv"
best_sub = pd.read_csv(best_sub_path) if os.path.exists(best_sub_path) else None

for name, test_probs, thresh, oof_f1 in [
    ("s1_single42", test_s1, s1_thresh, s1_score),
    ("s2_3seed", test_s2, s2_thresh, s2_score),
]:
    preds = apply_threshold(test_probs, thresh, le)
    sub = pd.DataFrame({"ID": test[ID], "Target": preds})
    path = DATA_PATH + f"submission_v5b_{name}.csv"
    sub.to_csv(path, index=False)
    
    dist = dict(sub["Target"].value_counts())
    agree = ""
    if best_sub is not None:
        merged = sub.merge(best_sub, on="ID", suffixes=("_new", "_best"))
        agree = f", Agreement: {(merged['Target_new'] == merged['Target_best']).mean()*100:.1f}%"
    
    print(f"\n{name}: OOF={oof_f1:.4f}, t={thresh}")
    print(f"  Dist: {dist}{agree}")
    print(f"  Saved: {path}")

elapsed = time.time() - start_time
print(f"\nTotal time: {elapsed:.1f}s")
print(f"✅ Done!")
