"""
Financial Health Prediction — V6 Model
Built on V5b success (0.895 LB with 3-seed avg). 
Improvements:
  1. 7 seeds for more variance reduction
  2. Small hyperparameter grid (3 configs) — averaged together
  3. Exact V4b feature engineering + 15-step threshold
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
    try: X[col] = pd.to_numeric(X[col])
    except (ValueError, TypeError): pass
for col in X_test.columns:
    try: X_test[col] = pd.to_numeric(X_test[col])
    except (ValueError, TypeError): pass

X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
X_test.columns = X_test.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
X = X.loc[:, ~X.columns.duplicated()]
X_test = X_test.loc[:, ~X_test.columns.duplicated()]
common_cols = X.columns.intersection(X_test.columns)
X = X[common_cols]
X_test = X_test[common_cols]

print(f"Total features: {X.shape[1]}")

# ============================================================
# TRAIN — multi-config multi-seed ensemble
# ============================================================
SEEDS = [42, 123, 456, 789, 314, 2024, 1337]

# 3 slight hyperparameter variations around the baseline
CONFIGS = [
    # baseline
    {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 64, 
     "subsample": 0.8, "colsample_bytree": 0.8},
    # slightly deeper, slower LR
    {"n_estimators": 3000, "learning_rate": 0.02, "num_leaves": 48,
     "subsample": 0.8, "colsample_bytree": 0.8},
    # wider, more regularized
    {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 96,
     "subsample": 0.7, "colsample_bytree": 0.7},
]

N_SPLITS = 5
N_CLASSES = 3
total_runs = len(SEEDS) * len(CONFIGS)

all_oof = np.zeros((len(X), N_CLASSES))
all_test = np.zeros((len(X_test), N_CLASSES))

# Also track per-config results
config_oofs = [np.zeros((len(X), N_CLASSES)) for _ in CONFIGS]
config_tests = [np.zeros((len(X_test), N_CLASSES)) for _ in CONFIGS]

run = 0
for cfg_idx, cfg in enumerate(CONFIGS):
    for seed_idx, SEED in enumerate(SEEDS):
        run += 1
        np.random.seed(SEED)
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        oof_tmp = np.zeros((len(X), N_CLASSES))
        test_tmp = np.zeros((len(X_test), N_CLASSES))
        scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = lgb.LGBMClassifier(
                **cfg,
                random_state=SEED,
                objective="multiclass",
                verbose=-1,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      eval_metric="multi_logloss",
                      callbacks=[lgb.early_stopping(200, verbose=False)])

            oof_tmp[val_idx] = model.predict_proba(X_val)
            test_tmp += model.predict_proba(X_test) / N_SPLITS
            scores.append(f1_score(y_val, np.argmax(model.predict_proba(X_val), axis=1), average="macro"))

        config_oofs[cfg_idx] += oof_tmp / len(SEEDS)
        config_tests[cfg_idx] += test_tmp / len(SEEDS)

        all_oof += oof_tmp / total_runs
        all_test += test_tmp / total_runs

        print(f"  [{run}/{total_runs}] Config {cfg_idx+1}, Seed {SEED}: F1={np.mean(scores):.4f}")

# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================
def optimize_thresholds(y_true, probs):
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

# Evaluate all strategies
print(f"\n{'='*60}")
print("STRATEGY COMPARISON")
print(f"{'='*60}")

import os
best_sub = pd.read_csv(DATA_PATH + "submission_0.93_attack.csv")

strategies = {}

# 1. Full ensemble (all configs × all seeds)
score, thresh = optimize_thresholds(y, all_oof)
strategies["full_ensemble"] = (all_test, thresh, score)

# 2. Per-config ensembles
for i, cfg in enumerate(CONFIGS):
    score, thresh = optimize_thresholds(y, config_oofs[i])
    strategies[f"config{i+1}_7seed"] = (config_tests[i], thresh, score)

# 3. Best 2 configs blended
for i in range(len(CONFIGS)):
    for j in range(i+1, len(CONFIGS)):
        blend_oof = (config_oofs[i] + config_oofs[j]) / 2
        blend_test = (config_tests[i] + config_tests[j]) / 2
        score, thresh = optimize_thresholds(y, blend_oof)
        strategies[f"cfg{i+1}+{j+1}"] = (blend_test, thresh, score)

# Print and save all
results = []
for name, (test_probs, thresh, oof_f1) in sorted(strategies.items(), key=lambda x: -x[1][2]):
    preds = apply_threshold(test_probs, thresh, le)
    sub = pd.DataFrame({"ID": test[ID], "Target": preds})
    
    merged = sub.merge(best_sub, on="ID", suffixes=("_new", "_best"))
    agree = (merged["Target_new"] == merged["Target_best"]).mean()
    dist = sub["Target"].value_counts()
    
    print(f"\n{name}: OOF={oof_f1:.4f}, t={[round(t,3) for t in thresh]}")
    print(f"  Dist: L={dist.get('Low',0)} M={dist.get('Medium',0)} H={dist.get('High',0)}, Agreement: {agree*100:.1f}%")
    
    results.append((name, oof_f1, agree, sub, thresh))

# Save top 3 strategies
for rank, (name, oof_f1, agree, sub, thresh) in enumerate(results[:3]):
    path = DATA_PATH + f"submission_v6_{name}.csv"
    sub.to_csv(path, index=False)
    print(f"\n✅ Saved #{rank+1}: {path} (OOF={oof_f1:.4f}, Agreement={agree*100:.1f}%)")

elapsed = time.time() - start_time
print(f"\nTotal time: {elapsed/60:.1f} min")
print(f"✅ Done!")
