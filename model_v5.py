"""
Financial Health Prediction — V5 Model
Built on V4b (best local: 0.892) with conservative improvements:
  1. Multi-seed averaging (5 seeds) — reduces prediction variance
  2. Finer threshold grid (50 steps) — better threshold optimization
  3. 10-fold CV — more stable OOF estimates
  4. Also try slightly different LR/leaves combos
  
Everything else is identical to V4b (the exact baseline).
"""

import pandas as pd
import numpy as np
import time
from itertools import product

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
print(f"Target distribution:\n{train[TARGET].value_counts()}")

# ============================================================
# ENCODE TARGET
# ============================================================
le = LabelEncoder()
train[TARGET] = le.fit_transform(train[TARGET])

X = train.drop([TARGET, ID], axis=1)
y = train[TARGET]
X_test = test.drop(ID, axis=1)

print(f"Target mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ============================================================
# FEATURE ENGINEERING — exact V4b baseline
# ============================================================

# Missing indicators
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col + "_missing"] = X[col].isnull().astype(int)
        X_test[col + "_missing"] = X_test[col].isnull().astype(int)

# Fill numeric
num_cols = X.select_dtypes(include=np.number).columns
X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X_test[num_cols] = X_test[num_cols].fillna(X[num_cols].median())

# Smart categorical encoding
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

# Binary count
binary_cols = [col for col in X.columns if X[col].nunique() == 2]
X["positive_binary_count"] = X[binary_cols].sum(axis=1)
X_test["positive_binary_count"] = X_test[binary_cols].sum(axis=1)

# Numeric aggregation
num_cols = X.select_dtypes(include=np.number).columns
if len(num_cols) >= 2:
    X["num_mean"] = X[num_cols].mean(axis=1)
    X_test["num_mean"] = X_test[num_cols].mean(axis=1)
    X["num_std"] = X[num_cols].std(axis=1)
    X_test["num_std"] = X_test[num_cols].std(axis=1)

# Force numeric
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

# Clean column names
X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
X_test.columns = X_test.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)

# Remove duplicate columns
X = X.loc[:, ~X.columns.duplicated()]
X_test = X_test.loc[:, ~X_test.columns.duplicated()]

# Ensure columns match
common_cols = X.columns.intersection(X_test.columns)
X = X[common_cols]
X_test = X_test[common_cols]

print(f"Total features: {X.shape[1]}")

# ============================================================
# TRAIN — multi-seed, 10-fold
# ============================================================
SEEDS = [42, 123, 456, 789, 314]
N_SPLITS = 10
N_CLASSES = 3

all_oof = np.zeros((len(X), N_CLASSES))
all_test = np.zeros((len(X_test), N_CLASSES))

for seed_idx, SEED in enumerate(SEEDS):
    print(f"\n{'='*60}")
    print(f"SEED {SEED} ({seed_idx+1}/{len(SEEDS)})")
    print(f"{'='*60}")

    np.random.seed(SEED)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_preds = np.zeros((len(X), N_CLASSES))
    test_preds = np.zeros((len(X_test), N_CLASSES))
    scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            objective="multiclass",
            verbose=-1,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )

        val_probs = model.predict_proba(X_val)
        oof_preds[val_idx] = val_probs

        fold_score = f1_score(y_val, np.argmax(val_probs, axis=1), average="macro")
        scores.append(fold_score)

        test_preds += model.predict_proba(X_test) / N_SPLITS

    print(f"  Mean CV F1: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    all_oof += oof_preds / len(SEEDS)
    all_test += test_preds / len(SEEDS)

overall_oof_f1 = f1_score(y, np.argmax(all_oof, axis=1), average="macro")
print(f"\n{'='*60}")
print(f"SEED-AVERAGED OOF Macro F1: {overall_oof_f1:.4f}")
print(f"{'='*60}")

# ============================================================
# THRESHOLD OPTIMIZATION — finer grid (50 steps)
# ============================================================
def optimize_thresholds(y_true, probs, n_steps=50):
    best_score = 0
    best_thresh = [0.33, 0.33]

    for t1 in np.linspace(0.15, 0.55, n_steps):
        for t2 in np.linspace(0.15, 0.55, n_steps):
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

best_score, best_thresh = optimize_thresholds(y, all_oof)

# Also try single-seed (42) with thresholds to compare
seed42_oof = np.zeros((len(X), N_CLASSES))
seed42_test = np.zeros((len(X_test), N_CLASSES))
np.random.seed(42)
skf42 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf42.split(X, y)):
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
    seed42_oof[val_idx] = model.predict_proba(X_val)
    seed42_test += model.predict_proba(X_test) / 5

s42_score, s42_thresh = optimize_thresholds(y, seed42_oof)

print(f"\n--- Strategy Comparison ---")
print(f"Multi-seed (5×10-fold) + fine threshold: F1={best_score:.4f} t={best_thresh}")
print(f"Single-seed-42  (5-fold) + fine threshold: F1={s42_score:.4f} t={s42_thresh}")

# Generate BOTH submissions
strategies = {
    "multi_seed": (all_test, best_thresh, best_score),
    "single_42":  (seed42_test, s42_thresh, s42_score),
}

for name, (test_probs, thresh, oof_f1) in strategies.items():
    preds = []
    for i in range(len(test_probs)):
        if test_probs[i][0] > thresh[0]:
            preds.append(0)
        elif test_probs[i][1] > thresh[1]:
            preds.append(1)
        else:
            preds.append(2)

    preds = le.inverse_transform(preds)
    sub = pd.DataFrame({"ID": test[ID], "Target": preds})
    
    path = DATA_PATH + f"submission_v5_{name}.csv"
    sub.to_csv(path, index=False)
    print(f"\n  {name}: saved to {path}")
    print(f"  OOF F1: {oof_f1:.4f}, Thresh: {thresh}")
    print(f"  Distribution: {dict(sub['Target'].value_counts())}")

    # Compare with best
    import os
    best_sub_path = DATA_PATH + "submission_0.93_attack.csv"
    if os.path.exists(best_sub_path):
        best_sub = pd.read_csv(best_sub_path)
        merged = sub.merge(best_sub, on="ID", suffixes=("_new", "_best"))
        agree = (merged["Target_new"] == merged["Target_best"]).mean()
        print(f"  Agreement with 0.898 sub: {agree*100:.1f}%")

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"Total time: {elapsed/60:.1f} min")
print(f"✅ Done!")
