"""
Financial Health Prediction — V4 Model
Faithful reproduction of the 0.898 baseline + 3 safe tweaks.

Exact baseline pipeline:
  1. Raw data (NO Unicode cleaning)
  2. Missing indicators
  3. Fill numeric NaN with median
  4. One-hot (≤5 unique) + Label encode (>5 unique)
  5. positive_binary_count, num_mean, num_std
  6. Single LGBMClassifier (n_est=2000, lr=0.03, leaves=64)
  7. 5-fold StratifiedKFold, early_stopping
  8. Threshold optimization

3 safe tweaks:
  1. early_stopping 200 → 300
  2. threshold grid 15 → 50 steps
  3. 2-seed averaging (42, 123)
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
# 1. LOAD DATA — raw, no cleaning
# ============================================================
train = pd.read_csv(DATA_PATH + "Train.csv")
test = pd.read_csv(DATA_PATH + "Test.csv")
sample_sub = pd.read_csv(DATA_PATH + "SampleSubmission.csv")

TARGET = "Target"
ID = "ID"

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Target distribution:\n{train[TARGET].value_counts()}")

# ============================================================
# 2. ENCODE TARGET
# ============================================================
le = LabelEncoder()
train[TARGET] = le.fit_transform(train[TARGET])

X = train.drop([TARGET, ID], axis=1)
y = train[TARGET]
X_test = test.drop(ID, axis=1)

print(f"\nTarget mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ============================================================
# 3. FEATURE ENGINEERING — exactly like the baseline
# ============================================================

# Missing indicators
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col + "_missing"] = X[col].isnull().astype(int)
        X_test[col + "_missing"] = X_test[col].isnull().astype(int)

# Fill numeric NaN with median
num_cols = X.select_dtypes(include=np.number).columns
X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X_test[num_cols] = X_test[num_cols].fillna(X[num_cols].median())

# Smart categorical encoding
cat_cols = X.select_dtypes(include="object").columns

for col in cat_cols:
    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)

    if X[col].nunique() <= 5:
        # One-hot encode low-cardinality
        dummies_train = pd.get_dummies(X[col], prefix=col)
        dummies_test = pd.get_dummies(X_test[col], prefix=col)
        dummies_test = dummies_test.reindex(columns=dummies_train.columns, fill_value=0)

        X = pd.concat([X.drop(columns=[col]), dummies_train], axis=1)
        X_test = pd.concat([X_test.drop(columns=[col]), dummies_test], axis=1)
    else:
        # Label encode higher-cardinality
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

# Force all columns to numeric where possible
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

# Remove duplicate columns (Unicode variants can produce identical names)
X = X.loc[:, ~X.columns.duplicated()]
X_test = X_test.loc[:, ~X_test.columns.duplicated()]

# Ensure columns match
common_cols = X.columns.intersection(X_test.columns)
X = X[common_cols]
X_test = X_test[common_cols]

print(f"\nTotal features: {X.shape[1]}")

# ============================================================
# 4. TRAIN — LightGBM only, with 2-seed averaging (tweak #3)
# ============================================================
SEEDS = [42, 123]  # tweak #3: 2-seed averaging
N_SPLITS = 5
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
        print(f"\n  Fold {fold+1}/{N_SPLITS}")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Exact same model as baseline — NO class_weight
        model = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            objective="multiclass",
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(300)],  # tweak #1: 200 → 300
        )

        val_probs = model.predict_proba(X_val)
        oof_preds[val_idx] = val_probs

        fold_score = f1_score(y_val, np.argmax(val_probs, axis=1), average="macro")
        print(f"  Fold Macro F1: {fold_score:.4f}")
        scores.append(fold_score)

        test_preds += model.predict_proba(X_test) / N_SPLITS

    print(f"\n  Seed {SEED} Mean CV Macro F1: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    all_oof += oof_preds / len(SEEDS)
    all_test += test_preds / len(SEEDS)

overall_oof_f1 = f1_score(y, np.argmax(all_oof, axis=1), average="macro")
print(f"\n{'='*60}")
print(f"SEED-AVERAGED OOF Macro F1: {overall_oof_f1:.4f}")
print(f"{'='*60}")

# ============================================================
# 5. THRESHOLD OPTIMIZATION — finer grid (tweak #2)
# ============================================================
def optimize_thresholds(y_true, probs, n_steps=50):
    """Threshold optimization with finer grid."""
    best_score = 0
    best_thresh = [0.33, 0.33]

    for t1 in np.linspace(0.2, 0.5, n_steps):  # tweak #2: 15 → 50 steps
        for t2 in np.linspace(0.2, 0.5, n_steps):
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

print(f"\nArgmax OOF F1:     {overall_oof_f1:.4f}")
print(f"Optimized OOF F1:  {best_score:.4f}")
print(f"Best Thresholds:   {best_thresh}")

use_threshold = best_score > overall_oof_f1
print(f"\nUsing {'THRESHOLD' if use_threshold else 'ARGMAX'} strategy")

# ============================================================
# 6. GENERATE SUBMISSION
# ============================================================
if use_threshold:
    final_preds = []
    for i in range(len(all_test)):
        if all_test[i][0] > best_thresh[0]:
            final_preds.append(0)
        elif all_test[i][1] > best_thresh[1]:
            final_preds.append(1)
        else:
            final_preds.append(2)
    final_preds = le.inverse_transform(final_preds)
else:
    final_preds = le.inverse_transform(np.argmax(all_test, axis=1))

submission = pd.DataFrame({
    "ID": test[ID],
    "Target": final_preds
})

assert len(submission) == len(sample_sub), f"Length mismatch"
assert set(submission["Target"].unique()).issubset({"Low", "Medium", "High"})

output_path = DATA_PATH + "submission_v4.csv"
submission.to_csv(output_path, index=False)

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"SUBMISSION SAVED: {output_path}")
print(f"{'='*60}")
print(f"Time: {elapsed/60:.1f} min")
print(f"OOF Macro F1: {best_score:.4f}")
print(f"Thresholds: {best_thresh}")
print(f"\nPrediction distribution:")
print(submission["Target"].value_counts())

# Compare with best submission
import os
best_sub_path = DATA_PATH + "submission_0.93_attack.csv"
if os.path.exists(best_sub_path):
    best_sub = pd.read_csv(best_sub_path)
    merged = submission.merge(best_sub, on="ID", suffixes=("_v4", "_best"))
    agree = (merged["Target_v4"] == merged["Target_best"]).mean()
    print(f"\nAgreement with 0.898 submission: {agree*100:.1f}%")

print(f"\n✅ Done!")
