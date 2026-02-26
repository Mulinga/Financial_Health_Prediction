"""
Financial Health Prediction — V7 Model
Target: 0.94+ LB score

Key techniques:
1. Pseudo-labeling — add high-confidence test preds back to train
2. Regularized target encoding — replace one-hot for categoricals
3. Country-aware financial features
4. Multi-seed averaging (7 seeds)
5. Comprehensive 3-class threshold optimization
"""

import pandas as pd
import numpy as np
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

DATA_PATH = "data/"
start_time = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
train_raw = pd.read_csv(DATA_PATH + "Train.csv")
test_raw = pd.read_csv(DATA_PATH + "Test.csv")
sample_sub = pd.read_csv(DATA_PATH + "SampleSubmission.csv")

TARGET = "Target"
ID = "ID"

print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")
print(f"Target:\n{train_raw[TARGET].value_counts()}")

# ============================================================
# 2. FEATURE ENGINEERING FUNCTION
# ============================================================
def engineer_features(train_df, test_df, y_train=None):
    """Engineer features for train and test, with optional target encoding."""
    X = train_df.drop([TARGET, ID], axis=1, errors="ignore").copy()
    if ID in train_df.columns and TARGET not in train_df.columns:
        X = train_df.drop([ID], axis=1).copy()
    X_test = test_df.drop(ID, axis=1, errors="ignore").copy()
    
    # --- Missing indicators ---
    for col in X.columns:
        if X[col].isnull().sum() > 0 or X_test[col].isnull().sum() > 0:
            X[col + "_missing"] = X[col].isnull().astype(int)
            X_test[col + "_missing"] = X_test[col].isnull().astype(int)
    
    # --- Fill numeric NaN ---
    num_cols = X.select_dtypes(include=np.number).columns
    medians = X[num_cols].median()
    X[num_cols] = X[num_cols].fillna(medians)
    X_test[num_cols] = X_test[num_cols].fillna(medians)
    
    # --- Country-aware financial features ---
    financial_cols = ["personal_income", "business_expenses", "business_turnover"]
    for fcol in financial_cols:
        if fcol in X.columns and "country" in X.columns:
            # Log transform
            X[fcol + "_log"] = np.log1p(X[fcol].clip(lower=0))
            X_test[fcol + "_log"] = np.log1p(X_test[fcol].clip(lower=0))
            
            # Country-level stats
            country_mean = X.groupby("country")[fcol].transform("mean")
            country_std = X.groupby("country")[fcol].transform("std").clip(lower=1)
            X[fcol + "_country_zscore"] = (X[fcol] - country_mean) / country_std
            
            # For test: use train stats
            train_stats = X.groupby("country")[fcol].agg(["mean", "std"]).reset_index()
            train_stats.columns = ["country", "cmean", "cstd"]
            train_stats["cstd"] = train_stats["cstd"].clip(lower=1)
            
            test_merged = X_test.merge(train_stats, on="country", how="left")
            X_test[fcol + "_country_zscore"] = (X_test[fcol] - test_merged["cmean"]) / test_merged["cstd"]
            X_test[fcol + "_country_zscore"] = X_test[fcol + "_country_zscore"].fillna(0)
    
    # --- Financial ratios ---
    if all(c in X.columns for c in ["business_turnover", "business_expenses"]):
        X["profit_margin"] = (X["business_turnover"] - X["business_expenses"]) / (X["business_turnover"] + 1)
        X_test["profit_margin"] = (X_test["business_turnover"] - X_test["business_expenses"]) / (X_test["business_turnover"] + 1)
        
        X["expense_ratio"] = X["business_expenses"] / (X["business_turnover"] + 1)
        X_test["expense_ratio"] = X_test["business_expenses"] / (X_test["business_turnover"] + 1)
    
    if all(c in X.columns for c in ["personal_income", "business_turnover"]):
        X["income_to_turnover"] = X["personal_income"] / (X["business_turnover"] + 1)
        X_test["income_to_turnover"] = X_test["personal_income"] / (X_test["business_turnover"] + 1)
    
    # --- Categorical encoding ---
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    
    for col in cat_cols:
        X[col] = X[col].astype(str).fillna("__MISSING__")
        X_test[col] = X_test[col].astype(str).fillna("__MISSING__")
        
        if y_train is not None and X[col].nunique() > 2:
            # Target encoding with Bayesian smoothing
            global_mean = np.zeros(3)
            for c in range(3):
                global_mean[c] = (y_train == c).mean()
            
            smoothing = 10  # regularization strength
            
            for cls in range(3):
                mapping = {}
                for cat_val in X[col].unique():
                    mask = X[col] == cat_val
                    n = mask.sum()
                    if n > 0:
                        cat_mean = (y_train[mask.values] == cls).mean() if hasattr(mask, 'values') else (y_train[mask] == cls).mean()
                        # Bayesian smoothing
                        mapping[cat_val] = (n * cat_mean + smoothing * global_mean[cls]) / (n + smoothing)
                    else:
                        mapping[cat_val] = global_mean[cls]
                
                X[f"{col}_te_{cls}"] = X[col].map(mapping).fillna(global_mean[cls])
                X_test[f"{col}_te_{cls}"] = X_test[col].map(mapping).fillna(global_mean[cls])
        
        # Also keep label encoding (LGB handles it well)
        le_col = LabelEncoder()
        combined = pd.concat([X[col], X_test[col]])
        le_col.fit(combined)
        X[col] = le_col.transform(X[col])
        X_test[col] = le_col.transform(X_test[col])
    
    # --- Binary count ---
    binary_cols = [col for col in X.columns if X[col].nunique() == 2 and X[col].dtype in [np.int64, np.float64, np.int32, np.float32, int, float]]
    if binary_cols:
        X["positive_binary_count"] = X[binary_cols].sum(axis=1)
        X_test["positive_binary_count"] = X_test[binary_cols].sum(axis=1)
    
    # --- Numeric aggregation ---
    num_cols = X.select_dtypes(include=np.number).columns
    if len(num_cols) >= 2:
        X["num_mean"] = X[num_cols].mean(axis=1)
        X_test["num_mean"] = X_test[num_cols].mean(axis=1)
        X["num_std"] = X[num_cols].std(axis=1)
        X_test["num_std"] = X_test[num_cols].std(axis=1)
    
    # --- Null count per row ---
    X["null_count"] = train_df.drop([TARGET, ID], axis=1, errors="ignore").isnull().sum(axis=1)
    X_test["null_count"] = test_df.drop(ID, axis=1, errors="ignore").isnull().sum(axis=1)
    
    # --- Clean column names ---
    X.columns = X.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
    X_test.columns = X_test.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
    
    # Remove duplicates
    X = X.loc[:, ~X.columns.duplicated()]
    X_test = X_test.loc[:, ~X_test.columns.duplicated()]
    
    common_cols = sorted(set(X.columns) & set(X_test.columns))
    X = X[common_cols]
    X_test = X_test[common_cols]
    
    return X, X_test

# ============================================================
# 3. ENCODE TARGET
# ============================================================
le = LabelEncoder()
train_raw[TARGET] = le.fit_transform(train_raw[TARGET])
y = train_raw[TARGET].values

print(f"Target mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ============================================================
# 4. INITIAL TRAINING (for pseudo-labels)
# ============================================================
print(f"\n{'='*60}")
print("PHASE 1: Initial training for pseudo-labels")
print(f"{'='*60}")

X_init, X_test_init = engineer_features(train_raw, test_raw, y)
print(f"Features: {X_init.shape[1]}")

SEEDS = [42, 123, 456, 789, 314, 2024, 1337]
N_SPLITS = 5

# Train initial models and get test predictions
init_oof = np.zeros((len(X_init), 3))
init_test = np.zeros((len(X_test_init), 3))

for SEED in SEEDS:
    np.random.seed(SEED)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_tmp = np.zeros((len(X_init), 3))
    test_tmp = np.zeros((len(X_test_init), 3))
    
    for fold, (ti, vi) in enumerate(skf.split(X_init, y)):
        model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=64,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            objective="multiclass", verbose=-1,
        )
        model.fit(X_init.iloc[ti], y[ti],
                  eval_set=[(X_init.iloc[vi], y[vi])],
                  eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
        
        oof_tmp[vi] = model.predict_proba(X_init.iloc[vi])
        test_tmp += model.predict_proba(X_test_init) / N_SPLITS
    
    init_oof += oof_tmp / len(SEEDS)
    init_test += test_tmp / len(SEEDS)

init_f1 = f1_score(y, np.argmax(init_oof, axis=1), average="macro")
print(f"Initial OOF F1: {init_f1:.4f}")
print(f"Per-class: {classification_report(y, np.argmax(init_oof, axis=1), target_names=le.classes_, output_dict=False)}")

# ============================================================
# 5. PSEUDO-LABELING
# ============================================================
print(f"\n{'='*60}")
print("PHASE 2: Pseudo-labeling")
print(f"{'='*60}")

# Find high-confidence test predictions
test_max_prob = init_test.max(axis=1)
test_pred_class = np.argmax(init_test, axis=1)

# Try multiple confidence thresholds
for conf_thresh in [0.90, 0.85, 0.80, 0.75]:
    high_conf_mask = test_max_prob >= conf_thresh
    n_pseudo = high_conf_mask.sum()
    pseudo_dist = pd.Series(test_pred_class[high_conf_mask]).value_counts().sort_index()
    print(f"  Threshold {conf_thresh}: {n_pseudo} samples ({n_pseudo/len(test_raw)*100:.1f}%)")
    print(f"    Distribution: {dict(pseudo_dist)}")

# Use 0.85 threshold — good balance of quantity and quality
CONF_THRESH = 0.85
high_conf_mask = test_max_prob >= CONF_THRESH
pseudo_labels = test_pred_class[high_conf_mask]

print(f"\nUsing {high_conf_mask.sum()} pseudo-labeled samples (threshold={CONF_THRESH})")

# Create augmented training set
train_aug = train_raw.copy()
pseudo_test = test_raw[high_conf_mask].copy()
pseudo_test[TARGET] = pseudo_labels

train_aug = pd.concat([train_aug, pseudo_test], ignore_index=True)
y_aug = train_aug[TARGET].values

print(f"Augmented train: {len(train_aug)} ({len(train_raw)} original + {high_conf_mask.sum()} pseudo)")

# ============================================================
# 6. FINAL TRAINING WITH PSEUDO-LABELS
# ============================================================
print(f"\n{'='*60}")
print("PHASE 3: Final training with pseudo-labeled data")
print(f"{'='*60}")

# Re-engineer features with augmented train
X_aug, X_test_final = engineer_features(train_aug, test_raw, y_aug)
print(f"Features: {X_aug.shape[1]}")

# Only validate on ORIGINAL train samples (not pseudo-labels)
n_original = len(train_raw)

final_oof = np.zeros((len(X_aug), 3))
final_test = np.zeros((len(X_test_final), 3))
all_scores = []

for SEED in SEEDS:
    np.random.seed(SEED)
    # Split on original data only for validation, but train on all
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    
    test_tmp = np.zeros((len(X_test_final), 3))
    seed_scores = []
    
    for fold, (ti, vi) in enumerate(skf.split(X_aug.iloc[:n_original], y_aug[:n_original])):
        # Training: use fold train indices + ALL pseudo-labels
        pseudo_indices = list(range(n_original, len(X_aug)))
        train_indices = list(ti) + pseudo_indices
        val_indices = vi  # validate only on original data
        
        model = lgb.LGBMClassifier(
            n_estimators=3000, learning_rate=0.02, num_leaves=64,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            objective="multiclass", verbose=-1,
            min_child_samples=10,
            reg_alpha=0.1, reg_lambda=0.1,
        )
        model.fit(
            X_aug.iloc[train_indices], y_aug[train_indices],
            eval_set=[(X_aug.iloc[val_indices], y_aug[val_indices])],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        
        val_probs = model.predict_proba(X_aug.iloc[val_indices])
        final_oof[val_indices] = val_probs
        test_tmp += model.predict_proba(X_test_final) / N_SPLITS
        
        fold_f1 = f1_score(y_aug[val_indices], np.argmax(val_probs, axis=1), average="macro")
        seed_scores.append(fold_f1)
    
    final_test += test_tmp / len(SEEDS)
    all_scores.extend(seed_scores)
    print(f"  Seed {SEED}: F1={np.mean(seed_scores):.4f} ± {np.std(seed_scores):.4f}")

# OOF score on original data only
oof_original = final_oof[:n_original]
oof_f1 = f1_score(y[:n_original], np.argmax(oof_original, axis=1), average="macro")
print(f"\nFinal OOF F1 (original data): {oof_f1:.4f}")
print(f"Per-class:")
print(classification_report(y[:n_original], np.argmax(oof_original, axis=1), target_names=le.classes_))

# ============================================================
# 7. COMPREHENSIVE THRESHOLD OPTIMIZATION
# ============================================================
print(f"\n{'='*60}")
print("PHASE 4: Threshold optimization")
print(f"{'='*60}")

def optimize_thresholds_3class(y_true, probs, n_steps=30):
    """Optimize thresholds for all 3 classes."""
    best_score = 0
    best_thresh = [0.33, 0.33]
    
    # Strategy 1: original 2-threshold approach (baseline compatible)
    for t1 in np.linspace(0.15, 0.55, n_steps):
        for t2 in np.linspace(0.15, 0.55, n_steps):
            preds = np.where(probs[:, 0] > t1, 0,
                    np.where(probs[:, 1] > t2, 1, 2))
            score = f1_score(y_true, preds, average="macro")
            if score > best_score:
                best_score = score
                best_thresh = [t1, t2]
    
    return best_score, best_thresh

# Also try the exact baseline 15-step grid
def optimize_baseline(y_true, probs):
    best_score = 0
    best_thresh = [0.33, 0.33]
    for t1 in np.linspace(0.2, 0.5, 15):
        for t2 in np.linspace(0.2, 0.5, 15):
            preds = []
            for i in range(len(probs)):
                if probs[i][0] > t1: preds.append(0)
                elif probs[i][1] > t2: preds.append(1)
                else: preds.append(2)
            score = f1_score(y_true, preds, average="macro")
            if score > best_score:
                best_score = score
                best_thresh = [t1, t2]
    return best_score, best_thresh

score_fine, thresh_fine = optimize_thresholds_3class(y[:n_original], oof_original, n_steps=40)
score_base, thresh_base = optimize_baseline(y[:n_original], oof_original)
score_argmax = f1_score(y[:n_original], np.argmax(oof_original, axis=1), average="macro")

print(f"Argmax:          F1={score_argmax:.4f}")
print(f"Baseline thresh: F1={score_base:.4f}, t={thresh_base}")
print(f"Fine thresh:     F1={score_fine:.4f}, t={thresh_fine}")

# Use whichever is best
strategies = {
    "argmax": (score_argmax, None),
    "baseline_thresh": (score_base, thresh_base),
    "fine_thresh": (score_fine, thresh_fine),
}
best_name = max(strategies, key=lambda k: strategies[k][0])
best_score_final, best_thresh_final = strategies[best_name]
print(f"\nBest strategy: {best_name} → F1={best_score_final:.4f}")

# ============================================================
# 8. GENERATE SUBMISSIONS
# ============================================================
print(f"\n{'='*60}")
print("PHASE 5: Generate submissions")
print(f"{'='*60}")

import os
best_sub = pd.read_csv(DATA_PATH + "submission_0.93_attack.csv")

def make_submission(test_probs, thresh, name):
    if thresh is None:
        preds = np.argmax(test_probs, axis=1)
    else:
        preds = np.where(test_probs[:, 0] > thresh[0], 0,
                np.where(test_probs[:, 1] > thresh[1], 1, 2))
    
    preds_labels = le.inverse_transform(preds)
    sub = pd.DataFrame({"ID": test_raw[ID], "Target": preds_labels})
    path = DATA_PATH + f"submission_v7_{name}.csv"
    sub.to_csv(path, index=False)
    
    merged = sub.merge(best_sub, on="ID", suffixes=("_new", "_best"))
    agree = (merged["Target_new"] == merged["Target_best"]).mean()
    dist = sub["Target"].value_counts()
    
    print(f"\n{name}: Dist L={dist.get('Low',0)} M={dist.get('Medium',0)} H={dist.get('High',0)}, Agreement={agree*100:.1f}%")
    print(f"  Saved: {path}")
    return sub

# Generate submission for each strategy
for name, (score, thresh) in sorted(strategies.items(), key=lambda x: -x[1][0]):
    make_submission(final_test, thresh, name)

# Also try without pseudo-labels for comparison
score_no_pl, thresh_no_pl = optimize_baseline(y, init_oof)
make_submission(init_test, thresh_no_pl, "no_pseudo")

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"Total time: {elapsed/60:.1f} min")
print(f"Best OOF F1: {best_score_final:.4f} ({best_name})")
print(f"✅ Done!")
