"""
Financial Health Prediction — Improved Model
Target: Macro F1 ≥ 0.94 on Zindi LB (current: 0.89)

Key improvements over baseline:
1. Unicode normalization & dirty category merging
2. Advanced feature engineering (target encoding, ratios, ordinal, aggregates)
3. Multi-model ensemble (LightGBM + CatBoost + XGBoost)
4. Threshold optimization on OOF predictions
5. Auto GPU/CPU detection for any compute environment
"""

import pandas as pd
import numpy as np
import warnings
import unicodedata
import re
import subprocess
import shutil

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ============================================================
# 0. AUTO-DETECT COMPUTE RESOURCES
# ============================================================
def detect_gpu():
    """Detect if a CUDA-capable GPU is available."""
    # Method 1: Check via PyTorch (most reliable on Colab)
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  ✅ GPU detected via PyTorch: {gpu_name} ({gpu_mem:.1f} GB)")
            return True
    except ImportError:
        pass

    # Method 2: Check via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                print(f"  ✅ GPU detected via nvidia-smi: {result.stdout.strip()}")
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # Method 3: Check CuPy
    try:
        import cupy
        cupy.cuda.Device(0).compute_capability
        print("  ✅ GPU detected via CuPy")
        return True
    except Exception:
        pass

    return False


def detect_cpu_cores():
    """Detect number of CPU cores available."""
    import os
    cores = os.cpu_count() or 2
    return cores


print("="*60)
print("DETECTING COMPUTE RESOURCES")
print("="*60)

HAS_GPU = detect_gpu()
CPU_CORES = detect_cpu_cores()

if not HAS_GPU:
    print("  ℹ️  No GPU detected — using CPU")
print(f"  CPU cores: {CPU_CORES}")
print(f"  n_jobs: {CPU_CORES}")
print("="*60 + "\n")

# ============================================================
# 1. LOAD DATA
# ============================================================
DATA_PATH = "data/"
train = pd.read_csv(DATA_PATH + "Train.csv")
test = pd.read_csv(DATA_PATH + "Test.csv")
sample_sub = pd.read_csv(DATA_PATH + "SampleSubmission.csv")

TARGET = "Target"
ID = "ID"

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Target distribution:\n{train[TARGET].value_counts()}")

# ============================================================
# 2. DATA CLEANING — Unicode Normalization & Category Merging
# ============================================================
def normalize_text(val):
    """Normalize Unicode characters and standardize text values."""
    if pd.isna(val):
        return val
    if not isinstance(val, str):
        return val
    # Normalize Unicode (NFKD decomposes, then recompose)
    val = unicodedata.normalize("NFKC", val)
    # Replace common problematic characters
    val = val.replace("\u2019", "'")  # Right single quotation mark → apostrophe
    val = val.replace("\u2018", "'")  # Left single quotation mark → apostrophe
    val = val.replace("\u201c", '"')  # Left double quotation mark
    val = val.replace("\u201d", '"')  # Right double quotation mark
    val = val.replace("?", "'")      # Mojibake question mark (from corrupted encoding)
    # Normalize the invisible characters
    val = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff]', '', val)
    val = val.strip()
    return val

def clean_categories(df):
    """Clean and standardize all categorical columns."""
    df = df.copy()
    
    # Apply Unicode normalization to all object columns
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].apply(normalize_text)
    
    # Standardize "Don't know" variants across all columns
    dont_know_variants = [
        "Don't know", "Don't Know", "Don't know",
        "Don't know / doesn't apply", "Don't know / doesn't apply",
        "Don't know (Do not show)", "Do not know / N/A",
        " Do not know / N/A",  # leading space variant
    ]
    for col in obj_cols:
        if col in [ID, TARGET]:
            continue
        for variant in dont_know_variants:
            df[col] = df[col].replace(variant, "Dont_know")
    
    # Standardize "Used to have but don't have now" variants
    used_to_variants = [
        "Used to have but don't have now",
        "Used to have but don't have now",
    ]
    for col in obj_cols:
        if col in [ID, TARGET]:
            continue
        for variant in used_to_variants:
            df[col] = df[col].replace(variant, "Used_to_have")
    
    # Fix current_problem_cash_flow: "0" → "No"
    if "current_problem_cash_flow" in df.columns:
        df["current_problem_cash_flow"] = df["current_problem_cash_flow"].replace("0", "No")
    
    # Standardize other values
    for col in obj_cols:
        if col in [ID, TARGET]:
            continue
        df[col] = df[col].replace("Have now", "Have_now")
        df[col] = df[col].replace("Never had", "Never_had")
        df[col] = df[col].replace("Refused", "Dont_know")
        df[col] = df[col].replace("Don't know or N/A", "Dont_know")
    
    return df

train = clean_categories(train)
test = clean_categories(test)

print("\n✅ Data cleaning complete")
# Verify no more duplicates
for col in train.select_dtypes(include=["object", "string"]).columns:
    if col in [ID, TARGET]:
        continue
    nuniq = train[col].nunique()
    if nuniq <= 10:
        print(f"  {col}: {sorted(train[col].dropna().unique())}")


# ============================================================
# 3. ENCODE TARGET
# ============================================================
le_target = LabelEncoder()
train[TARGET] = le_target.fit_transform(train[TARGET])
# Mapping: High=0, Low=1, Medium=2
print(f"\nTarget mapping: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================
def engineer_features(train_df, test_df, target_col, id_col):
    """Comprehensive feature engineering pipeline."""
    
    y = train_df[target_col].copy()
    train_ids = train_df[id_col].copy()
    test_ids = test_df[id_col].copy()
    
    X = train_df.drop([target_col, id_col], axis=1).copy()
    X_test = test_df.drop(id_col, axis=1).copy()
    
    combined = pd.concat([X, X_test], axis=0, ignore_index=True)
    is_train = np.array([True]*len(X) + [False]*len(X_test))
    
    # --- Identify column types ---
    cat_cols = combined.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = combined.select_dtypes(include=np.number).columns.tolist()
    
    print(f"\nCategorical: {len(cat_cols)}, Numeric: {len(num_cols)}")
    
    # --- 4a. Missing value features ---
    combined["missing_count"] = combined.isnull().sum(axis=1)
    combined["missing_cat_count"] = combined[cat_cols].isnull().sum(axis=1)
    combined["missing_num_count"] = combined[num_cols].isnull().sum(axis=1)
    
    # Per-column missing indicators for high-missing columns
    high_miss_cols = [c for c in combined.columns if combined[c].isnull().mean() > 0.15]
    for col in high_miss_cols:
        combined[f"{col}_missing"] = combined[col].isnull().astype(int)
    
    # --- 4b. Financial ratio features ---
    eps = 1.0  # avoid division by zero
    
    if "business_turnover" in combined.columns and "business_expenses" in combined.columns:
        combined["turnover_expense_ratio"] = combined["business_turnover"] / (combined["business_expenses"] + eps)
        combined["profit_proxy"] = combined["business_turnover"] - combined["business_expenses"]
    
    if "personal_income" in combined.columns and "business_expenses" in combined.columns:
        combined["income_expense_ratio"] = combined["personal_income"] / (combined["business_expenses"] + eps)
    
    if "personal_income" in combined.columns and "business_turnover" in combined.columns:
        combined["income_turnover_ratio"] = combined["personal_income"] / (combined["business_turnover"] + eps)
    
    # Log transforms for monetary features (handle zeros/negatives)
    money_cols = ["personal_income", "business_expenses", "business_turnover"]
    for col in money_cols:
        if col in combined.columns:
            combined[f"{col}_log"] = np.log1p(combined[col].clip(lower=0))
    
    # Business age in total months
    if "business_age_years" in combined.columns:
        months = combined.get("business_age_months", 0)
        if isinstance(months, pd.Series):
            combined["total_business_months"] = combined["business_age_years"] * 12 + months.fillna(0)
        else:
            combined["total_business_months"] = combined["business_age_years"] * 12
    
    # --- 4c. Ordinal encoding for ordered categoricals ---
    ordinal_map = {
        "Never_had": 0,
        "Used_to_have": 1,
        "Have_now": 2,
        "Dont_know": -1,  # Treat as special
    }
    
    ordinal_cols = [
        "motor_vehicle_insurance", "has_mobile_money", "has_credit_card",
        "has_loan_account", "has_internet_banking", "has_debit_card",
        "medical_insurance", "funeral_insurance", "uses_friends_family_savings",
        "uses_informal_lender"
    ]
    
    for col in ordinal_cols:
        if col in combined.columns:
            combined[f"{col}_ordinal"] = combined[col].map(ordinal_map).fillna(-1)
    
    # --- 4d. Aggregate features ---
    # Count of financial products currently held
    have_now_cols = [c for c in ordinal_cols if c in combined.columns]
    combined["financial_products_count"] = 0
    for col in have_now_cols:
        combined["financial_products_count"] += (combined[col] == "Have_now").astype(int)
    
    # Count of products ever had (Have_now + Used_to_have)
    combined["financial_products_ever"] = 0
    for col in have_now_cols:
        combined["financial_products_ever"] += (combined[col].isin(["Have_now", "Used_to_have"])).astype(int)
    
    # Count of positive attitudes
    attitude_cols = [
        "attitude_stable_business_environment",
        "attitude_satisfied_with_achievement",
        "attitude_more_successful_next_year",
    ]
    combined["positive_attitudes"] = 0
    for col in attitude_cols:
        if col in combined.columns:
            combined["positive_attitudes"] += (combined[col] == "Yes").astype(int)
    
    # Count of "Yes" across all yes/no columns
    yes_no_cols = [c for c in cat_cols if set(combined[c].dropna().unique()).issubset({"Yes", "No"})]
    combined["yes_count"] = 0
    for col in yes_no_cols:
        combined["yes_count"] += (combined[col] == "Yes").astype(int)
    
    # Count of negative indicators
    combined["worried_shutdown"] = (combined.get("attitude_worried_shutdown", "") == "Yes").astype(int)
    combined["cant_afford_insurance"] = (combined.get("perception_cannot_afford_insurance", "") == "Yes").astype(int)
    combined["has_cash_flow_problem"] = (combined.get("current_problem_cash_flow", "") == "Yes").astype(int)
    combined["sourcing_money_problem"] = (combined.get("problem_sourcing_money", "") == "Yes").astype(int)
    combined["negative_indicators"] = (
        combined["worried_shutdown"] + combined["cant_afford_insurance"] +
        combined["has_cash_flow_problem"] + combined["sourcing_money_problem"]
    )
    
    # --- 4e. Country interaction features ---
    if "country" in combined.columns:
        for col in num_cols:
            if col in combined.columns:
                country_mean = combined.groupby("country")[col].transform("mean")
                country_std = combined.groupby("country")[col].transform("std").replace(0, 1)
                combined[f"{col}_country_zscore"] = (combined[col] - country_mean) / country_std
        
        # Country × key categorical combinations
        key_cats = ["keeps_financial_records", "has_insurance", "compliance_income_tax", "covid_essential_service"]
        for col in key_cats:
            if col in combined.columns:
                combined[f"country_{col}"] = combined["country"].astype(str) + "_" + combined[col].astype(str)
    
    # --- 4f. Frequency encoding for all categoricals ---
    cat_cols_updated = combined.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in cat_cols_updated:
        freq = combined[col].value_counts(normalize=True)
        combined[f"{col}_freq"] = combined[col].map(freq)
    
    # --- 4g. Label encoding for remaining categoricals ---
    cat_cols_final = combined.select_dtypes(include=["object", "string"]).columns.tolist()
    label_encoders = {}
    for col in cat_cols_final:
        le = LabelEncoder()
        combined[col] = combined[col].fillna("__MISSING__")
        combined[col] = le.fit_transform(combined[col].astype(str))
        label_encoders[col] = le
    
    # --- Fill remaining numeric NaNs ---
    num_cols_all = combined.select_dtypes(include=np.number).columns.tolist()
    for col in num_cols_all:
        if combined[col].isnull().any():
            combined[col] = combined[col].fillna(combined[col].median())
    
    # --- Clean feature names ---
    combined.columns = combined.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
    
    # --- Split back ---
    X_out = combined[is_train].reset_index(drop=True)
    X_test_out = combined[~is_train].reset_index(drop=True)
    
    print(f"Final features: {X_out.shape[1]}")
    
    return X_out, X_test_out, y, train_ids, test_ids


X, X_test, y, train_ids, test_ids = engineer_features(train, test, TARGET, ID)


# ============================================================
# 5. TARGET ENCODING (CV-safe)
# ============================================================
def target_encode_cv(X_train, X_test, y, cat_cols, n_splits=5, smooth=10):
    """Target encoding with CV regularization to prevent leakage."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    
    for col in cat_cols:
        if col not in X_train.columns:
            continue
        
        global_mean = y.mean()
        X_train[f"{col}_te"] = 0.0
        X_test[f"{col}_te"] = 0.0
        
        # For each class in multiclass
        for cls in sorted(y.unique()):
            y_binary = (y == cls).astype(float)
            global_cls_mean = y_binary.mean()
            
            col_te_name = f"{col}_te_cls{cls}"
            X_train[col_te_name] = 0.0
            test_te = np.zeros(len(X_test))
            
            for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y)):
                # Compute encoding from training fold
                tr_data = pd.DataFrame({col: X_train[col].iloc[tr_idx], "target": y_binary.iloc[tr_idx]})
                agg = tr_data.groupby(col)["target"].agg(["mean", "count"])
                
                # Smoothing
                smoothed = (agg["mean"] * agg["count"] + global_cls_mean * smooth) / (agg["count"] + smooth)
                
                # Apply to validation fold
                X_train.loc[X_train.index[val_idx], col_te_name] = X_train[col].iloc[val_idx].map(smoothed).fillna(global_cls_mean).values
                
                # Accumulate for test
                test_te += X_test[col].map(smoothed).fillna(global_cls_mean).values / n_splits
            
            X_test[col_te_name] = test_te
    
    return X_train, X_test

# Select original categorical columns for target encoding  
original_cat_cols = [
    "country", "attitude_stable_business_environment", "attitude_worried_shutdown",
    "compliance_income_tax", "perception_insurance_doesnt_cover_losses",
    "perception_cannot_afford_insurance", "motor_vehicle_insurance", "has_mobile_money",
    "current_problem_cash_flow", "has_cellphone", "owner_sex",
    "offers_credit_to_customers", "attitude_satisfied_with_achievement",
    "has_credit_card", "keeps_financial_records",
    "perception_insurance_companies_dont_insure_businesses_like_yours",
    "perception_insurance_important", "has_insurance", "covid_essential_service",
    "attitude_more_successful_next_year", "problem_sourcing_money",
    "marketing_word_of_mouth", "has_loan_account", "has_internet_banking",
    "has_debit_card", "future_risk_theft_stock", "medical_insurance",
    "funeral_insurance", "motivation_make_more_money",
    "uses_friends_family_savings", "uses_informal_lender"
]

# Filter to existing columns (some may have been renamed)
te_cols = [c for c in original_cat_cols if c in X.columns]
print(f"\nApplying target encoding to {len(te_cols)} columns...")
X, X_test = target_encode_cv(X, X_test, y, te_cols)
print(f"Features after target encoding: {X.shape[1]}")


# ============================================================
# 6. MULTI-MODEL ENSEMBLE WITH STRATIFIED CV
# ============================================================
N_SPLITS = 10
N_CLASSES = 3
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Storage
oof_lgb = np.zeros((len(X), N_CLASSES))
oof_xgb = np.zeros((len(X), N_CLASSES))
oof_cat = np.zeros((len(X), N_CLASSES))

test_lgb = np.zeros((len(X_test), N_CLASSES))
test_xgb = np.zeros((len(X_test), N_CLASSES))
test_cat = np.zeros((len(X_test), N_CLASSES))

scores_lgb, scores_xgb, scores_cat = [], [], []

print(f"\n{'='*60}")
print(f"Training {N_SPLITS}-Fold Ensemble (LightGBM + XGBoost + CatBoost)")
print(f"{'='*60}")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold+1}/{N_SPLITS} ---")
    
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # ---- LightGBM ----
    lgb_params = dict(
        n_estimators=3000,
        learning_rate=0.02,
        num_leaves=48,
        max_depth=7,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        objective="multiclass",
        class_weight="balanced",
        n_jobs=CPU_CORES,
        verbose=-1,
    )
    if HAS_GPU:
        lgb_params["device"] = "gpu"
        lgb_params["gpu_use_dp"] = False  # single precision is faster
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)],
    )
    oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
    test_lgb += lgb_model.predict_proba(X_test) / N_SPLITS
    score_lgb = f1_score(y_val, np.argmax(oof_lgb[val_idx], axis=1), average="macro")
    scores_lgb.append(score_lgb)
    
    # ---- XGBoost ----
    # Compute sample weights for balanced classes
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight("balanced", y_tr)
    
    xgb_params = dict(
        n_estimators=3000,
        learning_rate=0.02,
        max_depth=6,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        n_jobs=CPU_CORES,
        verbosity=0,
        early_stopping_rounds=150,
    )
    if HAS_GPU:
        xgb_params["device"] = "cuda"
    xgb_params["tree_method"] = "hist"
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        sample_weight=sample_weights,
        verbose=False,
    )
    oof_xgb[val_idx] = xgb_model.predict_proba(X_val)
    test_xgb += xgb_model.predict_proba(X_test) / N_SPLITS
    score_xgb = f1_score(y_val, np.argmax(oof_xgb[val_idx], axis=1), average="macro")
    scores_xgb.append(score_xgb)
    
    # ---- CatBoost ----
    cat_params = dict(
        iterations=3000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=3,
        random_seed=SEED,
        auto_class_weights="Balanced",
        eval_metric="TotalF1:average=Macro",
        use_best_model=True,
        early_stopping_rounds=150,
        verbose=0,
    )
    if HAS_GPU:
        cat_params["task_type"] = "GPU"
        cat_params["devices"] = "0"
    cat_model = CatBoostClassifier(**cat_params)
    cat_model.fit(
        X_tr, y_tr,
        eval_set=(X_val, y_val),
    )
    oof_cat[val_idx] = cat_model.predict_proba(X_val)
    test_cat += cat_model.predict_proba(X_test) / N_SPLITS
    score_cat = f1_score(y_val, np.argmax(oof_cat[val_idx], axis=1), average="macro")
    scores_cat.append(score_cat)
    
    print(f"  LGB: {score_lgb:.4f} | XGB: {score_xgb:.4f} | CAT: {score_cat:.4f}")

print(f"\n{'='*60}")
print(f"Mean CV Scores:")
print(f"  LightGBM:  {np.mean(scores_lgb):.4f} ± {np.std(scores_lgb):.4f}")
print(f"  XGBoost:   {np.mean(scores_xgb):.4f} ± {np.std(scores_xgb):.4f}")
print(f"  CatBoost:  {np.mean(scores_cat):.4f} ± {np.std(scores_cat):.4f}")


# ============================================================
# 7. ENSEMBLE WEIGHT OPTIMIZATION
# ============================================================
def optimize_ensemble_weights(oof_list, y_true, steps=50):
    """Find optimal weights for ensemble via fine grid search."""
    best_score = 0
    best_weights = None
    
    for w1 in np.linspace(0, 1, steps):
        for w2 in np.linspace(0, 1 - w1, steps):
            w3 = 1 - w1 - w2
            if w3 < 0:
                continue
            
            blended = w1 * oof_list[0] + w2 * oof_list[1] + w3 * oof_list[2]
            preds = np.argmax(blended, axis=1)
            score = f1_score(y_true, preds, average="macro")
            
            if score > best_score:
                best_score = score
                best_weights = (w1, w2, w3)
    
    return best_score, best_weights

print("\nOptimizing ensemble weights...")
ensemble_score, weights = optimize_ensemble_weights([oof_lgb, oof_xgb, oof_cat], y)
print(f"Best ensemble score: {ensemble_score:.4f}")
print(f"Best weights (LGB, XGB, CAT): ({weights[0]:.2f}, {weights[1]:.2f}, {weights[2]:.2f})")

# Blend OOF and test predictions
oof_blend = weights[0] * oof_lgb + weights[1] * oof_xgb + weights[2] * oof_cat
test_blend = weights[0] * test_lgb + weights[1] * test_xgb + weights[2] * test_cat


# ============================================================
# 8. THRESHOLD OPTIMIZATION
# ============================================================
def optimize_thresholds_fine(y_true, probs, n_steps=50):
    """Fine-grained threshold optimization for multiclass."""
    best_score = 0
    best_thresh = [0.33, 0.33]
    
    for t0 in np.linspace(0.05, 0.8, n_steps):
        for t1 in np.linspace(0.05, 0.8, n_steps):
            preds = []
            for i in range(len(probs)):
                if probs[i][0] > t0:
                    preds.append(0)
                elif probs[i][1] > t1:
                    preds.append(1)
                else:
                    preds.append(2)
            
            score = f1_score(y_true, preds, average="macro")
            if score > best_score:
                best_score = score
                best_thresh = [t0, t1]
    
    return best_score, best_thresh

print("\nOptimizing decision thresholds...")
optimized_score, best_thresh = optimize_thresholds_fine(y, oof_blend)
print(f"Optimized Macro F1: {optimized_score:.4f}")
print(f"Best thresholds: {best_thresh}")

# Also compare with simple argmax
argmax_score = f1_score(y, np.argmax(oof_blend, axis=1), average="macro")
print(f"Argmax Macro F1: {argmax_score:.4f}")

# Use threshold if better, otherwise argmax
use_threshold = optimized_score > argmax_score
print(f"\nUsing {'threshold' if use_threshold else 'argmax'} strategy for final predictions")


# ============================================================
# 9. GENERATE SUBMISSION
# ============================================================
if use_threshold:
    final_preds = []
    for i in range(len(test_blend)):
        if test_blend[i][0] > best_thresh[0]:
            final_preds.append(0)
        elif test_blend[i][1] > best_thresh[1]:
            final_preds.append(1)
        else:
            final_preds.append(2)
    final_preds = np.array(final_preds)
else:
    final_preds = np.argmax(test_blend, axis=1)

final_labels = le_target.inverse_transform(final_preds)

submission = pd.DataFrame({
    "ID": test_ids,
    "Target": final_labels
})

# Validate submission format
assert len(submission) == len(sample_sub), f"Length mismatch: {len(submission)} vs {len(sample_sub)}"
assert set(submission["Target"].unique()).issubset({"Low", "Medium", "High"}), "Invalid target values"

output_path = DATA_PATH + "submission_improved.csv"
submission.to_csv(output_path, index=False)

print(f"\n{'='*60}")
print(f"SUBMISSION SAVED: {output_path}")
print(f"{'='*60}")
print(f"\nCompute used: {'GPU 🚀' if HAS_GPU else 'CPU'}")
print(f"\nPrediction distribution:")
print(submission["Target"].value_counts())
print(f"\nTrain distribution for comparison:")
print(le_target.inverse_transform(y).tolist().count("Low"), "Low")
print(le_target.inverse_transform(y).tolist().count("Medium"), "Medium")
print(le_target.inverse_transform(y).tolist().count("High"), "High")

print(f"\n✅ Done! Upload {output_path} to Zindi.")
