"""
Financial Health Prediction — V3 Model
Target: Macro F1 ≥ 0.95 on Zindi LB

Key strategies:
1. Country-aware feature engineering (huge signal in country-specific patterns)
2. Careful Unicode/category cleaning
3. One-hot + label encoding (no target encoding)
4. LightGBM with Optuna hyperparameter tuning
5. CatBoost as secondary model
6. Multi-seed averaging for stable predictions
7. Fine-grained threshold optimization
"""

import pandas as pd
import numpy as np
import warnings
import unicodedata
import re
import os
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)

DATA_PATH = "data/"
start_time = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
train = pd.read_csv(DATA_PATH + "Train.csv")
test = pd.read_csv(DATA_PATH + "Test.csv")
sample_sub = pd.read_csv(DATA_PATH + "SampleSubmission.csv")

TARGET = "Target"
ID = "ID"

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Target distribution:\n{train[TARGET].value_counts()}")


# ============================================================
# 2. DATA CLEANING
# ============================================================
def normalize_text(val):
    if pd.isna(val) or not isinstance(val, str):
        return val
    val = unicodedata.normalize("NFKC", val)
    val = val.replace("\u2019", "'").replace("\u2018", "'")
    val = val.replace("\u201c", '"').replace("\u201d", '"')
    val = val.replace("?", "'")
    val = re.sub(r'[\u200b-\u200f\ufeff]', '', val)
    return val.strip()


def clean_data(train_df, test_df):
    """Clean both dataframes consistently."""
    dfs = []
    for df in [train_df, test_df]:
        df = df.copy()
        obj_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in obj_cols:
            if col in [ID, TARGET]:
                continue
            df[col] = df[col].apply(normalize_text)

            # Merge variants
            df[col] = df[col].replace({
                "Don't know": "Dont_know",
                "Don't Know": "Dont_know",
                "Don't know": "Dont_know",
                "Don't know / doesn't apply": "Dont_know",
                "Don't know / doesn't apply": "Dont_know",
                "Don't know (Do not show)": "Dont_know",
                "Do not know / N/A": "Dont_know",
                " Do not know / N/A": "Dont_know",
                "Don't know or N/A": "Dont_know",
                "Refused": "Dont_know",
                "Used to have but don't have now": "Used_to_have",
                "Used to have but don't have now": "Used_to_have",
                "Have now": "Have_now",
                "Never had": "Never_had",
            })
        dfs.append(df)
    return dfs[0], dfs[1]


train, test = clean_data(train, test)
print("✅ Data cleaning complete")


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
def build_features(train_df, test_df):
    """Comprehensive, country-aware feature engineering."""

    le_target = LabelEncoder()
    y = le_target.fit_transform(train_df[TARGET])
    y = pd.Series(y, name=TARGET)
    print(f"Target mapping: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

    X = train_df.drop([TARGET, ID], axis=1).copy()
    X_test = test_df.drop(ID, axis=1).copy()

    # ---- Combined for consistent processing ----
    n_train = len(X)
    combined = pd.concat([X, X_test], axis=0, ignore_index=True)
    is_train = np.array([True]*n_train + [False]*len(X_test))

    cat_cols = combined.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = combined.select_dtypes(include=np.number).columns.tolist()

    # ============ MISSING VALUE FEATURES ============
    # Overall missing count
    combined["missing_count"] = combined.isnull().sum(axis=1)
    combined["missing_frac"] = combined["missing_count"] / len(combined.columns)

    # Per-column missing indicators
    for col in combined.columns:
        if combined[col].isnull().sum() > 0:
            combined[f"{col}_is_null"] = combined[col].isnull().astype(int)

    # ============ FINANCIAL FEATURES ============
    eps = 1.0
    if "business_turnover" in combined.columns and "business_expenses" in combined.columns:
        combined["turnover_expense_ratio"] = combined["business_turnover"] / (combined["business_expenses"] + eps)
        combined["profit_proxy"] = combined["business_turnover"] - combined["business_expenses"]
        combined["profit_margin"] = combined["profit_proxy"] / (combined["business_turnover"] + eps)

    if "personal_income" in combined.columns and "business_expenses" in combined.columns:
        combined["income_expense_ratio"] = combined["personal_income"] / (combined["business_expenses"] + eps)

    if "personal_income" in combined.columns and "business_turnover" in combined.columns:
        combined["income_turnover_ratio"] = combined["personal_income"] / (combined["business_turnover"] + eps)
        combined["income_plus_turnover"] = combined["personal_income"] + combined["business_turnover"]

    # Log transforms
    for col in ["personal_income", "business_expenses", "business_turnover"]:
        if col in combined.columns:
            combined[f"{col}_log"] = np.log1p(combined[col].clip(lower=0))

    # Business age
    if "business_age_years" in combined.columns:
        months = combined.get("business_age_months", 0)
        if isinstance(months, pd.Series):
            combined["total_business_months"] = combined["business_age_years"] * 12 + months.fillna(0)
        else:
            combined["total_business_months"] = combined["business_age_years"] * 12

    # Income per year of business
    if "personal_income" in combined.columns and "business_age_years" in combined.columns:
        combined["income_per_biz_year"] = combined["personal_income"] / (combined["business_age_years"] + eps)

    # Turnover per year of business
    if "business_turnover" in combined.columns and "business_age_years" in combined.columns:
        combined["turnover_per_biz_year"] = combined["business_turnover"] / (combined["business_age_years"] + eps)

    # ============ COUNTRY-AWARE FEATURES ============
    # Country-level statistics for numeric features
    if "country" in combined.columns:
        for col in num_cols:
            if col in combined.columns and col != "country":
                grp = combined.groupby("country")[col]
                combined[f"{col}_country_mean"] = grp.transform("mean")
                combined[f"{col}_country_median"] = grp.transform("median")
                combined[f"{col}_country_std"] = grp.transform("std").fillna(0)
                combined[f"{col}_vs_country_mean"] = combined[col] - combined[f"{col}_country_mean"]
                # Percentile rank within country
                combined[f"{col}_country_rank"] = grp.rank(pct=True)

    # ============ AGGREGATE CATEGORICAL FEATURES ============
    # Financial product ownership
    product_cols = [
        "motor_vehicle_insurance", "has_mobile_money", "has_credit_card",
        "has_loan_account", "has_internet_banking", "has_debit_card",
        "medical_insurance", "funeral_insurance", "uses_friends_family_savings",
        "uses_informal_lender"
    ]
    for val in ["Have_now", "Never_had", "Used_to_have", "Dont_know"]:
        count_col = f"product_{val}_count"
        combined[count_col] = 0
        for col in product_cols:
            if col in combined.columns:
                combined[count_col] += (combined[col] == val).astype(int)

    # Positive attitude count
    attitude_cols = [
        "attitude_stable_business_environment",
        "attitude_satisfied_with_achievement",
        "attitude_more_successful_next_year",
    ]
    combined["positive_attitude_count"] = 0
    for col in attitude_cols:
        if col in combined.columns:
            combined["positive_attitude_count"] += (combined[col] == "Yes").astype(int)

    # Negative indicator count
    combined["negative_count"] = 0
    neg_cols = {
        "attitude_worried_shutdown": "Yes",
        "perception_cannot_afford_insurance": "Yes",
        "current_problem_cash_flow": "Yes",
        "problem_sourcing_money": "Yes",
        "perception_insurance_doesnt_cover_losses": "Yes",
    }
    for col, target_val in neg_cols.items():
        if col in combined.columns:
            combined["negative_count"] += (combined[col] == target_val).astype(int)

    # Yes count across all yes/no columns
    for col in cat_cols:
        if col in combined.columns:
            uniq = set(combined[col].dropna().unique())
            if uniq.issubset({"Yes", "No"}):
                combined[f"{col}_is_yes"] = (combined[col] == "Yes").astype(int)

    yes_indicator_cols = [c for c in combined.columns if c.endswith("_is_yes")]
    if yes_indicator_cols:
        combined["total_yes_count"] = combined[yes_indicator_cols].sum(axis=1)

    # ============ INTERACTION FEATURES ============
    # Country × key features
    if "country" in combined.columns:
        key_interactions = [
            "has_insurance", "keeps_financial_records",
            "compliance_income_tax", "covid_essential_service",
            "owner_sex", "has_cellphone"
        ]
        for col in key_interactions:
            if col in combined.columns:
                combined[f"country_x_{col}"] = (
                    combined["country"].astype(str) + "_" + combined[col].fillna("missing").astype(str)
                )

    # Owner age bins
    if "owner_age" in combined.columns:
        combined["age_bin"] = pd.cut(
            combined["owner_age"],
            bins=[0, 25, 35, 45, 55, 65, 200],
            labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        ).astype(str)
        if "country" in combined.columns:
            combined["country_x_age_bin"] = combined["country"].astype(str) + "_" + combined["age_bin"]

    # ============ FILL NUMERIC NaNs ============
    num_cols_now = combined.select_dtypes(include=np.number).columns.tolist()
    medians = combined[num_cols_now].median()
    combined[num_cols_now] = combined[num_cols_now].fillna(medians)

    # ============ ENCODE CATEGORICALS ============
    cat_cols_now = combined.select_dtypes(include=["object", "string"]).columns.tolist()

    for col in cat_cols_now:
        combined[col] = combined[col].fillna("__MISSING__").astype(str)
        nuniq = combined[col].nunique()

        if nuniq <= 5:
            # One-hot encode
            dummies = pd.get_dummies(combined[col], prefix=col, dtype=int)
            combined = pd.concat([combined.drop(columns=[col]), dummies], axis=1)
        else:
            # Label encode + frequency encode
            le = LabelEncoder()
            combined[col] = le.fit_transform(combined[col])
            freq = combined[col].value_counts(normalize=True)
            combined[f"{col}_freq"] = combined[col].map(freq)

    # ============ NUM AGGREGATIONS ============
    num_final = combined.select_dtypes(include=np.number).columns.tolist()
    if len(num_final) >= 2:
        combined["num_mean"] = combined[num_final].mean(axis=1)
        combined["num_std"] = combined[num_final].std(axis=1)

    # ============ CLEAN COLUMN NAMES ============
    combined.columns = combined.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)

    # Split back
    X_out = combined[is_train].reset_index(drop=True)
    X_test_out = combined[~is_train].reset_index(drop=True)

    print(f"Final features: {X_out.shape[1]}")
    return X_out, X_test_out, y, le_target


X, X_test, y, le_target = build_features(train, test)


# ============================================================
# 4. OPTUNA HYPERPARAMETER TUNING FOR LightGBM
# ============================================================
print(f"\n{'='*60}")
print("OPTUNA HYPERPARAMETER TUNING (LightGBM)")
print(f"{'='*60}")


def objective(trial):
    params = {
        "n_estimators": 3000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 128),
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": SEED,
        "objective": "multiclass",
        "class_weight": "balanced",
        "n_jobs": -1,
        "verbose": -1,
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
        )
        preds = model.predict(X_val)
        score = f1_score(y_val, preds, average="macro")
        scores.append(score)

    return np.mean(scores)


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=40, show_progress_bar=True)

best_params = study.best_params
print(f"\nBest CV F1: {study.best_value:.4f}")
print(f"Best params: {best_params}")


# ============================================================
# 5. TRAIN FINAL MODELS WITH SEED AVERAGING
# ============================================================
SEEDS = [42, 123, 2024, 777, 314]
N_SPLITS = 5
N_CLASSES = 3

all_oof_lgb = np.zeros((len(X), N_CLASSES))
all_oof_cat = np.zeros((len(X), N_CLASSES))
all_test_lgb = np.zeros((len(X_test), N_CLASSES))
all_test_cat = np.zeros((len(X_test), N_CLASSES))

print(f"\n{'='*60}")
print(f"TRAINING WITH {len(SEEDS)} SEEDS × {N_SPLITS} FOLDS")
print(f"{'='*60}")

for seed_idx, SEED_VAL in enumerate(SEEDS):
    print(f"\n--- SEED {SEED_VAL} ({seed_idx+1}/{len(SEEDS)}) ---")
    np.random.seed(SEED_VAL)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED_VAL)

    oof_lgb = np.zeros((len(X), N_CLASSES))
    oof_cat = np.zeros((len(X), N_CLASSES))
    test_lgb = np.zeros((len(X_test), N_CLASSES))
    test_cat = np.zeros((len(X_test), N_CLASSES))
    scores_lgb, scores_cat = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        # ---- LightGBM (with Optuna-tuned params) ----
        lgb_params = {
            "n_estimators": 5000,
            "random_state": SEED_VAL,
            "objective": "multiclass",
            "class_weight": "balanced",
            "n_jobs": -1,
            "verbose": -1,
            **best_params,
        }

        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)],
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)
        test_lgb += lgb_model.predict_proba(X_test) / N_SPLITS
        s = f1_score(y_val, np.argmax(oof_lgb[val_idx], axis=1), average="macro")
        scores_lgb.append(s)

        # ---- CatBoost ----
        cat_model = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=3,
            random_seed=SEED_VAL,
            auto_class_weights="Balanced",
            eval_metric="TotalF1:average=Macro",
            use_best_model=True,
            early_stopping_rounds=200,
            verbose=0,
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        oof_cat[val_idx] = cat_model.predict_proba(X_val)
        test_cat += cat_model.predict_proba(X_test) / N_SPLITS
        s2 = f1_score(y_val, np.argmax(oof_cat[val_idx], axis=1), average="macro")
        scores_cat.append(s2)

        print(f"  Fold {fold+1}: LGB={s:.4f} CAT={s2:.4f}")

    print(f"  Mean: LGB={np.mean(scores_lgb):.4f} CAT={np.mean(scores_cat):.4f}")

    all_oof_lgb += oof_lgb / len(SEEDS)
    all_oof_cat += oof_cat / len(SEEDS)
    all_test_lgb += test_lgb / len(SEEDS)
    all_test_cat += test_cat / len(SEEDS)

print(f"\n{'='*60}")
print("SEED-AVERAGED OOF RESULTS")
print(f"  LGB: {f1_score(y, np.argmax(all_oof_lgb, axis=1), average='macro'):.4f}")
print(f"  CAT: {f1_score(y, np.argmax(all_oof_cat, axis=1), average='macro'):.4f}")


# ============================================================
# 6. ENSEMBLE WEIGHT + THRESHOLD OPTIMIZATION
# ============================================================
print(f"\n{'='*60}")
print("OPTIMIZING ENSEMBLE + THRESHOLDS")
print(f"{'='*60}")

# Find best LGB/CAT blend weight
best_blend_score = 0
best_w = 0.5
for w in np.linspace(0, 1, 101):
    blended = w * all_oof_lgb + (1 - w) * all_oof_cat
    preds = np.argmax(blended, axis=1)
    score = f1_score(y, preds, average="macro")
    if score > best_blend_score:
        best_blend_score = score
        best_w = w

print(f"Best blend: LGB={best_w:.2f}, CAT={1-best_w:.2f} → F1={best_blend_score:.4f}")

oof_blend = best_w * all_oof_lgb + (1 - best_w) * all_oof_cat
test_blend = best_w * all_test_lgb + (1 - best_w) * all_test_cat

# Threshold optimization
def optimize_thresholds(y_true, probs, n_steps=80):
    best_score = 0
    best_thresh = [0.33, 0.33]
    for t0 in np.linspace(0.05, 0.7, n_steps):
        for t1 in np.linspace(0.05, 0.7, n_steps):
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

# Try blend with thresholds
blend_thresh_score, blend_thresh = optimize_thresholds(y, oof_blend)
print(f"Blend + thresholds → F1={blend_thresh_score:.4f} (t={blend_thresh})")

# Try LGB-only with thresholds
lgb_thresh_score, lgb_thresh = optimize_thresholds(y, all_oof_lgb)
print(f"LGB-only + thresholds → F1={lgb_thresh_score:.4f} (t={lgb_thresh})")

# Try CAT-only with thresholds
cat_thresh_score, cat_thresh = optimize_thresholds(y, all_oof_cat)
print(f"CAT-only + thresholds → F1={cat_thresh_score:.4f} (t={cat_thresh})")

# Pick the best strategy
strategies = {
    "blend_thresh": (blend_thresh_score, test_blend, blend_thresh, True),
    "lgb_thresh": (lgb_thresh_score, all_test_lgb, lgb_thresh, True),
    "cat_thresh": (cat_thresh_score, all_test_cat, cat_thresh, True),
    "blend_argmax": (best_blend_score, test_blend, None, False),
    "lgb_argmax": (f1_score(y, np.argmax(all_oof_lgb, axis=1), average="macro"), all_test_lgb, None, False),
    "cat_argmax": (f1_score(y, np.argmax(all_oof_cat, axis=1), average="macro"), all_test_cat, None, False),
}

best_strategy_name = max(strategies, key=lambda k: strategies[k][0])
best_strat_score, best_test_probs, best_thresh_vals, use_thresh = strategies[best_strategy_name]
print(f"\n⚡ Best strategy: {best_strategy_name} → F1={best_strat_score:.4f}")


# ============================================================
# 7. GENERATE SUBMISSION
# ============================================================
if use_thresh:
    final_preds = []
    for i in range(len(best_test_probs)):
        if best_test_probs[i][0] > best_thresh_vals[0]:
            final_preds.append(0)
        elif best_test_probs[i][1] > best_thresh_vals[1]:
            final_preds.append(1)
        else:
            final_preds.append(2)
    final_preds = np.array(final_preds)
else:
    final_preds = np.argmax(best_test_probs, axis=1)

final_labels = le_target.inverse_transform(final_preds)

submission = pd.DataFrame({
    "ID": test[ID],
    "Target": final_labels
})

assert len(submission) == len(sample_sub), f"Length mismatch"
assert set(submission["Target"].unique()).issubset({"Low", "Medium", "High"})

output_path = DATA_PATH + "submission_v3.csv"
submission.to_csv(output_path, index=False)

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"SUBMISSION SAVED: {output_path}")
print(f"{'='*60}")
print(f"Time: {elapsed/60:.1f} minutes")
print(f"Strategy: {best_strategy_name}")
print(f"OOF Macro F1: {best_strat_score:.4f}")
print(f"\nPrediction distribution:")
print(submission["Target"].value_counts())
print(f"\nTrain distribution:")
for cls in ["Low", "Medium", "High"]:
    cnt = (le_target.inverse_transform(y) == cls).sum()
    print(f"  {cls}: {cnt}")

print(f"\n✅ Done! Upload {output_path} to Zindi.")
