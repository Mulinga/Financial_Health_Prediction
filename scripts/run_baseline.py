"""
LightGBM baseline for the Financial Health Prediction challenge.
Produces:
 - submission_baseline.csv (ID + Target labels)
 - submission_baseline_probas.csv (ID + probabilities for each class)
Prints CV macro F1.
"""
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
import lightgbm as lgb

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATH = DATA_DIR / "Train.csv"
TEST_PATH = DATA_DIR / "Test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "SampleSubmission.csv"
OUT_DIR = Path.cwd()

SEED = 42
NFOLD = 5

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    return train, test, sample


def simple_preprocess(train, test):
    # preserve IDs
    train_ids = train['ID'].copy()
    test_ids = test['ID'].copy()

    # target
    y = train['Target'].astype(str).copy()

    # drop target and ID
    X = train.drop(['ID', 'Target'], axis=1)
    X_test = test.drop(['ID'], axis=1)

    # basic cleaning: strip column names and object strings
    X = X.rename(columns=lambda x: x.strip())
    X_test = X_test.rename(columns=lambda x: x.strip())

    # Align columns (in case)
    X_test = X_test.reindex(columns=X.columns, fill_value=np.nan)

    # Separate numeric and object
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # Fill numeric
    for c in num_cols:
        med = X[c].median()
        X[c] = X[c].fillna(med)
        X_test[c] = X_test[c].fillna(med)

    # Simple label encoding for categoricals
    encoders = {}
    for c in cat_cols:
        X[c] = X[c].astype(str).fillna('NA').str.strip()
        X_test[c] = X_test[c].astype(str).fillna('NA').str.strip()
        le = LabelEncoder()
        le.fit(pd.concat([X[c], X_test[c]], axis=0))
        X[c] = le.transform(X[c])
        X_test[c] = le.transform(X_test[c])
        encoders[c] = le

    return X, X_test, y, train_ids, test_ids


def run_cv_model(X, y):
    le_target = LabelEncoder()
    y_enc = le_target.fit_transform(y)
    classes = le_target.classes_.tolist()

    oof_preds = np.zeros((X.shape[0], len(classes)))
    test_preds = np.zeros((0, len(classes)))

    skf = StratifiedKFold(n_splits=NFOLD, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y_enc)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        clf = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, random_state=SEED, n_jobs=1)
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False
        )

        oof_preds[val_idx] = clf.predict_proba(X_val)

        # Append test preds per fold
        if test_preds.shape[0] == 0:
            test_preds = clf.predict_proba(X_test)
        else:
            test_preds += clf.predict_proba(X_test)

    # average test preds
    test_preds = test_preds / NFOLD

    # compute oof f1 (macro)
    oof_labels = np.argmax(oof_preds, axis=1)
    f1 = f1_score(y_enc, oof_labels, average='macro')

    return f1, oof_preds, test_preds, le_target


if __name__ == '__main__':
    print('Loading data...')
    train, test, sample = load_data()

    print('Preprocessing...')
    X, X_test, y, train_ids, test_ids = simple_preprocess(train, test)

    print('Training CV model...')
    f1, oof_preds, test_preds, le_target = run_cv_model(X, y)

    print(f'CV macro F1: {f1:.5f}')

    # Prepare submission
    test_pred_labels = le_target.inverse_transform(np.argmax(test_preds, axis=1))

    submission = pd.DataFrame({'ID': test_ids, 'Target': test_pred_labels})
    sub_path = OUT_DIR / 'submission_baseline.csv'
    submission.to_csv(sub_path, index=False)
    print(f'Wrote {sub_path}')

    # probabilities
    proba_df = pd.DataFrame(test_preds, columns=[f'proba_{c}' for c in le_target.classes_])
    proba_df.insert(0, 'ID', test_ids.values)
    proba_path = OUT_DIR / 'submission_baseline_probas.csv'
    proba_df.to_csv(proba_path, index=False)
    print(f'Wrote {proba_path}')
