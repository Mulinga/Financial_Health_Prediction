# 📊 Financial Health Prediction — LightGBM Baseline  
Zindi data.org Financial Health Prediction Challenge

This repository contains a reproducible **LightGBM baseline model** for the Zindi Financial Health Prediction Challenge, which aims to predict the **Financial Health Index (FHI)** of Small and Medium Enterprises (SMEs) across Southern Africa.

The model classifies businesses into:

- **Low**
- **Medium**
- **High**

financial health categories using socio-economic and business-level data.

---

## 🌍 Challenge Overview

The competition is hosted on **Zindi** in partnership with **data.org** and **FinMark Trust**.

The goal is to predict a **Financial Health Index (FHI)** — a composite measure reflecting:

- 💰 Savings & assets  
- 📉 Debt & repayment ability  
- 🌪️ Resilience to shocks  
- 🏦 Access to credit & financial services  

Data is sourced from SMEs in:

- Eswatini  
- Lesotho  
- Zimbabwe  
- Malawi  

The evaluation metric is **F1 Score**.

---

## 🧠 Model Approach

This baseline uses:

- **LightGBM (Gradient Boosting)**
- **Stratified K-Fold Cross Validation**
- Fixed random seed (`SEED = 42`) for reproducibility
- Basic preprocessing (categorical encoding + minimal cleaning)

The objective is to provide:

- A clean starting point
- Fully reproducible training pipeline
- Competition-compliant structure
- Easy extensibility for feature engineering and model upgrades

---

## 📂 Project Structure



Financial-Health-Prediction/ \
│ \
├── data/\
│ ├── Train.csv\
│ ├── Test.csv\
│ └── SampleSubmission.csv\
│\
├── scripts/\
│ └── run_baseline.py\
│\
├── notebooks/\
│ └── 01_eda_baseline.ipynb\
│\
├── submission_baseline.csv\
├── submission_baseline_probas.csv\
├── requirements.txt\
└── README.md\


---

## 📜 Files Explained

### `scripts/run_baseline.py`

- Loads:
  - `data/Train.csv`
  - `data/Test.csv`
  - `data/SampleSubmission.csv`
- Performs preprocessing
- Trains LightGBM using Stratified K-Fold
- Outputs:

| File | Description |
|------|------------|
| `submission_baseline.csv` | Final class predictions (Low/Medium/High) |
| `submission_baseline_probas.csv` | Raw probability outputs (for further tuning) |

---

### `notebooks/01_eda_baseline.ipynb`

Starter notebook for:

- Exploratory Data Analysis (EDA)
- Feature engineering
- Experiments
- Model tuning

---

### `requirements.txt`

Minimal open-source dependencies:

- pandas  
- numpy  
- scikit-learn  
- lightgbm  

Fully compliant with Zindi’s open-source rule.

---

## 🚀 How to Run

From the project root:

```bash
python3 scripts/run_baseline.py

Outputs will be generated automatically.

📏 Evaluation

The competition uses F1 Score.

Because the dataset is multi-class (Low/Medium/High), optimizing:

Class balance

Probability calibration

Cross-validation strategy

is critical for leaderboard stability.

🔁 Reproducibility

This repository follows Zindi reproducibility guidelines:

✅ Fixed seed (SEED = 42)

✅ No custom/private packages

✅ No AutoML tools

✅ Uses only challenge-provided data

✅ Fully open-source stack

Rerunning the script will reproduce the same results.

🧩 How to Improve This Baseline

You can extend this repository by:

Advanced feature engineering

Target encoding for categorical variables

Class imbalance handling

Hyperparameter tuning (Optuna / GridSearchCV)

Model stacking (LightGBM + XGBoost + CatBoost)

Probability calibration

Feature selection

📈 Competition Strategy Notes

Public leaderboard = ~30% of test data

Private leaderboard = ~70% (final ranking)

Avoid overfitting to public leaderboard

Use strong cross-validation

📚 Learning Resources

Recommended free learning modules from data.org:

Fintech Literacy Program

Introduction to Responsible Data Management

Ethical AI in Practice

These provide context on responsible AI and financial inclusion — important when modeling SME vulnerability.

⚖️ License

Challenge data is provided under:

CC-BY SA 4.0

This repository uses only publicly available open-source tools.

✍️ Author

Charles Mulinga
Data Scientist | Machine Learning | Financial Inclusion AI