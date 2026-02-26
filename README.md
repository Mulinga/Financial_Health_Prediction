Financial Health Prediction — baseline

This folder contains a minimal LightGBM baseline for the Zindi "data.org Financial Health Prediction Challenge".

Files:
- `scripts/run_baseline.py` — runnable script that loads `data/Train.csv`, `data/Test.csv`, and `data/SampleSubmission.csv`, runs a simple preprocessing and a LightGBM stratified K-fold baseline, and writes `submission_baseline.csv` and `submission_baseline_probas.csv`.
- `notebooks/01_eda_baseline.ipynb` — empty notebook placeholder for EDA and iterative work.
- `requirements.txt` — minimal dependencies.

How to run (from project root):

```bash
python3 scripts/run_baseline.py
```

The script sets a fixed seed for reproducibility (SEED=42) and uses LightGBM. If you need GPU or more advanced models, we can adapt the script.
