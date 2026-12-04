
## Dataset

- 4,424 students, 36 features + `Target`, no missing values, from a Portuguese higher education institution.
- Source: https://archive.ics.uci.edu/dataset/697 (DOI 10.24432/C5MC89).
- Licence: **CC BY 4.0**, which allows academic use and redistribution with attribution.
  Full details and the citation are in [`data/DATA_SOURCE.md`](data/DATA_SOURCE.md).

## How to run

You need Python 3.10 or newer. Open the repository folder in a terminal (in VS Code: **Terminal > New Terminal**).

**1. Create and activate a virtual environment (recommended)**

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install the packages**
```bash
pip install -r requirements.txt
```

**3. Run it**
```bash
python eda.py                     # exploratory analysis, ~15 seconds -> outputs/eda/
python train_models.py            # full modelling run, ~4 minutes -> outputs/
python train_models.py --quick    # ~40 seconds, tiny grids, just checks it works
```

Both scripts use `data/data.csv` by default. Everything is seeded (`SEED = 42`), so you should get the same numbers I did.

Tested with Python 3.11, pandas 3.0, scikit-learn 1.9, matplotlib 3.11, joblib 1.6.

## What the script does

**`eda.py`** answers eight written down questions (class balance, data quality, results by class, dropouts with zero passed units, money factors, student profile, correlations) using the **training rows only**.

**`train_models.py`**:

1. **Loads** the csv (separator detected automatically), tidies the column names, and prints quick checks: missing values, duplicates, class balance.
2. **Splits first**: stratified 80/20 train/test split, so the test set is never used for any decision.
3. **Three feature sets**:
   - *Enrolment-time only*: what the institution knows on day one.
   - *Full*: also adds the semester 1 and 2 results.
   - *Full + engineered*: adds five derived columns (approval rates, grade change, total approved, financial-risk flag).
4. **Preprocessing** (inside a scikit-learn `Pipeline`, fitted on training data only): integer-coded columns such as course, qualifications and occupations are one-hot encoded (rare codes grouped together); numeric columns are standardised for logistic regression only.
5. **Models**: majority-class baseline, Logistic Regression, Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`). Balanced class weights are used because the classes are imbalanced.
6. **Tuning**: small grid search with stratified 5-fold cross validation, scored on **macro-F1**. The default parameter CV score is also recorded so the gain from tuning is visible.
7. **"Seen data" check**: training set scores, plus the gap between training and CV scores as an overfitting indicator.
8. **Test set, once**: only after all tuning is finished, every tuned model is evaluated on the held out test set. The best model per feature set is chosen by CV score only.
9. **Interpretation**: confusion matrices, per class precision and recall, and permutation importance for the best full feature model.

## Results (from my run, test set of 885 students)

| Feature set | Model | CV macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| Both | Baseline (always "Graduate") | 0.222 | 0.222 | 49.9% |
| Enrolment only | Logistic Regression | 0.574 | 0.562 | 58.4% |
| Enrolment only | Random Forest | 0.588 | 0.556 | 60.2% |
| Enrolment only | Gradient Boosting | 0.588 | 0.561 | 59.0% |
| Full | Logistic Regression | 0.717 | 0.700 | 73.6% |
| Full | Random Forest | 0.719 | 0.707 | 75.6% |
| Full | Gradient Boosting | 0.731 | 0.683 | 72.5% |
| Full + engineered | Logistic Regression | 0.716 | 0.688 | 72.5% |
| Full + engineered | Random Forest | 0.724 | 0.720 | 76.6% |
| Full + engineered | Gradient Boosting | 0.735 | 0.681 | 72.2% |


