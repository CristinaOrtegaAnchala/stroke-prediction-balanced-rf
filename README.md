# Stroke Prediction with Balanced Random Forest

**AI for Business · Cristina Ortega**
New model: `BalancedRandomForestClassifier` (imbalanced-learn) · New metric: F2-score

## Goal
Predict which patients of a public hospital are at high risk of having a stroke (*ACV* in Spanish), to use the model as a screening alert.

## Data
`PublicHospitalDataset.csv`: 5,110 patients, 10 predictors (age, average glucose, BMI, hypertension, heart disease, ever married, work type, residence, smoking, gender) and the target `Stroke`. Only 4.8% of the patients had a stroke (highly imbalanced).

## Repository contents

| File | Description |
| --- | --- |
| `Proyecto_ACV_Cristina_Ortega_ES_EN.ipynb` | Main notebook, executed, with all results (Spanish and English text side by side) |
| `PublicHospitalDataset.csv` | Dataset |
| `Presentacion_ACV_ES.pdf` / `Presentation_Stroke_EN.pdf` | Slides (Spanish / English) |
| `Report_Stroke_Prediction.pdf` | Short report |

## What the project does
1. Cleaning and Tidy (invalid rows, impossible BMI values, median imputation inside the Pipeline).
2. Exploratory analysis and correlation tests (Mann-Whitney, Chi-square, Cramér's V, Spearman).
3. Statistical test to choose the balancing strategy (Friedman + Wilcoxon with Holm correction) → oversampling.
4. 60/20/20 stratified split and 5-fold stratified cross-validation.
5. Four models optimized with GridSearchCV using F2: Logistic Regression, KNN, Random Forest and Balanced Random Forest.
6. Evaluation: confusion matrices, ROC and Precision-Recall curves, metrics table.
7. Permutation importance and retraining with the top 5 variables.

## Main result
The **Balanced Random Forest with 5 variables** (age, BMI, glucose, hypertension, married) detects **44 of the 49 strokes** in the test set (recall 0.898, F2 0.421, ROC-AUC 0.854) without overfitting.

## How to run
```bash
pip install -U scikit-learn imbalanced-learn pandas numpy scipy matplotlib seaborn
jupyter lab
```
Open the notebook, keep `PublicHospitalDataset.csv` in the same folder and run *Restart Kernel and Run All Cells* (about 3 minutes). The seed (`SEMILLA = 42`) makes the results reproducible.
