# Heart Disease Prediction from BRFSS Survey Data

## 1. Title

Heart Disease Prediction from BRFSS Survey Data: Comorbidity-Count Features, Threshold Tuning and an Honest Recall Ceiling

## 2. Abstract

This project predicts self-reported heart disease from the CDC Behavioural Risk Factor Surveillance System (BRFSS) 2020 survey — 319,795 respondents, 17 survey fields, 8.56% with heart disease. After dropping 18,078 exact duplicate rows, 301,717 respondents remain. Four engineered features are added (comorbidity count, unhealthy days, sleep deviation, age midpoint) and six models are compared on a stratified 80/20 split (60,344 held-out respondents, 5,452 cases).

XGBoost reaches test accuracy **0.9114** and ROC-AUC **0.8359** — but its disease recall at the default 0.5 threshold is only **0.0853**: it catches fewer than 1 in 11 cases. That is the honest ceiling of this notebook, and it is stated up front rather than hidden behind the accuracy number. A majority-class dummy already scores 0.9097 accuracy, so accuracy alone says almost nothing here. Tuning the decision threshold on out-of-fold training predictions (0.18) lifts XGBoost recall to **0.5671** at F1 **0.3970** and accuracy 0.8444. Average precision is **0.3507** against a 0.0903 disease rate. The models rank patients well (ROC-AUC ~0.836) but cannot turn that ranking into case-finding at the default threshold — the survey fields overlap too much between cases and non-cases.

## 3. Gap

Most heart-disease notebooks on this survey report the 0.91 accuracy and stop. That number is nearly empty: 91% of respondents do not have heart disease, so a model that predicts "no disease" for everyone scores 0.9097 and catches zero cases. The accuracy hides the recall, and the recall is the clinically relevant number.

Three things were missing from that usual treatment. First, nobody states the recall ceiling plainly: at the default threshold the best model here finds 465 of 5,452 cases (recall 0.0853). Second, the survey's own structure is under-used — the five comorbidity fields (stroke, diabetes, asthma, kidney disease, skin cancer) are treated as five separate one-hot columns instead of being counted, even though the disease rate rises monotonically with the count (0.051 with none, 0.795 with all five). Third, the threshold is never tuned: the 0.5 default is a modelling accident, not a clinical choice, and on an 8.6%-positive problem it is the wrong one.

## 4. Innovation

- **Comorbidity-count features.** Four engineered features are added to the 17 survey fields: `comorbidity_count` (how many of stroke, diabetes, asthma, kidney disease, skin cancer are present), `unhealthy_days` (physical + mental unhealthy days), `sleep_deviation` (hours away from 7), and `age_mid` (numeric midpoint of the age band). Comorbidity count is the second-most important XGBoost feature (gain 0.088) and the disease rate rises from 0.051 at count 0 to 0.795 at count 5.
- **Out-of-fold threshold tuning.** The decision threshold is tuned on 2-fold out-of-fold training predictions only (XGBoost 0.18, LightGBM 0.65), never on the test set. At the tuned threshold XGBoost recall rises from 0.0853 to 0.5671 and F1 from 0.1482 to 0.3970, at the cost of accuracy falling from 0.9114 to 0.8444 — the trade is shown, not hidden.
- **Average precision as the ranking metric.** Models are ranked by average precision (0.3507 for XGBoost vs 0.0903 disease rate), not accuracy, and a 2-fold cross-validation table on a 40,000-row training subsample is reported alongside the test table.
- **Fairness check by sex.** Recall is reported separately for men (0.1083) and women (0.0523) at the same precision (~0.56) — the model finds men's cases about twice as often as women's, and that gap is stated rather than averaged away.

## 5. Methodology

1. **Load** the local file `heart_2020_cleaned.csv` (319,795 rows × 18 columns).
2. **Target:** `HeartDisease == "Yes"` becomes `target` (1 = heart disease, 0 = no heart disease); the original column is dropped.
3. **Deduplicate:** 18,078 exact duplicate rows are dropped, leaving 301,717 rows; the disease rate moves from 0.0856 to 0.0904.
4. **Explore:** missing values (0 in every column), numeric ranges, and disease rates by sex, diabetes, smoking, stroke, difficulty walking, physical activity, general health and age band.
5. **Engineer** four features: `unhealthy_days`, `comorbidity_count`, `sleep_deviation`, `age_mid` (band midpoints 21–82).
6. **Split** stratified 80/20 with `random_state=42`: train 241,373 rows, test 60,344 rows (5,452 cases). The split happens before any preprocessing is fitted.
7. **Preprocess** inside each pipeline: median imputation + standard scaling for numeric columns, most-frequent imputation + one-hot encoding for categorical columns.
8. **Train** six models: majority dummy, plain logistic regression, class-weighted logistic regression, HistGradientBoosting, XGBoost (200 trees, depth 4, learning rate 0.05) and class-weighted LightGBM (300 trees).
9. **Validate** with 2-fold stratified cross-validation on a 40,000-row training subsample, scoring accuracy, ROC-AUC, average precision and recall.
10. **Tune thresholds** for XGBoost and LightGBM on out-of-fold training predictions, then score the tuned thresholds once on the test set.
11. **Evaluate** on the test set: accuracy, precision, recall, F1, ROC-AUC, average precision, classification report, precision–recall curves and feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the CDC BRFSS 2020 survey responses as distributed in the cleaned file `heart_2020_cleaned.csv` — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| Rows loaded | 319,795 |
| Columns | 18 (17 survey fields + target) |
| Exact duplicate rows dropped | 18,078 |
| Rows after dedup | 301,717 |
| Heart-disease rate (before dedup) | 0.0856 (27,373 cases) |
| Heart-disease rate (after dedup) | 0.0904 |
| Missing values | 0 in every column |
| Engineered features added | 4 (unhealthy_days, comorbidity_count, sleep_deviation, age_mid) |
| Total features modelled | 21 |
| Train rows | 241,373 |
| Test rows | 60,344 (5,452 cases) |

Disease rates by group (after dedup): men 0.113 vs women 0.070; diabetic 0.220 vs non-diabetic 0.069; smokers 0.125 vs non-smokers 0.065; prior stroke 0.364 vs no stroke 0.079; difficulty walking 0.226 vs 0.067; no physical activity 0.139 vs active 0.075. By general health: Poor 0.341, Fair 0.204, Good 0.104, Very good 0.051, Excellent 0.025. By age: 18–24 0.007 rising steadily to 80 or older 0.232. BMI runs to 94.85 and SleepTime to 24 hours — extreme self-reported values, kept as-is; the median imputer in the pipeline covers them.

![BMI distribution by target](figures/bmi-distribution.png)

![SleepTime distribution by target](figures/sleeptime-distribution.png)

![PhysicalHealth distribution by target](figures/physicalhealth-distribution.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (2-fold, 40,000-row training subsample)

| Model | CV accuracy | CV ROC-AUC | CV avg precision | CV recall (disease) |
|---|---|---|---|---|
| LogReg (plain) | 0.9102 | 0.8351 | 0.3474 | 0.0985 |
| LogReg (balanced) | 0.7401 | 0.8353 | 0.3451 | 0.7800 |
| XGBoost | 0.9105 | 0.8350 | 0.3443 | 0.0883 |
| HistGradientBoosting | 0.9098 | 0.8301 | 0.3341 | 0.0779 |
| LightGBM | 0.7776 | 0.8204 | 0.3244 | 0.6875 |
| Dummy (majority) | 0.9089 | 0.5000 | 0.0911 | 0.0000 |

### Test set (n = 60,344; 5,452 cases)

| Model | Accuracy | Precision | Recall (disease) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| XGBoost | 0.9114 | 0.5636 | 0.0853 | 0.1482 | 0.8359 | 0.3507 |
| XGBoost (tuned thr=0.18) | 0.8444 | 0.3054 | 0.5671 | 0.3970 | 0.8359 | 0.3507 |
| HistGradientBoosting | 0.9114 | 0.5630 | 0.0844 | 0.1468 | 0.8360 | 0.3502 |
| LightGBM | 0.7337 | 0.2239 | 0.7898 | 0.3489 | 0.8351 | 0.3478 |
| LightGBM (tuned thr=0.65) | 0.8220 | 0.2823 | 0.6293 | 0.3898 | 0.8351 | 0.3478 |
| LogReg (plain) | 0.9111 | 0.5421 | 0.1062 | 0.1776 | 0.8318 | 0.3440 |
| LogReg (balanced) | 0.7407 | 0.2272 | 0.7786 | 0.3517 | 0.8324 | 0.3440 |
| Dummy (majority) | 0.9097 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0903 |

Best model by average precision: **XGBoost**. The dummy baseline's 0.9097 accuracy against XGBoost's 0.9114 shows how little accuracy separates a real model from predicting "no disease" for everyone.

### Classification report — XGBoost, test set (n = 60,344)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (no disease) | 0.9162 | 0.9934 | 0.9533 | 54,892 |
| 1 (disease) | 0.5636 | 0.0853 | 0.1482 | 5,452 |
| **Accuracy** | | | **0.9114** | **60,344** |
| Macro avg | 0.7399 | 0.5394 | 0.5507 | 60,344 |
| Weighted avg | 0.8844 | 0.9114 | 0.8805 | 60,344 |

### Threshold tuning (out-of-fold, training only)

| Model | OOF best threshold | OOF F1 | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|---|
| XGBoost | 0.18 | 0.3938 | 0.8444 | 0.3054 | 0.5671 | 0.3970 |
| LightGBM | 0.65 | 0.3781 | 0.8220 | 0.2823 | 0.6293 | 0.3898 |

![Precision-recall curves on the held-out test set](figures/precision-recall-curves.png)

![Precision-recall curves on the held-out test set (titled)](figures/precision-recall-curves-titled.png)

### Feature importance (top 10)

XGBoost (gain): age_mid 0.099, comorbidity_count 0.088, DiffWalking_No 0.085, AgeCategory 80 or older 0.065, GenHealth Very good 0.055, Asthma_Yes 0.055, GenHealth Excellent 0.055, AgeCategory 75–79 0.054, Stroke_No 0.042, Sex_Male 0.042.

HistGradientBoosting (permutation importance on average precision): age_mid 0.110, GenHealth 0.056, comorbidity_count 0.034, Sex 0.033, Stroke 0.024, Race 0.006, AgeCategory 0.004, Smoking 0.003, KidneyDisease 0.003, Diabetic 0.003.

LightGBM (split counts): BMI 1819, age_mid 930, unhealthy_days 620, SleepTime 501, Sex_Female 391, PhysicalHealth 375, MentalHealth 370, sleep_deviation 299, Smoking_No 271, comorbidity_count 264.

![HistGradientBoosting feature importance (top 10)](figures/feature-importance-hgb.png)

![XGBoost feature importance (top 10)](figures/feature-importance-xgb.png)

![LightGBM feature importance (top 10)](figures/feature-importance-lgbm.png)

## 8. Validation

- **Cross-validation:** 2-fold stratified CV on a 40,000-row training subsample. XGBoost CV accuracy 0.9105 and CV average precision 0.3443 sit within 0.007 of its test values (0.9114 / 0.3507), so the test result is not a lucky split. The dummy's CV accuracy 0.9089 confirms the accuracy baseline is the majority class, not the models.
- **Train/test gap:** XGBoost train accuracy 0.9125 vs test 0.9114 (gap +0.0011); train recall 0.0902 vs test 0.0853 (gap +0.0049); train average precision 0.3711 vs test 0.3507 (gap +0.0204). LightGBM gap +0.0052 accuracy, +0.0308 recall. LogReg (balanced) gap +0.0005 accuracy.
- **Overfit / underfit verdict:** neither overfit nor underfit in the usual sense — the train–test gaps are tiny (≤0.005 accuracy), so the models generalise as trained. The limit is the data, not the training: the models are **ceiling-limited**. Survey fields separate cases from non-cases only weakly (best average precision 0.3507 against a 0.0903 base rate), so no amount of extra fitting recovers the missing cases at the default threshold.
- **Fairness check (XGBoost, test set):** men n=28,243, disease rate 0.114, recall 0.1083, precision 0.5640; women n=32,101, disease rate 0.070, recall 0.0523, precision 0.5625. Precision is the same for both sexes, but the model finds men's cases about twice as often as women's.
- **Data quality:** 0 missing values in every column; 18,078 exact duplicate rows removed before modelling.

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost, tuned threshold 0.18) live on three held-out test patients — the first disease case and the first two no-disease cases in test order:

| Patient | Predicted | Probability | True | Verdict |
|---|---|---|---|---|
| 1 | heart disease (1) | 0.536 | heart disease (1) | CORRECT |
| 2 | no heart disease (0) | 0.081 | no heart disease (0) | CORRECT |
| 3 | no heart disease (0) | 0.005 | no heart disease (0) | CORRECT |

**Correct: 3 / 3.** (At the tuned threshold the model catches the one disease case in this demo; at the default 0.5 threshold its probability 0.536 would still clear the bar — barely.)

## 10. Future plan

1. **Threshold by use case:** report operating points for screening (high recall) vs referral (high precision) instead of a single threshold; the tuned 0.18 threshold is a starting point, not a clinical recommendation.
2. **Calibration:** check whether the predicted probabilities match observed rates per risk band, as a screening tool needs honest probabilities, not just ranking.
3. **Better features:** add interactions (age × comorbidity count, diabetes × BMI) and test whether they lift average precision above 0.35.
4. **Fairness:** investigate why female recall is half of male recall (0.0523 vs 0.1083) — whether it is the lower base rate, different risk-factor mixes, or under-reporting in the survey.
5. **External check:** validate the same pipeline on a later BRFSS year to test whether the relationships hold over time.
6. **Class-imbalance methods:** try focal loss or cost-sensitive boosting and compare average precision, not accuracy, against the tuned-threshold baseline.

## 11. References

- CDC Behavioural Risk Factor Surveillance System (BRFSS) 2020 survey, cleaned file `heart_2020_cleaned.csv` (319,795 respondents, 17 survey fields). (Data provenance; the cleaned file was used locally for this analysis and is not shipped in the repo.)
- Scikit-learn — LogisticRegression, HistGradientBoostingClassifier, ColumnTransformer pipelines, StratifiedKFold, precision–recall curves, average precision.
- XGBoost — gradient-boosted trees (XGBClassifier).
- LightGBM — gradient-boosted trees (LGBMClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `08-heart-disease-brfss-github.ipynb` — 33 code cells, all executed with stored outputs (execution counts 1–33, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed in the same folder:** `heart_2020_cleaned.csv` (319,795 rows). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, LightGBM — pinned in `requirements.txt` (`pip install -r requirements.txt`). Random seeds are fixed (`random_state=42`) for the split, the CV subsample, the models and the threshold search, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`, after dropping 18,078 exact duplicates. Train 241,373 rows, test 60,344 rows (5,452 cases).
- **Expected outputs:** XGBoost test accuracy 0.9114, ROC-AUC 0.8359, average precision 0.3507, disease recall 0.0853 at threshold 0.5; tuned threshold 0.18 gives accuracy 0.8444, recall 0.5671, F1 0.3970; dummy baseline 0.9097; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
- **Outputs:** `outputs/tables/` and `outputs/figures/` were regenerated from the 11 Dec 2026 re-run of the notebook (model comparison, CV table, honest hold-out, dummy baseline, fairness by sex, feature importance, EDA tables, precision–recall and ROC curves, XGBoost confusion matrices). No resampling (upsample/SMOTE/downsample) is used anywhere in the live analysis.
