# Cardiac Risk Classification — CDC BRFSS 2020

**Tools:** R · Decision Trees · Neural Network · Naive Bayes · Logistic Regression · pROC · caret

---

## Problem

Cardiac disease affects 8.6% of the US adult population but screening resources are limited. Random screening is inefficient — this project builds a classification pipeline to prioritize which patients to screen first, maximizing cardiac case detection per screening dollar.

**This is a screening prioritization tool, not a clinical diagnostic tool.**

---

## Dataset

CDC Behavioral Risk Factor Surveillance System (BRFSS) 2020 — 319,795 survey respondents, 18 features, 8.56% positive class (heart disease = Yes).

Source: [Kaggle — Heart Disease 2020](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)

---

## Methodology

### Key design decisions

**1. Split before feature selection (no data leakage)**
Train/test split happens first. Permutation importance runs on training data only. The test set never informs any modeling decision.

**2. Permutation importance over Gini**
Gini importance is biased toward continuous and high-cardinality features. Permutation importance (MeanDecreaseAccuracy) is model-agnostic and unbiased. Top features: Stroke, AgeCategory, GenHealth, PhysicalHealth, MentalHealth, DiffWalking, Sex.

**3. Upsampling inside CV folds**
10:1 class imbalance handled by upsampling the minority class inside each training fold. Validation folds remain at real-world prevalence — no contamination.

**4. Logistic Regression as baseline**
LR is included before complex models. If LR performs comparably to NN, the complexity isn't justified.

**5. Recall-targeted threshold tuning**
Threshold tuned to 90% target recall rather than Youden's J (which weights sensitivity and specificity equally). In cardiac screening, false negatives are costlier than false positives — the threshold reflects that clinical asymmetry.

**6. Platt scaling for calibration**
Neural Network overestimates probabilities due to upsampling. Platt scaling (logistic regression on raw outputs) corrects this. Calibrated probabilities align closely with observed rates.

---

## Results

### Model performance (test set, positive = heart disease)

| Model | AUC | Recall | F1 | CV AUC (mean ± SD) |
|---|---|---|---|---|
| Logistic Regression | 0.8338 | 0.7674 | 0.3429 | 0.8324 ± 0.0026 |
| **Neural Network** | **0.8357** | **0.8160** | **0.3277** | **0.8345 ± 0.0030** |
| Naive Bayes | 0.8033 | 0.8496 | 0.2723 | 0.8028 ± 0.0030 |
| Decision Tree | 0.7857 | 0.8090 | 0.3158 | 0.7891 ± 0.0030 |

**Champion: Neural Network** (selected by CV AUC mean)

Note: LR and NN are statistically equivalent — difference (0.002) is within 1 standard deviation. LR would be preferred for production deployment due to interpretability.

### Threshold optimization

| Metric | Default (0.5) | Tuned (0.33) | Change |
|---|---|---|---|
| Recall | 0.816 | **0.900** | +10.3% |
| Precision | 0.205 | 0.171 | -16.7% |
| F1 | 0.328 | 0.287 | -12.4% |

Tuning to 90% recall catches 8 additional cardiac patients per 100 at the cost of slightly more false alarms — appropriate for a screening context.

### Screening priority tiers

| Tier | Patients | Cardiac Rate |
|---|---|---|
| Tier 1 (Lowest) | 31,717 | 0.7% |
| Tier 2 | 31,616 | 4.1% |
| **Tier 3 (Highest)** | **32,604** | **20.5%** |

Tier 3 captures **81.5% of all true cardiac cases** at 29x the prevalence of Tier 1.
Screening Tier 3 patients finds **2.4x more cardiac cases per screening dollar** vs random selection.

### Benchmark

AUC 0.83 is comparable to the published Framingham Risk Score (AUC 0.75–0.78 on external validation) using self-reported survey data only.

---

## Limitations

- Validated on a single held-out split of one CDC survey dataset — external validation on a separate population required before clinical deployment
- Self-reported data is lower quality than clinical EHR measurements
- Probability calibration was corrected with Platt scaling but the lowest probability bin shows minor deviation — acceptable for ranking, not for precise absolute risk communication
- No hyperparameter tuning — fixed parameters throughout

---

## Files

- `cardiac_risk_classification.R` — full pipeline
- `heart_2020_cleaned.csv` — dataset (download from Kaggle link above)

---

## How to run

```r
# 1. Download heart_2020_cleaned.csv from Kaggle and place in working directory
# 2. Install required packages
install.packages(c("tidyverse", "caret", "nnet", "e1071", "rpart",
                   "randomForest", "pROC", "scales", "ggplot2"))

# 3. Run the script
source("cardiac_risk_classification.R")
```

Runtime: approximately 15-20 minutes on a standard laptop due to 5-fold CV on 320k records.
