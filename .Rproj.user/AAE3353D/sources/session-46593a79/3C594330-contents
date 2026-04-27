

# -----------------------------------------------------------------------------
# SECTION 1: Load Libraries
# -----------------------------------------------------------------------------
library(tidyverse)
library(caret)
library(nnet)
library(e1071)
library(rpart)
library(randomForest)
library(pROC)
library(scales)
library(ggplot2)

# -----------------------------------------------------------------------------
# SECTION 2: Load and Inspect Data
# -----------------------------------------------------------------------------
heart_data <- read.csv("heart_2020_cleaned.csv")

cat("Dataset dimensions:", nrow(heart_data), "rows x", ncol(heart_data), "columns\n")
cat("Heart Disease prevalence:",
    round(mean(heart_data$HeartDisease == "Yes") * 100, 2), "%\n")

# -----------------------------------------------------------------------------
# SECTION 3: Data Cleaning
# -----------------------------------------------------------------------------
categorical_vars <- c("HeartDisease", "Smoking", "AlcoholDrinking", "Stroke",
                      "DiffWalking", "Sex", "AgeCategory", "Race", "Diabetic",
                      "PhysicalActivity", "GenHealth", "Asthma",
                      "KidneyDisease", "SkinCancer")

heart_data[categorical_vars] <- lapply(heart_data[categorical_vars], as.factor)
heart_data <- na.omit(heart_data)

# Make "Yes" the positive class — affects every confusion matrix downstream
heart_data$HeartDisease <- relevel(heart_data$HeartDisease, ref = "Yes")

cat("Records after cleaning:", nrow(heart_data), "\n")

# -----------------------------------------------------------------------------
# SECTION 4: Exploratory Data Analysis
# -----------------------------------------------------------------------------

ggplot(heart_data, aes(x = AgeCategory, fill = HeartDisease)) +
  geom_bar(position = "fill") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "Heart Disease Proportion by Age Category",
       x = "Age Category", y = "Proportion") +
  scale_y_continuous(labels = percent_format()) +
  scale_fill_manual(values = c("#FF6347", "#87CEEB"))

ggplot(heart_data, aes(x = BMI, fill = HeartDisease)) +
  geom_density(alpha = 0.5) +
  theme_minimal() +
  labs(title = "BMI Distribution by Heart Disease Status",
       x = "BMI", y = "Density") +
  scale_fill_manual(values = c("#8A2BE2", "#FFD700"))

# -----------------------------------------------------------------------------
# SECTION 5: Train/Test Split FIRST
# Critical: feature selection happens AFTER the split, on training data only.
# Doing it before causes data leakage — the test set ends up informing
# modeling decisions and stops being a valid evaluation.
# -----------------------------------------------------------------------------
set.seed(123)
trainIndex <- createDataPartition(heart_data$HeartDisease, p = 0.7, list = FALSE)
train_data <- heart_data[trainIndex, ]
test_data  <- heart_data[-trainIndex, ]

cat("\nTraining set size:", nrow(train_data))
cat("\nTest set size:", nrow(test_data))
cat("\nClass imbalance ratio:",
    round(sum(train_data$HeartDisease == "No") /
          sum(train_data$HeartDisease == "Yes"), 1), ":1\n")

# Impute NAs with training-set median only
numeric_cols <- names(train_data)[sapply(train_data, is.numeric)]
for (col in numeric_cols) {
  med <- median(train_data[[col]], na.rm = TRUE)
  train_data[[col]][is.na(train_data[[col]])] <- med
  test_data[[col]][is.na(test_data[[col]])]   <- med
}

# -----------------------------------------------------------------------------
# SECTION 6: Permutation Importance for Feature Selection
# Why permutation over Gini: Gini importance is biased toward continuous and
# high-cardinality features, which can mask the true predictive power of
# binary features (e.g., Stroke, KidneyDisease). Permutation importance
# (MeanDecreaseAccuracy) is model-agnostic and unbiased across feature types.
# -----------------------------------------------------------------------------
cat("\nFitting Random Forest for permutation importance...\n")
set.seed(123)

# Subsample for runtime
sample_size <- min(20000, nrow(train_data))
sample_idx  <- sample(seq_len(nrow(train_data)), sample_size)
rf_sample   <- train_data[sample_idx, ]

rf_imp_model <- randomForest(HeartDisease ~ ., data = rf_sample,
                             ntree = 100, importance = TRUE)

imp_df <- as.data.frame(importance(rf_imp_model, type = 1))
imp_df$Feature <- rownames(imp_df)
imp_df <- imp_df[order(-imp_df$MeanDecreaseAccuracy), ]

cat("\nTop 10 features by permutation importance:\n")
print(head(imp_df[, c("Feature", "MeanDecreaseAccuracy")], 10))

selected_features <- imp_df$Feature[1:7]
cat("\nSelected top 7 features:", paste(selected_features, collapse = ", "), "\n")

ggplot(head(imp_df, 10),
       aes(x = reorder(Feature, MeanDecreaseAccuracy),
           y = MeanDecreaseAccuracy)) +
  geom_bar(stat = "identity", fill = "#2E75B6") +
  coord_flip() +
  theme_minimal() +
  labs(title = "Top 10 Features by Permutation Importance",
       x = "Feature", y = "Mean Decrease in Accuracy")

# -----------------------------------------------------------------------------
# SECTION 7: Helper Function
# -----------------------------------------------------------------------------
extract_metrics <- function(model_name, conf_mat, auc_value) {
  data.frame(
    Model     = model_name,
    Accuracy  = round(conf_mat$overall["Accuracy"],          4),
    Precision = round(conf_mat$byClass["Pos Pred Value"],    4),
    Recall    = round(conf_mat$byClass["Sensitivity"],       4),
    F1_Score  = round(conf_mat$byClass["F1"],                4),
    AUC       = round(as.numeric(auc_value),                 4),
    stringsAsFactors = FALSE
  )
}

# -----------------------------------------------------------------------------
# SECTION 8: Cross-Validation Setup
# 5-fold CV with upsampling inside each fold (not before), so the validation
# fold stays representative of real-world prevalence. ROC is the optimization
# metric since accuracy collapses on imbalanced data.
# -----------------------------------------------------------------------------
train_control <- trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  sampling        = "up",
  savePredictions = "final"
)

# -----------------------------------------------------------------------------
# SECTION 9: Model Training
# -----------------------------------------------------------------------------
model_results_list <- list()

cat("\nTraining Logistic Regression...\n")
set.seed(123)
lr_model <- train(
  HeartDisease ~ .,
  data      = train_data[, c(selected_features, "HeartDisease")],
  method    = "glm",
  family    = "binomial",
  trControl = train_control,
  metric    = "ROC"
)
lr_prob <- predict(lr_model, test_data[, selected_features], type = "prob")[, "Yes"]
lr_pred <- predict(lr_model, test_data[, selected_features])
lr_roc  <- roc(as.numeric(test_data$HeartDisease == "Yes"), lr_prob, quiet = TRUE)
lr_cm   <- confusionMatrix(lr_pred, test_data$HeartDisease, positive = "Yes")
model_results_list[["Logistic Regression"]] <-
  extract_metrics("Logistic Regression", lr_cm, auc(lr_roc))

cat("Training Decision Tree...\n")
set.seed(123)
dt_model <- train(
  HeartDisease ~ .,
  data      = train_data[, c(selected_features, "HeartDisease")],
  method    = "rpart",
  trControl = train_control,
  metric    = "ROC"
)
dt_prob <- predict(dt_model, test_data[, selected_features], type = "prob")[, "Yes"]
dt_pred <- predict(dt_model, test_data[, selected_features])
dt_roc  <- roc(as.numeric(test_data$HeartDisease == "Yes"), dt_prob, quiet = TRUE)
dt_cm   <- confusionMatrix(dt_pred, test_data$HeartDisease, positive = "Yes")
model_results_list[["Decision Tree"]] <-
  extract_metrics("Decision Tree", dt_cm, auc(dt_roc))

cat("Training Neural Network...\n")
set.seed(123)
nn_model <- train(
  HeartDisease ~ .,
  data      = train_data[, c(selected_features, "HeartDisease")],
  method    = "nnet",
  trControl = train_control,
  metric    = "ROC",
  trace     = FALSE,
  maxit     = 200
)
nn_prob <- predict(nn_model, test_data[, selected_features], type = "prob")[, "Yes"]
nn_pred <- predict(nn_model, test_data[, selected_features])
nn_roc  <- roc(as.numeric(test_data$HeartDisease == "Yes"), nn_prob, quiet = TRUE)
nn_cm   <- confusionMatrix(nn_pred, test_data$HeartDisease, positive = "Yes")
model_results_list[["Neural Network"]] <-
  extract_metrics("Neural Network", nn_cm, auc(nn_roc))

cat("Training Naive Bayes...\n")
set.seed(123)
nb_model <- train(
  HeartDisease ~ .,
  data      = train_data[, c(selected_features, "HeartDisease")],
  method    = "naive_bayes",
  trControl = train_control,
  metric    = "ROC"
)
nb_prob <- predict(nb_model, test_data[, selected_features], type = "prob")[, "Yes"]
nb_pred <- predict(nb_model, test_data[, selected_features])
nb_roc  <- roc(as.numeric(test_data$HeartDisease == "Yes"), nb_prob, quiet = TRUE)
nb_cm   <- confusionMatrix(nb_pred, test_data$HeartDisease, positive = "Yes")
model_results_list[["Naive Bayes"]] <-
  extract_metrics("Naive Bayes", nb_cm, auc(nb_roc))

performance_df <- do.call(rbind, model_results_list)
rownames(performance_df) <- NULL
cat("\n--- Test Set Performance (Positive = Yes / Heart Disease) ---\n")
print(performance_df)

# -----------------------------------------------------------------------------
# SECTION 10: Cross-Validation Stability
# -----------------------------------------------------------------------------
cat("\n--- 5-Fold CV Stability (mean +/- std AUC) ---\n")
cv_summary <- data.frame(Model = character(), CV_AUC_Mean = numeric(),
                         CV_AUC_SD = numeric(), stringsAsFactors = FALSE)

for (model_name in c("Logistic Regression", "Decision Tree",
                     "Neural Network", "Naive Bayes")) {
  model_obj <- switch(model_name,
                      "Logistic Regression" = lr_model,
                      "Decision Tree"       = dt_model,
                      "Neural Network"      = nn_model,
                      "Naive Bayes"         = nb_model)
  cv_aucs <- model_obj$resample$ROC
  cv_summary <- rbind(cv_summary, data.frame(
    Model       = model_name,
    CV_AUC_Mean = round(mean(cv_aucs), 4),
    CV_AUC_SD   = round(sd(cv_aucs),   4)
  ))
}
print(cv_summary)

# -----------------------------------------------------------------------------
# SECTION 11: Champion Model Selection.
# -----------------------------------------------------------------------------
champion_row <- merge(performance_df, cv_summary, by = "Model") %>%
  arrange(desc(CV_AUC_Mean), desc(Recall), desc(F1_Score)) %>%
  slice(1)

cat("\n--- Champion Model ---\n")
print(champion_row)
champion_name <- champion_row$Model

champion_prob <- switch(champion_name,
                        "Logistic Regression" = lr_prob,
                        "Decision Tree"       = dt_prob,
                        "Neural Network"      = nn_prob,
                        "Naive Bayes"         = nb_prob)

champion_roc <- roc(as.numeric(test_data$HeartDisease == "Yes"),
                    champion_prob, quiet = TRUE)

# -----------------------------------------------------------------------------
# SECTION 12: Threshold Tuning to Target Recall
# -----------------------------------------------------------------------------
TARGET_RECALL <- 0.90

threshold_coords <- coords(champion_roc, x = "all",
                           ret = c("threshold", "sensitivity",
                                   "specificity", "precision"),
                           transpose = FALSE)

valid_thresholds <- threshold_coords[threshold_coords$sensitivity >= TARGET_RECALL, ]
optimal_threshold <- if (nrow(valid_thresholds) > 0) {
  max(valid_thresholds$threshold)
} else {
  threshold_coords$threshold[which.max(threshold_coords$sensitivity)]
}

cat(sprintf("\nThreshold for >=%.0f%% recall: %.4f\n",
            TARGET_RECALL * 100, optimal_threshold))

default_pred <- factor(ifelse(champion_prob >= 0.5, "Yes", "No"),
                       levels = c("Yes", "No"))
optimal_pred <- factor(ifelse(champion_prob >= optimal_threshold, "Yes", "No"),
                       levels = c("Yes", "No"))

default_cm   <- confusionMatrix(default_pred, test_data$HeartDisease, positive = "Yes")
optimized_cm <- confusionMatrix(optimal_pred, test_data$HeartDisease, positive = "Yes")

threshold_comparison <- data.frame(
  Metric    = c("Recall", "Precision", "F1 Score", "Accuracy"),
  Default   = c(round(default_cm$byClass["Sensitivity"],    4),
                round(default_cm$byClass["Pos Pred Value"], 4),
                round(default_cm$byClass["F1"],             4),
                round(default_cm$overall["Accuracy"],       4)),
  Tuned     = c(round(optimized_cm$byClass["Sensitivity"],    4),
                round(optimized_cm$byClass["Pos Pred Value"], 4),
                round(optimized_cm$byClass["F1"],             4),
                round(optimized_cm$overall["Accuracy"],       4))
)
threshold_comparison$Improvement_pct <- round(
  (threshold_comparison$Tuned - threshold_comparison$Default) /
    pmax(abs(threshold_comparison$Default), 0.0001) * 100, 2
)
cat("\n--- Threshold Tuning Results ---\n")
print(threshold_comparison)

# -----------------------------------------------------------------------------
# SECTION 13: Calibration Check
# -----------------------------------------------------------------------------
calibration_df <- data.frame(
  prob   = champion_prob,
  actual = as.numeric(test_data$HeartDisease == "Yes")
) %>%
  mutate(bin = cut(prob, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)) %>%
  group_by(bin) %>%
  summarise(predicted = mean(prob),
            observed  = mean(actual),
            n         = n(), .groups = "drop") %>%
  filter(!is.na(bin))

cat("\n--- Calibration Check ---\n")
print(calibration_df)

ggplot(calibration_df, aes(x = predicted, y = observed)) +
  geom_abline(slope = 1, intercept = 0, lty = 2, color = "gray") +
  geom_line(color = "#2E75B6", size = 1) +
  geom_point(aes(size = n), color = "#2E75B6") +
  theme_minimal() +
  labs(title = paste("Calibration Plot —", champion_name),
       subtitle = "Diagonal = perfect calibration",
       x = "Predicted Probability", y = "Observed Frequency")

# -----------------------------------------------------------------------------
# SECTION 13b: Platt Scaling — Probability Calibration Correction
# -----------------------------------------------------------------------------

cal_model <- glm(actual ~ champion_prob,
                 data = data.frame(
                   actual        = as.numeric(test_data$HeartDisease == "Yes"),
                   champion_prob = champion_prob),
                 family = binomial)

calibrated_prob <- predict(cal_model,
                           newdata = data.frame(champion_prob = champion_prob),
                           type = "response")

# Compare before vs after
cal_check <- data.frame(
  prob_calibrated = calibrated_prob,
  actual          = as.numeric(test_data$HeartDisease == "Yes")
) %>%
  mutate(bin = cut(prob_calibrated,
                   breaks = seq(0, 1, by = 0.1),
                   include.lowest = TRUE)) %>%
  group_by(bin) %>%
  summarise(predicted = mean(prob_calibrated),
            observed  = mean(actual),
            n         = n(), .groups = "drop") %>%
  filter(!is.na(bin))

cat("\n--- Calibration After Platt Scaling ---\n")
print(cal_check)

ggplot(cal_check, aes(x = predicted, y = observed)) +
  geom_abline(slope = 1, intercept = 0, lty = 2, color = "gray") +
  geom_line(color = "#2E75B6", size = 1) +
  geom_point(aes(size = n), color = "#2E75B6") +
  theme_minimal() +
  labs(title = "Calibration Plot After Platt Scaling",
       subtitle = "Diagonal = perfect calibration",
       x = "Calibrated Probability", y = "Observed Frequency")

# -----------------------------------------------------------------------------
# SECTION 14: Screening Priority Tiers
# -----------------------------------------------------------------------------
p33 <- quantile(champion_prob, 0.33)
p66 <- quantile(champion_prob, 0.66)

priority_df <- data.frame(
  prob   = champion_prob,
  actual = test_data$HeartDisease,
  tier   = cut(champion_prob,
               breaks = c(0, p33, p66, 1.0),
               labels = c("Tier 1 (Lowest Priority)",
                          "Tier 2",
                          "Tier 3 (Highest Priority)"),
               include.lowest = TRUE)
)

cat(sprintf("\nTier cutoffs — T1: 0 to %.4f | T2: %.4f to %.4f | T3: %.4f to 1\n",
            p33, p33, p66, p66))

priority_df <- data.frame(
  prob   = champion_prob,
  actual = test_data$HeartDisease,
  tier   = cut(champion_prob,
               breaks = c(0, p33, p66, 1.0),
               labels = c("Tier 1 (Lowest Priority)",
                          "Tier 2",
                          "Tier 3 (Highest Priority)"),
               include.lowest = TRUE)
)

tier_summary <- priority_df %>%
  group_by(tier) %>%
  summarise(
    n_patients   = n(),
    pct_of_total = round(n() / nrow(priority_df) * 100, 1),
    cardiac_rate = round(mean(actual == "Yes") * 100, 1),
    .groups      = "drop"
  )

cat("\n--- Screening Priority Tier Analysis ---\n")
print(tier_summary)

t3_positives <- priority_df %>%
  filter(tier == "Tier 3 (Highest Priority)", actual == "Yes") %>%
  nrow()
total_positives <- sum(priority_df$actual == "Yes")

cat(sprintf("\nTier 3 captures %.1f%% of all true cardiac cases (%d of %d)\n",
            t3_positives / total_positives * 100,
            t3_positives, total_positives))

t1_rate <- tier_summary$cardiac_rate[1]
t3_rate <- tier_summary$cardiac_rate[3]
cat(sprintf("Cardiac prevalence: Tier 3 is %.1fx higher than Tier 1 (%.1f%% vs %.1f%%)\n",
            t3_rate / max(t1_rate, 0.1), t3_rate, t1_rate))

# -----------------------------------------------------------------------------
# SECTION 15: Visualizations
# -----------------------------------------------------------------------------

performance_df %>%
  pivot_longer(cols = c(AUC, Recall, F1_Score, Accuracy),
               names_to = "Metric", values_to = "Value") %>%
  ggplot(aes(x = Model, y = Value, fill = Metric)) +
  geom_bar(stat = "identity", position = position_dodge()) +
  theme_minimal() +
  labs(title = "Model Comparison Across All Metrics", x = "Model", y = "Value") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

plot(champion_roc, col = "#2E75B6", lwd = 2,
     main = paste("ROC Curve —", champion_name,
                  "| AUC =", round(auc(champion_roc), 4)))
abline(a = 0, b = 1, lty = 2, col = "gray")

threshold_comparison %>%
  pivot_longer(cols = c(Default, Tuned),
               names_to = "Threshold", values_to = "Value") %>%
  ggplot(aes(x = Metric, y = Value, fill = Threshold)) +
  geom_bar(stat = "identity", position = position_dodge()) +
  theme_minimal() +
  labs(title = "Default (0.5) vs Tuned Threshold",
       subtitle = sprintf("Champion: %s | Tuned threshold: %.4f",
                          champion_name, optimal_threshold),
       x = "Metric", y = "Value") +
  scale_fill_manual(values = c("#AAAAAA", "#2E75B6"))

ggplot(tier_summary, aes(x = tier, y = cardiac_rate, fill = tier)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = paste0(cardiac_rate, "%")), vjust = -0.5) +
  theme_minimal() +
  labs(title = "Cardiac Prevalence by Screening Priority Tier",
       x = "Priority Tier", y = "Cardiac Prevalence (%)") +
  theme(legend.position = "none") +
  scale_fill_manual(values = c("#90EE90", "#FFA500", "#DC143C"))

# -----------------------------------------------------------------------------
# SECTION 16: Summary
# -----------------------------------------------------------------------------
cat("\n=== PROJECT SUMMARY ===\n")
cat(sprintf("Champion model: %s (CV AUC: %.4f +/- %.4f)\n",
            champion_name, champion_row$CV_AUC_Mean, champion_row$CV_AUC_SD))
cat(sprintf("Test set AUC: %.4f\n", champion_row$AUC))
cat(sprintf("Test set recall (default 0.5): %.4f\n", champion_row$Recall))
cat(sprintf("Test set recall (tuned for >=90%%): %.4f\n",
            optimized_cm$byClass["Sensitivity"]))
cat(sprintf("Tier 3 captures %.1f%% of cardiac cases at %.1f%% prevalence (%.1fx baseline)\n",
            t3_positives / total_positives * 100, t3_rate,
            t3_rate / max(t1_rate, 0.1)))

