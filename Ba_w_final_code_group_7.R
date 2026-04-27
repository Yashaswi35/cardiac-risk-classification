# BA_WITH_R_GROUP_7_HEART_DISEASE_ANALYSIS


# Load Required Libraries
library(tidyverse) # Data manipulation and visualization
library(caret) # Model training and evaluation
library(nnet) # Neural network and multinomial regression model
library(e1071) # Naive Bayes model
library(corrplot) # Correlation matrix visualization
library(ggplot2) # Data visualization
library(gridExtra) # Arrange multiple plots
library(pROC) # ROC curve analysis
library(scales) # Data scaling and formatting
library(rpart) # Decision tree model
library(cluster) # KMeans clustering analysis
library(randomForest) # Random Forest model
library(dendextend) # Dendrogram visualization for hierarchical clustering
library(dplyr) # Data manipulation

# Step 1: Load and Inspect Data
# Load the dataset
heart_data <- read.csv("Heart_2020_cleaned.csv")

# View the first few rows of the dataset
head(heart_data)

# Summary statistics for the dataset
summary(heart_data)

# Check the structure of the dataset
str(heart_data)

# Step 2: Data Cleaning and Transformation
# Convert categorical variables to factors
categorical_vars <- c('HeartDisease', 'Smoking', 'AlcoholDrinking', 'Stroke',
                      'DiffWalking', 'Sex', 'AgeCategory', 'Race', 'Diabetic',
                      'PhysicalActivity', 'GenHealth', 'Asthma', 'KidneyDisease', 'SkinCancer')
heart_data[categorical_vars] <- lapply(heart_data[categorical_vars], as.factor)

# Remove rows with missing values
heart_data <- na.omit(heart_data)

# View the first few rows of the dataset
head(heart_data)

# Summary statistics for the dataset
summary(heart_data)

# Check the structure of the dataset
str(heart_data)

# Step 2: Data Cleaning and Transformation
# Convert categorical variables to factors
categorical_vars <- c('HeartDisease', 'Smoking', 'AlcoholDrinking', 'Stroke',
                      'DiffWalking', 'Sex', 'AgeCategory', 'Race', 'Diabetic',
                      'PhysicalActivity', 'GenHealth', 'Asthma', 'KidneyDisease', 'SkinCancer')
heart_data[categorical_vars] <- lapply(heart_data[categorical_vars], as.factor)

# Remove rows with missing values
heart_data <- na.omit(heart_data)

# Step 3: Exploratory Data Analysis (EDA)
# Demographics Analysis
age_disease_plot <- ggplot(heart_data, aes(x = AgeCategory, fill = HeartDisease)) +
  geom_bar(position = "fill") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "Heart Disease Proportion by Age Category", x = "Age Category", y = "Proportion of Heart Disease") +
  scale_y_continuous(labels = percent_format()) +
  scale_fill_manual(values = c("#87CEEB", "#FF6347"))
print(age_disease_plot)

# Health Metrics Analysis
bmi_plot <- ggplot(heart_data, aes(x = BMI, fill = HeartDisease)) +
  geom_density(alpha = 0.5) +
  theme_minimal() +
  labs(title = "BMI Distribution by Heart Disease Status", x = "BMI", y = "Density") +
  scale_fill_manual(values = c("#FFD700", "#8A2BE2"))
print(bmi_plot)

# Physical Health Days Distribution Plot with a Box Plot
phys_health_boxplot <- ggplot(heart_data, aes(x = HeartDisease, y = PhysicalHealth, fill = HeartDisease)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Box Plot of Physical Health Days by Heart Disease Status", x = "Heart Disease Status", y = "Number of Physical Health Days") +
  scale_fill_manual(values = c("#20B2AA", "#DC143C"))
print(phys_health_boxplot)

# Convert AgeCategory to numeric age
heart_data$AgeNumeric <- ifelse(heart_data$AgeCategory == "80 or older", 80, 
                                as.numeric(sub("-.*", "", heart_data$AgeCategory)))

# Create age buckets
heart_data$AgeBucket <- cut(heart_data$AgeNumeric,
                            breaks = c(20, 39, 59, 79, Inf), 
                            labels = c("20-39", "40-59", "60-79", "80+"),
                            right = FALSE)

# Summarize heart disease proportion by age bucket and general health
heart_data_summary <- heart_data %>%
  group_by(AgeBucket, GenHealth) %>%
  summarise(HeartDisease_Proportion = mean(HeartDisease == "Yes") * 100, .groups = "drop")

# Remove NA values from summary
heart_data_summary_clean <- heart_data_summary %>%
  filter(!is.na(HeartDisease_Proportion) & !is.na(GenHealth) & !is.na(AgeBucket))

# Plot the line chart
ggplot(heart_data_summary_clean, aes(x = AgeBucket, y = HeartDisease_Proportion, group = GenHealth, color = GenHealth)) +
  geom_line() +
  geom_point() +
  geom_text(aes(label = sprintf("%.1f%%", HeartDisease_Proportion)), vjust = -0.5) +
  labs(title = "Heart Disease Trend by Age Bucket and General Health", 
       x = "Age Bucket", 
       y = "Percentage of Heart Disease") +
  scale_color_manual(values = c("blue", "green", "yellow", "red", "purple")) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# Step 4: Feature Selection using Random Forest
# Random Forest for Feature Importance
heart_data <- heart_data[, !(colnames(heart_data) %in% c("AgeNumeric", "AgeBucket"))]

set.seed(123)
rf_model_importance <- randomForest(HeartDisease ~ ., data = heart_data, ntree = 100, importance = TRUE)

# Extract important features based on MeanDecreaseGini
important_features <- as.data.frame(importance(rf_model_importance))
important_features <- important_features[order(-important_features$MeanDecreaseGini), ]

# Select top 7 important features to reduce dimensionality and improve model efficiency.
selected_features_rf <- rownames(important_features)[1:7]  

# Final Selected Features
final_selected_features <- selected_features_rf
print("Final Selected Features:")
print(final_selected_features)

# Step 5: Model Building and Evaluation
accuracy_results <- data.frame(Number_of_Features = integer(), Model = character(), Accuracy = double())

selected_features <- final_selected_features

# Split data into training and test sets for model validation.
set.seed(123)
trainIndex <- createDataPartition(heart_data$HeartDisease, p = 0.7, list = FALSE)
train_data <- heart_data[trainIndex, ]
test_data <- heart_data[-trainIndex, ]

# Ensure selected features are available in train_data
selected_features <- selected_features[selected_features %in% colnames(train_data)]

# Replace any NA values in numeric columns with the median value (for K-Means and other models)
train_data[selected_features] <- train_data[selected_features] %>% mutate(across(where(is.numeric), ~ifelse(is.na(.), median(., na.rm = TRUE), .)))
test_data[selected_features] <- test_data[selected_features] %>% mutate(across(where(is.numeric), ~ifelse(is.na(.), median(., na.rm = TRUE), .)))

# Step 6: Enhanced Model Evaluation Function
# Create a comprehensive model evaluation function
evaluate_models <- function(train_data, test_data, selected_features) {
  # Initialize a list to store evaluation results
  model_evaluations <- list()
  
  # 1. Decision Tree Model
  dt_model <- rpart(HeartDisease ~ ., data = train_data[, c(selected_features, 'HeartDisease')], method = "class")
  dt_prob <- predict(dt_model, newdata = test_data[, selected_features], type = "prob")[, 2]
  dt_predictions <- predict(dt_model, newdata = test_data[, selected_features], type = "class")
  dt_prepared <- prepare_factors(dt_predictions, test_data$HeartDisease)
  dt_roc <- roc(as.numeric(test_data$HeartDisease) - 1, dt_prob)
  model_evaluations$Decision_Tree <- list(confusionMatrix = confusionMatrix(dt_prepared$predictions, dt_prepared$actual), AUC = auc(dt_roc))
  
  # 2. Neural Network Model
  nn_model <- nnet(HeartDisease ~ ., data = train_data[, c(selected_features, 'HeartDisease')], 
                   size = 5, maxit = 200, trace = FALSE)
  nn_prob <- predict(nn_model, newdata = test_data[, selected_features], type = "raw")
  nn_predictions <- as.factor(ifelse(nn_prob > 0.5, "Yes", "No"))
  nn_prepared <- prepare_factors(nn_predictions, test_data$HeartDisease)
  nn_roc <- roc(as.numeric(test_data$HeartDisease) - 1, as.numeric(nn_prob))
  model_evaluations$Neural_Network <- list(confusionMatrix = confusionMatrix(nn_prepared$predictions, nn_prepared$actual), AUC = auc(nn_roc))
  
  # 3. Naive Bayes Model
  nb_model <- naiveBayes(HeartDisease ~ ., data = train_data[, c(selected_features, 'HeartDisease')])
  nb_prob <- predict(nb_model, newdata = test_data[, selected_features], type = "raw")[, 2]
  nb_predictions <- predict(nb_model, newdata = test_data[, selected_features])
  nb_prepared <- prepare_factors(nb_predictions, test_data$HeartDisease)
  nb_roc <- roc(as.numeric(test_data$HeartDisease) - 1, nb_prob)
  model_evaluations$Naive_Bayes <- list(confusionMatrix = confusionMatrix(nb_prepared$predictions, nb_prepared$actual), AUC = auc(nb_roc))
  
  # 4. K-Means Clustering (if numeric features available)
  kmeans_data <- train_data[, selected_features, drop = FALSE] %>% select_if(is.numeric)
  if (ncol(kmeans_data) > 0) {
    kmeans_data_scaled <- scale(kmeans_data)
    kmeans_model <- kmeans(kmeans_data_scaled, centers = 2, nstart = 20)
    kmeans_clusters <- as.factor(ifelse(kmeans_model$cluster == 1, "Yes", "No"))
    kmeans_prepared <- prepare_factors(kmeans_clusters, train_data$HeartDisease)
    kmeans_roc <- roc(as.numeric(train_data$HeartDisease) - 1, as.numeric(kmeans_clusters) - 1)
    model_evaluations$K_Means <- list(confusionMatrix = confusionMatrix(kmeans_prepared$predictions, kmeans_prepared$actual), AUC = auc(kmeans_roc))
  }
  
  # 5. Hierarchical Clustering (using subset)
  hc_data <- train_data[, selected_features, drop = FALSE] %>% select_if(is.numeric)
  subset_size <- 5000
  subset_data <- hc_data[sample(nrow(hc_data), min(subset_size, nrow(hc_data))), ]
  
  if (ncol(subset_data) > 0) {
    subset_data_scaled <- scale(subset_data)
    distance_matrix <- dist(subset_data_scaled, method = "euclidean")
    hc_model <- hclust(distance_matrix, method = "complete")
    hc_clusters <- cutree(hc_model, k = 2)
    hc_clusters_factor <- as.factor(ifelse(hc_clusters == 1, "Yes", "No"))
    subset_labels <- train_data$HeartDisease[as.numeric(rownames(subset_data))]
    hc_prepared <- prepare_factors(hc_clusters_factor, subset_labels)
    hc_roc <- roc(as.numeric(subset_labels) - 1, as.numeric(hc_clusters_factor) - 1)
    model_evaluations$Hierarchical_Clustering <- list(confusionMatrix = confusionMatrix(hc_prepared$predictions, hc_prepared$actual), AUC = auc(hc_roc))
  }
  
  # Extract and summarize performance metrics
  performance_summary <- lapply(model_evaluations, function(eval_result) {
    conf_mat <- eval_result$confusionMatrix
    auc_value <- eval_result$AUC
    list(
      Accuracy = conf_mat$overall['Accuracy'],
      Precision = conf_mat$byClass['Pos Pred Value'],
      Recall = conf_mat$byClass['Sensitivity'],
      F1_Score = conf_mat$byClass['F1'],
      AUC = auc_value
    )
  })
  
  # Create a performance summary dataframe
  performance_df <- do.call(rbind, lapply(names(performance_summary), function(model_name) {
    metrics <- performance_summary[[model_name]]
    data.frame(
      Model = model_name,
      Accuracy = metrics$Accuracy,
      Precision = metrics$Precision,
      Recall = metrics$Recall,
      F1_Score = metrics$F1_Score,
      AUC = metrics$AUC
    )
  }))
  
  # Print performance summary
  print(performance_df)
  
  # Return both detailed confusion matrices and summary
  list(
    Confusion_Matrices = model_evaluations,
    Performance_Summary = performance_df
  )
}

# Function to ensure consistent factor levels
prepare_factors <- function(predictions, actual) {
  # Combine unique levels from both predictions and actual
  all_levels <- unique(c(levels(predictions), levels(actual)))
  
  # Ensure both are factors with the same complete set of levels
  predictions <- factor(as.character(predictions), levels = all_levels)
  actual <- factor(as.character(actual), levels = all_levels)
  
  return(list(predictions = predictions, actual = actual))
}

# Call the function with existing data and selected features
model_results <- evaluate_models(train_data, test_data, selected_features)

# Print the confusion matrices for each clustering model
print(model_results$Performance_Summary)

# Step 7: Champion Model Selection
# Filter out models with AUC < 0.6 as a minimum quality threshold
filtered_models <- model_results$Performance_Summary %>%
  filter(AUC > 0.6) %>%
  filter(!is.na(Accuracy), !is.na(Precision), !is.na(Recall), !is.na(F1_Score), !is.na(AUC))

# If no models pass the threshold, select the one with the highest AUC regardless of the value
if (nrow(filtered_models) == 0) {
  filtered_models <- model_results$Performance_Summary %>%
    filter(!is.na(AUC)) %>%
    arrange(desc(AUC)) %>%
    slice(1)
}

# Select the champion model by prioritizing AUC, Recall, and F1 Score
best_model <- filtered_models %>%
  arrange(desc(AUC), desc(Recall), desc(F1_Score), desc(Accuracy), desc(Precision)) %>%
  slice(1)

print(paste("Champion Model: ", best_model$Model, " with Accuracy: ", round(best_model$Accuracy, 4),
            ", Precision: ", round(best_model$Precision, 4), ", Recall: ", round(best_model$Recall, 4),
            ", F1 Score: ", round(best_model$F1_Score, 4), ", AUC: ", round(best_model$AUC, 4)))




# Step 8: Bar Plot for AUC and Accuracy for Each Model
# Create a bar plot to visualize AUC and Accuracy for each model
performance_summary <- model_results$Performance_Summary

# Convert AUC values to numeric to avoid class issues
temp_performance_summary <- performance_summary %>%
  mutate(AUC = as.numeric(AUC))

# Melt the performance summary data frame to long format for ggplot
performance_long <- temp_performance_summary %>%
  select(Model, Accuracy, AUC) %>%
  pivot_longer(cols = c(Accuracy, AUC), names_to = "Metric", values_to = "Value")

# Plot AUC and Accuracy
auc_accuracy_plot <- ggplot(performance_long, aes(x = Model, y = Value, fill = Metric)) +
  geom_bar(stat = "identity", position = position_dodge()) +
  theme_minimal() +
  labs(title = "AUC and Accuracy for Each Model", x = "Model", y = "Value") +
  scale_fill_manual(values = c("#FFA500", "#32CD32")) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(auc_accuracy_plot)

# Step 9: Recommendations
print("Recommendations for Patients to Avoid Heart Diseases:")
cat("- Maintain a healthy BMI through regular exercise and a balanced diet. Regular checkups with healthcare providers are also recommended to monitor body metrics.\n")
cat("- Monitor and improve physical health by reducing sedentary behavior and increasing physical activity levels. Aim for at least 150 minutes of moderate aerobic exercise weekly.\n")
cat("- Address mental health proactively by managing stress and seeking professional support when needed. Techniques like mindfulness, yoga, and engaging in hobbies can be helpful.\n")
cat("- Avoid smoking and limit alcohol consumption as these lifestyle factors are associated with higher heart disease risk. Consider joining smoking cessation programs and limit alcohol intake as per health guidelines.\n")


