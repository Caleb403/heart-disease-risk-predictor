# ---------------------------------------------------
# Heart Disease Prediction - Clean & Explained Script
# ---------------------------------------------------

# Load Necessary Libraries
library(dplyr)            # Data manipulation
library(ggplot2)          # Visualization
library(car)              # VIF for multicollinearity
library(glmnet)           # Regularized regression (Lasso, Ridge, Elastic Net)
library(pROC)             # ROC curve and AUC
library(caret)            # Data preprocessing and splitting
library(tidyr)

glr



# Load Dataset
hrt <- read.csv("D:/STATS PERSONAL/Heart Disease/HeartDiseaseTrain-Test.csv")
glm(hrt$target~.,data=hrt)

model <- glm(target ~ ., data = hrt, family = "binomial")
summary(model)
exp(coef(model))  









# Check for Missing Values (should return 0s ideally)
colSums(is.na(hrt))

# Check for Duplicate Records
hrt[duplicated(hrt), ]                      # Entire duplicated rows
hrt[duplicated(hrt[c("age", "sex")]), ]    # Based on age & sex
hrt[duplicated(hrt[c("age", "sex")]) | duplicated(hrt[c("age", "sex")], fromLast = TRUE), ]  # All involved

# Remove Duplicate Rows
hrt <- distinct(hrt)

# Clean thalassemia column
hrt <- hrt %>%
  mutate(
    thalassemia = na_if(thalassemia, "No"),  # Recode "No" to NA
    vessels_colored_by_fluoroscopy = vessels_colored_by_flourosopy  # Rename the variable
  ) %>%
  select(-vessels_colored_by_flourosopy)  # Remove the old (misspelled) column

# Drop rows with any NA (or use other imputation methods)
hrt <- hrt %>% drop_na() #library(tidyr)

colSums(is.na(hrt))

# Convert Categorical Variables to Factors
hrt<- hrt %>%
  mutate(
    chest_pain_type = factor(chest_pain_type, levels = c(
      "Asymptomatic", "Atypical angina", "Non-anginal pain", "Typical angina"
    )),
    thalassemia = factor(thalassemia, levels = c(
      "Fixed Defect", "Normal", "Reversable Defect"
    )),
    slope = factor(slope, levels = c("Downsloping", "Flat", "Upsloping")),
    exercise_induced_angina = factor(exercise_induced_angina, levels = c("No", "Yes")),
    sex = factor(sex, levels = c("Female", "Male")),
    vessels_colored_by_fluoroscopy = factor(vessels_colored_by_fluoroscopy, levels = c(
      "Zero", "One", "Two", "Three", "Four"
    )),
    target = factor(target, levels = c("0", "1"))  # Ensure binary outcome is a factor
  )

# View Data Structure and Summary
str(hrt)
summary(hrt)

hrt$thalassemia <- factor(gsub("Reversable", "Reversible", hrt$thalassemia))


# ------------------------------------------
# Check for Normality (Visual and Statistical)
# ------------------------------------------

# Histogram + Density Curve: Age
ggplot(hrt, aes(x = age)) +
  geom_histogram(aes(y = ..density..), bins = 20, fill = "skyblue", color = "black") +
  geom_density(color = "red", size = 1) +
  labs(title = "Age Distribution with Density")

# Shapiro-Wilk Test: Checks for normality
shapiro.test(hrt$age)               # p > 0.05 = likely normal
shapiro.test(hrt$cholestoral)
shapiro.test(hrt$resting_blood_pressure)
shapiro.test(hrt$Max_heart_rate)
shapiro.test(hrt$oldpeak)

# ------------------------------------------
# Check for Multicollinearity
# ------------------------------------------

full_model <- glm(target ~ ., data = hrt, family = "binomial")
vif(full_model)                     # VIF < 5 acceptable; GVIF^(1/2Df) < 2 better

# checking correlation
num_vars<-hrt[sapply(hrt,is.numeric)]
cor(num_vars,use = "complete.obs",method = "pearson")

#in my data the continuous variables are not normally distributed but there is no proble because i af using logistic regression

# ------------------------------------------
# Stepwise Logistic Regression (AIC-Based)
# ------------------------------------------

# 🔹 Step 1: Fit a null model (intercept only, no predictors)
null_model <- glm(target ~ 1, data = hrt, family = "binomial")
summary(null_model)

# 🔹 Step 2: Fit a full model with all predictors (assumed already fitted as `full_model`)
# Apply stepwise selection to find an optimal subset of predictors based on AIC
# direction = "both" means it will try adding and removing variables
stepwise_model <- step(
  object = null_model,
  scope = list(lower = null_model, upper = full_model),
  direction = "both",
  trace = TRUE
)


#step(null_model, list(lower = null_model, upper = full_model), direction = "both")


# 🔹 Step 3: View final selected model summary
summary(stepwise_model)
message(
  "\n📍 Key Findings:
- Reversible thalassemia defect ➔ REDUCES odds of heart disease (p < 0.01)
- Chest pain: Typical angina    ➔ STRONGLY reduces disease odds (p < 0.001)
- 1–3 vessels colored           ➔ REDUCE odds of disease significantly (p < 0.001)
- Male sex                      ➔ Associated with lower odds of disease (p < 0.01)
- Higher resting BP             ➔ Slightly lowers odds (p = 0.03)
- Oldpeak                       ➔ Suggests increased risk (borderline significance p ~ 0.05)"
)

# ➤ Look at:
#   - Significant predictors (p < 0.05)
#   - Signs of coefficients (+/- effect on outcome)
#   - AIC value (lower = better fit)

# 🔹 Step 4: Predict probabilities using the final model
pred_prob_step <- predict(stepwise_model, type = "response")

# 🔹 Step 5: Classify observations based on 0.5 cutoff
pred_class_step <- ifelse(pred_prob_step > 0.5, 1, 0)

# 🔹 Step 6: Prepare actual outcomes (convert factor to numeric 0/1)
actual <- as.numeric(as.character(hrt$target))

# 🔹 Step 7: Compute Accuracy
accuracy_step <- mean(pred_class_step == actual)
accuracy_step
# ➤ Accuracy = proportion of correctly classified observations

# 🔹 Step 8: Confusion Matrix and Performance Metrics
# Convert to labeled factor for better readability
pred_class_named <- factor(pred_class_step, levels = c(0, 1), labels = c("No Disease", "Disease"))
actual_named <- factor(actual, levels = c(0, 1), labels = c("No Disease", "Disease"))


cm <- caret::confusionMatrix(pred_class_named, actual_named)
cm



# 🔹 Step 9: Plot ROC Curve and calculate AUC
# It shows how well your model separates the two classes (e.g., Disease vs No Disease)
library(pROC)
roc_step <- roc(actual, pred_prob_step)

# Plot the ROC curve
plot(roc_step, col = "red", main = "ROC Curve - Stepwise Logistic Regression")
legend("bottomright", legend = paste("AUC =", round(auc(roc_step), 3)), col = "red", lwd = 2)
auc(roc_step)
# Interpretation:
# AUC ~ 1.0 ➔ Excellent classifier
# AUC ~ 0.5 ➔ No discriminative power (random)
# The higher the AUC, the better the model at distinguishing between classes

# ⚠️ Note:
# Stepwise methods can overfit. Always validate with test set or cross-validation.

# 🔹 Step 10: Cross-Validation Code (Using caret)
library(caret)

# Define cross-validation method: 10-fold CV
cv_ctrl <- trainControl(method = "cv", number = 10)

# Define formula from stepwise model (only selected predictors)
stepwise_formula <- target ~ thalassemia + vessels_colored_by_fluoroscopy +
  chest_pain_type + oldpeak + slope + sex +
  resting_blood_pressure + exercise_induced_angina

# Train logistic model using 10-fold CV
cv_model <- train(
  form = stepwise_formula,
  data = hrt,
  method = "glm",
  family = "binomial",
  trControl = cv_ctrl
)

# View CV results
print(cv_model)

# Interpretation tables (Accuracy & Kappa):
# | Accuracy | Interpretation                       |
# | -------- | ------------------------------------ |
# | ≥ 90%    | Excellent (rare for real-world data) |
# | 80–89%   | Very Good                            |
# | 70–79%   | Acceptable                           |
# | < 70%    | Poor or underfitting                 |

# | Kappa Value | Interpretation     |
# | ----------- | ------------------ |
# | < 0.2       | Poor agreement     |
# | 0.21–40   | Fair               |
# | 0.41–60   | Moderate           |
# | 0.61–80   | Substantial (Good) |
# | > 0.80      | Almost perfect     |









# Save your model to a specific directory
#dir.create("models")  # Only needs to be run once -creating sub folder
# Show names of variables the model was trained on
attr(stepwise_model$terms, "term.labels")
str(model.frame(stepwise_model))
write.csv(hrt, "D:/STATS PERSONAL/Heart Disease/HeartDiseaseApp/heart_data.csv", row.names = FALSE)

saveRDS(stepwise_model, file = "models/stepwise_logistic_model.rds")
levels(factor(hrt$thalassemia))



getwd()
list.files()
names(attr(stepwise_model$terms, "dataClasses"))
levels(hrt$vessels_colored_by_fluoroscopy)


# original data
# It is composed of 14 attributes which are age, sex, 
# chest pain type, resting blood pressure, serum cholesterol, 
# fasting blood sugar, resting electrocardiographic results, 
# maximum heart rate achieved, exercise-induced angina, 
# oldpeak — ST depression induced by exercise relative to rest, 
# the slope of the peak exercise ST segment, number of major vessels 
# and Thalassemia.
str(hrt)
summary(hrt)
library(shinycssloaders)  # Add this with your other library calls

# -------------------------------------------------------------
# Lasso Logistic Regression (L1 Penalty - Feature Selection)
# -------------------------------------------------------------

# Lasso is useful for automatic variable selection and regularization
# It shrinks less important coefficients to zero, helping reduce overfitting

# Step 1: Create the feature matrix (x) and outcome vector (y)
x <- model.matrix(target ~ ., data = hrt)[, -1]  #creates a design matrix – it converts all 
                                                # predictors (including categorical ones) into 
                                                # numeric form suitable for machine learning (like dummy variables).
y <- as.numeric(as.character(hrt$target))  # Convert target factor to numeric (0/1)

# Step 2: Fit the Lasso model using cross-validation to select lambda
cv_lasso <- cv.glmnet(x, y, alpha = 1, family = "binomial")

# Plot cross-validation curve: Helps choose best penalty (lambda)
plot(cv_lasso, main = "Lasso CV Curve")
# 📈 Look for lambda.min — the value that minimizes prediction error

# Step 3: View coefficients at best lambda
coef(cv_lasso, s = "lambda.min")
# 🧾 Variables with coefficient ≠ 0 are retained in the model
#     Those with "." were shrunk to zero → not important

# Step 4: Predict probabilities and classify observations
pred_prob <- predict(cv_lasso, newx = x, s = "lambda.min", type = "response")
pred_class <- ifelse(pred_prob > 0.5, 1, 0)

# Step 5: Model Accuracy (proportion of correctly predicted outcomes)
mean(pred_class == y)
# ✅ A higher value (e.g., > 0.85) indicates good overall performance

# Step 6: Confusion Matrix - To understand prediction quality
table(Predicted = pred_class, Actual = y)
# 📊 Helps calculate:
#   - True Positives (TP): Correctly predicted '1'
#   - True Negatives (TN): Correctly predicted '0'
#   - False Positives (FP): Predicted '1' but actually '0'
#   - False Negatives (FN): Predicted '0' but actually '1'
#((((( interpretation of above
# Confusion Matrix Analysis (Binary Classification)
# --------------------------------------------------
# Confusion Matrix:
#               Actual
# Predicted     0 (Negative)    1 (Positive)
#      0        TN = 114        FN = 16
#      1        FP = 24         TP = 148

# Total observations = 114 + 16 + 24 + 148 = 302

# 1. Accuracy: How often the model is correct
# Accuracy = (TP + TN) / Total
# Accuracy = (148 + 114) / 302 ≈ 86.8%

# 2. Sensitivity (Recall / True Positive Rate):
# Sensitivity = TP / (TP + FN)
# Sensitivity = 148 / (148 + 16) ≈ 90.2%
# Interpretation: Correctly identifies 90.2% of actual positives

# 3. Specificity (True Negative Rate):
# Specificity = TN / (TN + FP)
# Specificity = 114 / (114 + 24) ≈ 82.6%
# Interpretation: Correctly identifies 82.6% of actual negatives

# 4. Precision (Positive Predictive Value, PPV):
# Precision = TP / (TP + FP)
# Precision = 148 / (148 + 24) ≈ 86.0%
# Interpretation: 86% of predicted positives are actually positive

# 5. F1-Score: Harmonic mean of precision and recall
# F1 = 2 * (Precision * Recall) / (Precision + Recall)
# F1 = 2 * (0.86 * 0.902) / (0.86 + 0.902) ≈ 88.0%

# 6. Negative Predictive Value (NPV):
# NPV = TN / (TN + FN)
# NPV = 114 / (114 + 16) ≈ 87.7%
# Interpretation: When model predicts negative, it's correct 87.7% of the time

# 7. False Positive Rate (FPR):
# FPR = FP / (FP + TN)
# FPR = 24 / (24 + 114) ≈ 17.4%
# Interpretation: 17.4% of healthy cases are wrongly classified as diseased

# 8. False Negative Rate (FNR):
# FNR = FN / (FN + TP)
# FNR = 16 / (16 + 148) ≈ 9.8%
# Interpretation: 9.8% of actual positive cases are missed

# 9. Fβ-Score:
# General form: Fβ = (1 + β^2) * (Precision * Recall) / ((β^2 * Precision) + Recall)
# F2-Score prioritizes recall (~87.1%), F0.5-Score prioritizes precision (~86.5%)

# 10. Matthews Correlation Coefficient (MCC):
# MCC = (TP * TN - FP * FN) /
#       sqrt((TP + FP)(TP + FN)(TN + FP)(TN + FN))
# MCC ≈ 0.73
# Interpretation:
# +1: Perfect prediction
#  0: No better than random
# -1: Totally wrong prediction )))))

# Step 7: ROC Curve and AUC - Measures model's ability to discriminate true positive and negative
roc_curve <- roc(y, as.numeric(pred_prob))  # Convert matrix to vector
plot(roc_curve, col = "blue", main = "ROC Curve - Lasso")

# Calculate Area Under Curve (AUC)
auc(roc_curve)
# 📈 AUC close to 1.0 → Excellent discrimination
# AUC ≈ 0.5 → Model is no better than guessing

# Interpretation Guide:
#   - AUC > 0.9: Excellent
#   - AUC 0.8–0.9: Good
#   - AUC 0.7–0.8: Fair
#   - AUC < 0.7: Poor

# -------------------------------------------------------------
# Visualizing Important Predictors (Non-Zero Coefficients Only)
# -------------------------------------------------------------

# Convert sparse matrix of coefficients to data frame
coef_df <- as.data.frame(as.matrix(coef(cv_lasso, s = "lambda.min")))
coef_df$Variable <- rownames(coef_df)

# Plot only non-zero coefficients (excluding intercept)
library(ggplot2)
ggplot(subset(coef_df, s0 != 0 & Variable != "(Intercept)"),
       aes(x = reorder(Variable, abs(s0)), y = s0)) +
  geom_col(fill = "skyblue") +
  coord_flip() +
  labs(title = "Important Predictors (Lasso)", y = "Coefficient", x = "")
# 📊 Interpretation:
#   - Bars farther from 0 → stronger influence
#   - Positive coefficients → increase heart disease risk
#   - Negative coefficients → protective effect (reduce risk)

# ✅ Useful for understanding which variables Lasso deemed most important.


# Ridge Logistic Regression (L2 Regularization via glmnet)
# ---------------------------------------------------------

# 🔹 Step 1: Load glmnet and prepare design matrix
# `x` should be a matrix of predictors (no missing data)
# `y` should be a numeric/factor response variable (0/1 for binary)
# Ensure categorical variables are one-hot encoded automatically via model.matrix()

library(glmnet)

# 🔹 Step 2: Perform cross-validated Ridge regression
# alpha = 0 → Ridge penalty (L2)
cv_ridge <- cv.glmnet(x, y, alpha = 0, family = "binomial")

# 🔹 Step 3: Plot the cross-validation curve (deviance vs. log(lambda))
plot(cv_ridge, main = "Ridge CV Curve")

# 🔹 Step 4: Extract coefficients at the lambda that minimizes cross-validated deviance
coef(cv_ridge, s = "lambda.min")
# ➤ Use this to interpret predictor influence.
# ➤ Coefficients are shrunk toward 0 due to L2 penalty (especially for correlated predictors)

# 🔹 Step 5: Predict probabilities on the training data
pred_prob_ridge <- predict(cv_ridge, newx = x, s = "lambda.min", type = "response")

# 🔹 Step 6: Classify based on threshold of 0.5
pred_class_ridge <- ifelse(pred_prob_ridge > 0.5, 1, 0)

# 🔹 Step 7: Compute overall accuracy
accuracy_ridge <- mean(pred_class_ridge == y)
print(paste("Accuracy (Ridge):", round(accuracy_ridge, 3)))
# ➤ ~87.7% correct classification rate

# 🔹 Step 8: Confusion Matrix
conf_matrix_ridge <- table(Predicted = pred_class_ridge, Actual = y)
print(conf_matrix_ridge)
# ➤ Helps derive metrics like:
#   - True Positives (TP)
#   - True Negatives (TN)
#   - False Positives (FP)
#   - False Negatives (FN)

# 🔹 Step 9: Plot ROC Curve and calculate AUC
library(pROC)

# Convert prediction from matrix to numeric vector
roc_ridge <- roc(y, as.vector(pred_prob_ridge))

# Plot ROC curve
plot(roc_ridge, col = "darkgreen", main = "ROC Curve - Ridge Logistic Regression")
abline(a = 0, b = 1, lty = 2, col = "gray")  # diagonal reference line

# Add AUC to plot
auc_val_ridge <- auc(roc_ridge)
legend("bottomright", legend = paste("AUC =", round(auc_val_ridge, 3)), col = "darkgreen", lwd = 2)
print(paste("AUC (Ridge):", round(auc_val_ridge, 3)))
# ➤ AUC = 0.9386 → Excellent model discriminative ability

# 📊 ROC Curve Interpretation:
#   - X-axis: False Positive Rate (1 - Specificity)
#   - Y-axis: True Positive Rate (Sensitivity)
#   - AUC ~ 1.0 → Perfect classifier
#   - AUC ~ 0.5 → No better than random guessing

# ⚠️ Note:
# Ridge regression handles multicollinearity well and avoids overfitting
# However, coefficients are harder to interpret due to shrinkage
# Always validate performance using test data or cross-validation folds


# Elastic Net Logistic Regression (L1 + L2 Regularization)
# --------------------------------------------------------

# 🔹 Step 1: Perform cross-validated Elastic Net regression
# alpha = 0.5 → balance between Ridge (L2) and Lasso (L1)
cv_elastic <- cv.glmnet(x, y, alpha = 0.5, family = "binomial")

# 🔹 Step 2: Plot the CV curve (mean deviance vs. log(lambda))
plot(cv_elastic, main = "Elastic Net CV Curve")

# 🔹 Step 3: Extract coefficients at optimal lambda
coef(cv_elastic, s = "lambda.min")
# ➤ Zero coefficients mean Lasso (L1) has excluded them (automatic variable selection)
# ➤ Keeps relevant predictors while shrinking others

# 🔹 Step 4: Predict probabilities on training data
pred_prob_elastic <- predict(cv_elastic, newx = x, s = "lambda.min", type = "response")

# 🔹 Step 5: Convert probabilities to binary class predictions (cutoff = 0.5)
pred_class_elastic <- ifelse(pred_prob_elastic > 0.5, 1, 0)

# 🔹 Step 6: Compute accuracy
accuracy_elastic <- mean(pred_class_elastic == y)
print(paste("Accuracy (Elastic Net):", round(accuracy_elastic, 3)))
# ➤ Output: ~86.8% correct predictions

# 🔹 Step 7: Confusion Matrix
conf_matrix_elastic <- table(Predicted = pred_class_elastic, Actual = y)
print(conf_matrix_elastic)
# ➤ Helps calculate:
#   - TP = 148
#   - TN = 114
#   - FP = 24
#   - FN = 16

# 🔹 Step 8: Plot ROC Curve and calculate AUC
library(pROC)

# Fix: convert prediction to numeric vector
roc_elastic <- roc(y, as.vector(pred_prob_elastic))

# Plot ROC
plot(roc_elastic, col = "orange", main = "ROC Curve - Elastic Net")
abline(a = 0, b = 1, lty = 2, col = "gray")

# AUC (Area Under Curve)
auc_val_elastic <- auc(roc_elastic)
legend("bottomright", legend = paste("AUC =", round(auc_val_elastic, 3)), col = "orange", lwd = 2)
print(paste("AUC (Elastic Net):", round(auc_val_elastic, 3)))
# ➤ AUC = 0.9373 → Excellent discrimination

# 🔹 Step 9: Visualize non-zero coefficients
# Convert sparse matrix to data frame
coef_df_elastic <- as.data.frame(as.matrix(coef(cv_elastic, s = "lambda.min")))
coef_df_elastic$Variable <- rownames(coef_df_elastic)
colnames(coef_df_elastic)[1] <- "Coefficient"

# Plot only non-zero and non-intercept terms
library(ggplot2)

ggplot(subset(coef_df_elastic, Coefficient != 0 & Variable != "(Intercept)"),
       aes(x = reorder(Variable, abs(Coefficient)), y = Coefficient)) +
  geom_col(fill = "orange") +
  coord_flip() +
  labs(title = "Important Predictors (Elastic Net)",
       y = "Coefficient", x = "")
# ➤ Helps interpret most influential predictors

# 📊 Interpretation Tips:
#   - Coefficients with large magnitude (positive or negative) influence prediction more
#   - Coefficients = 0 → dropped (irrelevant for model)
#   - Elastic Net balances variable selection (like LASSO) with stability (like Ridge)

# ⚠️ Note:
# Elastic Net is great when:
#   - You suspect multicollinearity among predictors
#   - You want automatic feature selection and regularization
# Always validate using test set or cross-validation to prevent overfitting

## ------------------------------------------
# Principal Component Analysis (PCA + Logistic Regression) with Cross-Validation
# ------------------------------------------

# 🔹 Step 1: Create Dummy Variables (One-hot encoding)
# Removes intercept column from model.matrix ([:, -1])
hrt_dummy <- model.matrix(target ~ ., data = hrt)[, -1]

# 🔹 Step 2: Apply PCA
# Centering & scaling ensures fair comparison between variables
pca_result <- prcomp(hrt_dummy, center = TRUE, scale. = TRUE)

# 🔹 Step 3: Scree Plot to visualize explained variance
plot(pca_result, type = "l", main = "Scree Plot")

# 🔹 Step 4: Cumulative Variance Explained
cum_var <- summary(pca_result)$importance[3, ]
cbind(PC = 1:length(cum_var), CumVar = round(cum_var, 3))
# ➤ Helps decide how many PCs to keep
# ➤ Example: PC10 explains ~74% of total variance

# 🔹 Step 5: Select top N principal components (e.g., first 10 PCs)
pca_data <- pca_result$x[, 1:10]
pca_df <- as.data.frame(pca_data)

# Add target variable to PCA-transformed data
pca_df$target <- factor(y)

# 🔹 Step 6: Define 10-fold Cross-Validation settings
library(caret)
set.seed(123)  # for reproducibility
ctrl <- trainControl(method = "cv", number = 10)

# 🔹 Step 7: Fit Logistic Regression on principal components with CV
pca_cv_model <- train(target ~ ., 
                      data = pca_df, 
                      method = "glm", 
                      family = "binomial", 
                      trControl = ctrl)

# 🔹 Step 8: Review cross-validated model results
print(pca_cv_model)
# ➤ Includes cross-validated Accuracy, Kappa, and resampling stats
#Interpretation: “On average, the model correctly classified 85.1% 
#of the cases across the 10 folds, with a substantial agreement 
#between predicted and actual classes (Kappa = 0.678).”

# 🔹 Step 9: Predict probabilities using the cross-validated model
pred_prob_pca <- predict(pca_cv_model, type = "prob")[,2]  # probability for class 1

# 🔹 Step 10: Classify observations based on 0.5 cutoff
pred_class_pca <- ifelse(pred_prob_pca > 0.5, 1, 0)

# 🔹 Step 11: Compute Accuracy
accuracy_pca <- mean(pred_class_pca == y)
print(paste("Accuracy (PCA + Logistic CV):", round(accuracy_pca, 3)))
# ➤ Accuracy = ~85.1% (may vary slightly due to CV)

# 🔹 Step 12: Confusion Matrix
conf_matrix_pca <- table(Predicted = pred_class_pca, Actual = y)
print(conf_matrix_pca)
# TP = correctly predicted positives
# TN = correctly predicted negatives
# FP = false alarms
# FN = missed positives

# 🔹 Step 13: ROC Curve & AUC
library(pROC)
roc_pca <- roc(y, pred_prob_pca)

# Plot ROC curve
plot(roc_pca, col = "purple", main = "ROC Curve - PCA + Logistic (CV)")
abline(a = 0, b = 1, lty = 2, col = "gray")

# Compute AUC
auc_val_pca <- auc(roc_pca)
legend("bottomright", legend = paste("AUC =", round(auc_val_pca, 3)), col = "purple", lwd = 2)
print(paste("AUC (PCA + Logistic CV):", round(auc_val_pca, 3)))
# ➤ AUC = ~0.930 → Excellent discrimination ability

# 📌 Notes:
# - PCA reduces dimensionality, removes multicollinearity
# - May hurt interpretability since PCs are not original features
# - Keep enough PCs to preserve variance while avoiding overfitting

# 🧠 When to use PCA:
# ✔️ High multicollinearity
# ✔️ Too many predictors
# ✔️ You prioritize model performance over variable interpretability

# ⚠️ Tip:
# Always validate performance on test data or use cross-validation

# 🧠 What is Cross-Validation (CV)?
#   Cross-validation is a model validation technique used to assess 
# how well your model performs on unseen data. It helps prevent 
# overfitting (memorizing training data) and gives a more reliable estimate of accuracy.

# 🔄 How It Works (Intuition)
# Instead of training and testing your model on the same dataset, 
# cross-validation splits the data multiple times:

# ▶️ Example: 5-Fold Cross-Validation
# Split your data into 5 equal parts (folds).
# Train on 4 parts, test on the remaining 1.
# Repeat this process 5 times, each time using a different part as the test set.
# Average the results (accuracy, AUC, etc.).

# Types of cross validation
# | Type                      | Description                                        |
# |---------------------------|----------------------------------------------------|
# | **K-Fold**                | Most common (e.g., 5 or 10 folds)                  |
# | **Leave-One-Out (LOOCV)** | Each sample is its own test set (slow, accurate)   |
# | **Repeated K-Fold**       | K-fold done multiple times for more stability      |
# | **Stratified K-Fold**     | Preserves class balance (great for classification) |

