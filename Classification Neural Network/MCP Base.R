install.packages("dplyr")
install.packages("caret")
install.packages("ggplot2")
install.packages("palmerpenguins")
library(dplyr)
library(caret)
library(ggplot2)
library(palmerpenguins)

data("penguins", package = "palmerpenguins")
penguins_clean <- na.omit(penguins)  # Handle missing values by omitting

# Include island in numeric form
penguins_clean$island_num <- as.numeric(factor(penguins_clean$island))

set.seed(1237)
trainIndex <- createDataPartition(penguins_clean$species, p = 0.9, list = FALSE)
train_data <- penguins_clean[trainIndex, ]
test_data <- penguins_clean[-trainIndex, ]

# Select only the numeric feature columns
numeric_features <- c("island_num", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")

# Standardise the features
scaler <- preProcess(train_data[, numeric_features], method = c("center", "scale"))
train_features_scaled <- predict(scaler, train_data[, numeric_features])
test_features_scaled <- predict(scaler, test_data[, numeric_features])

# Convert features to matrix
train_features_matrix <- as.matrix(train_features_scaled)
test_features_matrix <- as.matrix(test_features_scaled)

# Prepare labels
train_labels <- as.factor(train_data$species)
test_labels <- as.factor(test_data$species)
train_labels_num <- as.numeric(train_labels)
test_labels_num <- as.numeric(test_labels)

# Define the Perceptron function
Perceptron <- function(train_features_matrix, test_features_matrix, train_labels_num, test_labels_num, learning_rate, epochs) {
  # Initialise weights and bias
  num_of_features <- ncol(train_features_matrix)
  num_of_classes <- length(unique(train_labels_num))
  weights <- matrix(runif(num_of_features * num_of_classes, -0.5, 0.5), nrow = num_of_features)
  bias <- runif(num_of_classes, -0.5, 0.5)
  
  train_error <- numeric(epochs)
  test_error <- numeric(epochs)
  test_accuracy <- numeric(epochs)
  
  # Training loop
  for (epoch in 1:epochs) {
    total_train_error <- 0
    total_test_error <- 0
    correct_predictions <- 0
    
    for (i in 1:nrow(train_features_matrix)) {
      row <- train_features_matrix[i, ]
      actual_class <- train_labels_num[i]
      score <- row %*% weights + bias
      predicted_class <- which.max(score)
      
      if (predicted_class != actual_class) {
        total_train_error <- total_train_error + 1
        weights[, actual_class] <- weights[, actual_class] + learning_rate * row
        bias[actual_class] <- bias[actual_class] + learning_rate
        weights[, predicted_class] <- weights[, predicted_class] - learning_rate * row
        bias[predicted_class] <- bias[predicted_class] - learning_rate
      }
    }
    # Calculate the training error for the current epoch
    train_error[epoch] <- total_train_error / nrow(train_features_matrix)
    
    for (i in 1:nrow(test_features_matrix)) {
      row <- test_features_matrix[i, ]
      actual_class <- test_labels_num[i]
      score <- row %*% weights + bias
      predicted_class <- which.max(score)
      
      if (predicted_class != actual_class) {
        total_test_error <- total_test_error + 1
      } else {
        correct_predictions <- correct_predictions + 1
      }
    }
    # Calculate teh testing error and accuracy for the current epoch
    test_error[epoch] <- total_test_error / nrow(test_features_matrix)
    test_accuracy[epoch] <- correct_predictions / nrow(test_features_matrix)
    print(paste("Epoch:", epoch, "Testing Accuracy:", test_accuracy[epoch]))
    
  }
  return(list(weights = weights, bias = bias, train_error = train_error, test_error = test_error, test_accuracy = test_accuracy))
}

# Train the model
model <- Perceptron(
  train_features_matrix, 
  test_features_matrix,
  train_labels_num,
  test_labels_num,
  learning_rate = 0.817163265306122, epochs = 100
)

train_test_error_dataframe <- data.frame(
  Epochs = rep(1:100, 2),
  Error_Rate = c(model$train_error, model$test_error),
  Error_Type = rep(c("Train Error", "Test Error"), each = 100)
)

test_accuracy_dataframe <- data.frame(
  Epochs = 1:100,
  Test_Accuracy = model$test_accuracy
)

# Plot Training and Testing Error on the same graph
ggplot(train_test_error_dataframe, aes(x = Epochs, y = Error_Rate, color = Error_Type)) +
  geom_line() + scale_color_manual(values = c("Train Error" = "blue", "Test Error" = "red")) +
  labs(x = "Epochs", 
       y = "Error Rate", 
       title = "Training and Testing Error vs Epochs",
       color = "Error Type") +  # Legend title
  theme_minimal()

# Plot Testing Accuracy on a separate graph
ggplot(test_accuracy_dataframe, aes(x = Epochs, y = Test_Accuracy)) +
  geom_line(color = "red") +
  labs(x = "Epochs", y = "Testing Accuracy", title = "Testing Accuracy vs Epochs") +
  theme_minimal()

# Testing the data one last time with the final weights etc to get overall accuracy
correct_predictions <- 0

for (i in 1:nrow(test_features_matrix)) {
  row <- test_features_matrix[i, ]
  scores <- row %*% model$weights + model$bias
  predicted_class <- which.max(scores)
  if (predicted_class == test_labels_num[i]) {
    correct_predictions <- correct_predictions + 1
  }
}

overall_accuracy <- correct_predictions / nrow(test_features_matrix)
print(paste("Overall Test Accuracy:", round(overall_accuracy * 100, 2), "%"))


