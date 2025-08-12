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
trainIndex <- createDataPartition(penguins_clean$species, p = 0.8, list = FALSE)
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
  
  # Used to track when the model becomes stable
  stable_100_accuracy_epoch <- NULL
  
  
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
    train_error[epoch] <- total_train_error / nrow(train_features)
    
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
    
    remaining_epochs = epochs - epoch
    
    # Check for stable 100% accuracy
    if (test_accuracy[epoch] == 1) {
      consecutive_100_accuracy <- consecutive_100_accuracy + 1
    } else {
      consecutive_100_accuracy <- 0  # reset the counter if accuracy drops below 100%
    }
    
    # If accuracy is stable at 100% for the remaining epochs, set stable epoch value
    if (test_accuracy[epoch] == 1 && is.null(stable_100_accuracy_epoch)) {
      stable_100_accuracy_epoch <- epoch
    }
  
  }
  return(list(weights = weights, bias = bias, train_error = train_error, test_error = test_error, test_accuracy = test_accuracy, stable_100_accuracy_epoch = stable_100_accuracy_epoch))
}

learning_rates <- seq(0.001, 5, length.out = 50)

all_train_errors <- list()
all_test_errors <- list()
min_test_error <- Inf  
best_lr <- NULL

# Train the model with ranges of lr
for (lr in learning_rates) {
  model <- Perceptron(
    train_features_matrix, 
    test_features_matrix,
    train_labels_num,
    test_labels_num,
    learning_rate = lr, epochs = 100 
  )
  
  all_train_errors[[as.character(lr)]] <- model$train_error
  all_test_errors[[as.character(lr)]] <- model$test_error
  
  # Check if the current test error is the minimum
  test_error <- model$test_error[100]
  # Finds the best learning rate that achieves stable 100% accuracy in the fewest epochs
  if (test_error <= min_test_error && model$stable_100_accuracy_epoch < best_epoch) {
    min_test_error <- test_error
    best_lr <- lr
    best_epoch <- model$stable_100_accuracy_epoch
  }
}

# Output the best learning rate with the minimum test error
print(paste("Optimal Learning Rate:", best_lr))
print(paste("Epochs to reach 100% accuracy:", best_epoch))

# Convert the lists of errors into data frames for plotting
train_errors_dataframe <- data.frame(
  Learning_Rate = rep(learning_rates, each = 100 ),
  Epoch = rep(1:100 , times = length(learning_rates)),
  Error_Rate = unlist(all_train_errors)
)

test_errors_dataframe <- data.frame(
  Learning_Rate = rep(learning_rates, each = 100 ),
  Epoch = rep(1:100 , times = length(learning_rates)),
  Error_Rate = unlist(all_test_errors)
)

# Plot Training Error for each learning rate
ggplot() +
  geom_line(data = train_errors_dataframe, aes(x = Epoch, y = Error_Rate, color = as.factor(Learning_Rate)), alpha = 0.5) +
  scale_color_viridis_d() +
  labs(x = "Epochs", y = "Error Rate", title = "Training Error vs Epochs for Different Learning Rates", color = "Learning Rate") +
  theme_minimal()

# Plot Testing Error for each learning rate
ggplot() +
  geom_line(data = test_errors_dataframe, aes(x = Epoch, y = Error_Rate, color = as.factor(Learning_Rate)), alpha = 0.5) +
  scale_color_viridis_d() +
  labs(x = "Epochs", y = "Error Rate", title = "Testing Error vs Epochs for Different Learning Rates", color = "Learning Rate") +
  theme_minimal()

