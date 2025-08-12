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

# Define the Perceptron Function
Perceptron <- function(learning_rate, hidden_neurons, epochs) {
  sigmoid <- function(x) {
    return(1 / (1 + exp(-x)))
  }
  
  derivatives_sigmoid <- function(x) {
    return(x * (1 - x))
  }
  
  # Initialise network and weights
  initialise_neural_network <- function(train_features_matrix, train_labels_num) {
    input_neurons <- ncol(train_features_matrix)
    output_neurons <- length(unique(train_labels_num))
    
    weights <- matrix(rnorm(input_neurons * hidden_neurons, mean = 0, sd = 1), input_neurons, hidden_neurons)
    biases <- runif(hidden_neurons)
    
    weights_out <- matrix(rnorm(hidden_neurons * output_neurons, mean = 0, sd = 1), hidden_neurons, output_neurons)
    biases_out <- runif(output_neurons)
    
    return(list(weights = weights, biases = biases, weights_out = weights_out, biases_out = biases_out))
  }
  
  # Backpropagation using chain rule
  backpropagation <- function(features, actual_output, predicted_output, hidden_output, weights, biases, weights_out, biases_out) {
    error <- actual_output - predicted_output
    d_output <- error * derivatives_sigmoid(predicted_output)
    error_hidden_layer <- d_output %*% t(weights_out)
    d_hidden_layer <- error_hidden_layer * derivatives_sigmoid(hidden_output)
    
    # Update weights and biases
    weights_out <- weights_out + t(hidden_output) %*% d_output * learning_rate
    biases_out <- biases_out + colSums(d_output) * learning_rate
    weights <- weights + t(features) %*% d_hidden_layer * learning_rate
    biases <- biases + colSums(d_hidden_layer) * learning_rate
    
    return(list(weights = weights, biases = biases, weights_out = weights_out, biases_out = biases_out))
  }
  
  train <- function(train_features_matrix, train_labels_num, test_features_matrix, test_labels_num) {
    network <- initialise_neural_network(train_features_matrix, train_labels_num)
    
    train_error <- numeric(epochs)
    test_error <- numeric(epochs)
    test_accuracy <- numeric(epochs)
    
    for (epoch in 1:epochs) {
      total_train_error <- 0
      # Forward propagation for training
      hidden_input <- train_features_matrix %*% network$weights + 
        matrix(rep(network$biases, nrow(train_features_matrix)), nrow = nrow(train_features_matrix), byrow = TRUE)
      hidden_output <- sigmoid(hidden_input)
      
      output_layer_input <- hidden_output %*% network$weights_out + 
        matrix(rep(network$biases_out, nrow(hidden_output)), nrow = nrow(hidden_output), byrow = TRUE)
      predicted_output <- sigmoid(output_layer_input)
      
      actual_output <- matrix(0, nrow = nrow(train_features_matrix), ncol = length(unique(train_labels_num)))
      for (i in 1:nrow(train_features_matrix)) {
        actual_output[i, train_labels_num[i]] <- 1
      }
      
      # Backpropagation and weight updates
      network <- backpropagation(
        train_features_matrix, actual_output, 
        predicted_output, hidden_output, 
        network$weights, network$biases, network$weights_out, network$biases_out
      )
      # Calculate the training error for the current epoch
      train_predicted_labels <- apply(predicted_output, 1, which.max)
      total_train_error <- sum(train_predicted_labels != train_labels_num)
      train_error[epoch] <- total_train_error / nrow(train_features_matrix)
      
      # Forward propagation for testing
      hidden_input_test <- test_features_matrix %*% network$weights + 
        matrix(rep(network$biases, nrow(test_features_matrix)), nrow = nrow(test_features_matrix), byrow = TRUE)
      hidden_output_test <- sigmoid(hidden_input_test)
      
      output_layer_input_test <- hidden_output_test %*% network$weights_out + 
        matrix(rep(network$biases_out, nrow(hidden_output_test)), nrow = nrow(hidden_output_test), byrow = TRUE)
      predicted_output_test <- sigmoid(output_layer_input_test)
      
      # Calculate teh testing error for the current epoch
      test_predicted_labels <- apply(predicted_output_test, 1, which.max)
      test_accuracy[epoch] <- sum(test_predicted_labels == test_labels_num) / nrow(test_features_matrix)
      total_test_error <- sum(test_predicted_labels != test_labels_num)
      test_error[epoch] <- total_test_error / nrow(test_features_matrix)
      
      print(paste("Epoch:", epoch, "Testing Accuracy:", test_accuracy[epoch]))
    }
    
    return(list(weights = network$weights, weights_out = network$weights_out, biases = network$biases, biases_out = network$biases_out, 
                train_error = train_error, test_error = test_error, test_accuracy = test_accuracy))
  }
  
  return(list(
    train = train
  ))
}

# Train the model
model <- Perceptron(learning_rate = 0.001, hidden_neurons = 4, epochs = 1400)$train(
  train_features_matrix = train_features_matrix, 
  train_labels_num = train_labels_num, 
  test_features_matrix = test_features_matrix, 
  test_labels_num = test_labels_num
)

train_test_error_dataframe <- data.frame(
  Epochs = rep(1:1400, 2),
  Error_Rate = c(model$train_error, model$test_error),
  Error_Type = rep(c("Train Error", "Test Error"), each = 1400)
)

test_accuracy_dataframe <- data.frame(
  Epochs = 1:1400,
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



# Forward propagation on the test set using the final trained weights
hidden_input_test <- test_features_matrix %*% model$weights + 
  matrix(rep(model$biases, nrow(test_features_matrix)), nrow = nrow(test_features_matrix), byrow = TRUE)
hidden_output_test <- 1 / (1 + exp(-hidden_input_test))  # Sigmoid calculation since the function cant be accessed

output_layer_input_test <- hidden_output_test %*% model$weights_out + 
  matrix(rep(model$biases_out, nrow(hidden_output_test)), nrow = nrow(hidden_output_test), byrow = TRUE)
predicted_output_test <- 1 / (1 + exp(-output_layer_input_test))  # Sigmoid calculation since the function cant be accessed

test_predictions <- apply(predicted_output_test, 1, which.max)

# Calculate accuracy
overall_accuracy <- sum(test_predictions == test_labels_num) / nrow(test_features_matrix)
(paste("Overall Test Accuracy:", round(overall_accuracy * 100, 2), "%"))
