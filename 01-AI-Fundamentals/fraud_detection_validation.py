import numpy as np
import matplotlib.pyplot as plt
from evaluate_model import evaluate_model

# Features:
# Transaction amount (in thousands)
# Foreign transaction (0 or 1)
# Unusual location (0 or 1)

X = np.array([
    [0.1, 0, 0],
    [0.5, 0, 0],
    [8.0, 1, 1],
    [5.0, 1, 0],
    [0.2, 0, 0],
    [1.0, 0, 1],
    [9.0, 1, 1],
    [2.0, 0, 0]
])

# Known labels
y = np.array([0, 0, 1, 1, 0, 0, 1, 0])

print("Features:", X)

print("Labels:", y)

print("XShape:", X.shape)

print("Y Shape:", y.shape)

weights = np.zeros(3)

bias = 0.0

print("Weights:", weights)

print("Bias:", bias)

z = np.dot(X, weights) + bias

print("Logits:", z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

y_pred = sigmoid(z)

print("Predicted probabilities:", y_pred)


def loss_function(y, y_pred):

    # Prevent log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

    loss = -(y * np.log(y_pred) +
             (1 - y) * np.log(1 - y_pred))

    return np.mean(loss)


loss = loss_function(y, y_pred)

print("Initial loss:", loss)

# Difference between prediction and actual label
error = y_pred - y

print("Prediction errors:", error)

N = len(y)

dw = np.dot(X.T, error) / N

db = np.mean(error)

print("Weight gradients:", dw)

print("Bias gradient:", db)

learning_rate = 0.1

weights = weights - learning_rate * dw

bias = bias - learning_rate * db

print("Updated weights:", weights)
print("Updated bias:", bias)

learning_rate = 0.1

weights = weights - learning_rate * dw

bias = bias - learning_rate * db

print("Updated weights:", weights)
print("Updated bias:", bias)

z = np.dot(X, weights) + bias

y_pred = sigmoid(z)

new_loss = loss_function(y, y_pred)

print("Initial loss:", loss)

print("New loss:", new_loss)

print("Loss reduction:", loss - new_loss)

print("Predictions:", y_pred)


# Initialize model parameters
weights = np.zeros(3)
bias = 0.0

# Hyperparameters
learning_rate = 0.1
epochs = 1000

loss_history = []
N = len(y)

# Validation dataset
X_val = np.array([
    [0.4, 0, 0],
    [7.0, 1, 1],
    [1.5, 0, 1],
    [4.5, 1, 1],
    [6.0, 0, 0],
    [0.5, 1, 1]
])

# Actual labels
y_val = np.array([0, 1, 0, 1, 0, 1])

weights = np.zeros(3)
bias = 0.0

learning_rate = 0.1
epochs = 1000

train_loss_history = []
val_loss_history = []

N = len(y)

for epoch in range(epochs):

    # Training forward pass
    y_pred = sigmoid(np.dot(X, weights) + bias)

    # Calculate gradients using training data
    error = y_pred - y
    dw = np.dot(X.T, error) / N
    db = np.mean(error)

    # Update model parameters
    weights -= learning_rate * dw
    bias -= learning_rate * db

    # Calculate training loss
    train_pred = sigmoid(np.dot(X, weights) + bias)
    train_loss = loss_function(y, train_pred)

    # Calculate validation loss
    val_pred = sigmoid(np.dot(X_val, weights) + bias)
    val_loss = loss_function(y_val, val_pred)

    train_loss_history.append(train_loss)
    val_loss_history.append(val_loss)

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}"
        )
    

plt.plot(train_loss_history, label="Training Loss")
plt.plot(val_loss_history, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.legend()
plt.grid(True)
plt.show()

print("Final weights:", weights)
print("Final bias:", bias)

final_predictions = sigmoid(np.dot(X, weights) + bias)
print("Final loss:", loss_function(y, final_predictions))


X_test = np.array([
    [0.3, 0, 0],
    [7.5, 1, 1],
    [0.8, 0, 1],
    [6.0, 1, 0]
])

probabilities = sigmoid(
    np.dot(X_test, weights) + bias
)

predictions = (probabilities >= 0.5).astype(int)

for i in range(len(X_test)):
    print(
        f"Transaction: {X_test[i]}, "
        f"Probability: {probabilities[i]:.4f}, "
        f"Fraud: {predictions[i]}"
    )

# Perform inference on validation data
val_probabilities = sigmoid(
    np.dot(X_val, weights) + bias
)

# Classification threshold
threshold = 0.5

# Convert probabilities into classifications
val_predictions = (
    val_probabilities >= threshold
).astype(int)

print("Probabilities:", val_probabilities)
print("Predictions:", val_predictions)
print("Actual labels:", y_val)


TP = np.sum((val_predictions == 1) & (y_val == 1))
TN = np.sum((val_predictions == 0) & (y_val == 0))
FP = np.sum((val_predictions == 1) & (y_val == 0))
FN = np.sum((val_predictions == 0) & (y_val == 1))

print("True Positives:", TP)
print("True Negatives:", TN)
print("False Positives:", FP)
print("False Negatives:", FN)

accuracy = (TP + TN) / len(y_val)

precision = TP / (TP + FP) if TP + FP > 0 else 0

recall = TP / (TP + FN) if TP + FN > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print(f"Accuracy:  {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")
print(f"F1 Score:  {f1:.2%}")

# Evaluate different classification thresholds

for threshold in [0.3, 0.5, 0.7, 0.9]:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    TP = np.sum((predictions == 1) & (y_val == 1))
    TN = np.sum((predictions == 0) & (y_val == 0))
    FP = np.sum((predictions == 1) & (y_val == 0))
    FN = np.sum((predictions == 0) & (y_val == 1))

    accuracy = (TP + TN) / len(y_val)
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"Threshold: {threshold:.1f} | "
        f"Accuracy: {accuracy:.2%} | "
        f"Precision: {precision:.2%} | "
        f"Recall: {recall:.2%} | "
        f"F1: {f1:.2%}"
    )

    for i in range(len(X_val)):
        print(
            f"Features: {X_val[i]} | "
            f"Probability: {val_probabilities[i]:.4f} | "
            f"Actual: {y_val[i]}"
        )

# Final model configuration
final_threshold = 0.3

print("\nFinal Model Configuration")
print("Weights:", weights)
print("Bias:", bias)
print("Classification Threshold:", final_threshold)

# Independent test dataset

X_test = np.array([
    [0.7, 0, 0],
    [8.5, 1, 1],
    [3.0, 0, 0],
    [2.5, 1, 1],
    [7.0, 0, 0],
    [0.3, 1, 1],
    [1.2, 0, 1],
    [5.5, 1, 0],
    [4.0, 0, 0],
    [6.5, 1, 1]
])

y_test = np.array([
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1
])

# Perform inference on independent test data

test_probabilities = sigmoid(
    np.dot(X_test, weights) + bias
)

test_predictions = (
    test_probabilities >= final_threshold
).astype(int)

print("\nIndependent Test Results")
print("Probabilities:", test_probabilities)
print("Predictions:", test_predictions)
print("Actual Labels:", y_test)

test_metrics = evaluate_model(
    y_test, test_predictions
)

print("\nFinal Model Evaluation")

for metric, value in test_metrics.items():

    if metric in ["TP", "TN", "FP", "FN"]:
        print(f"{metric}: {value}")
    else:
        print(f"{metric}: {value:.2%}")