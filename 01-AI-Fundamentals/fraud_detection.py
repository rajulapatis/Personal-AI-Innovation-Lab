import numpy as np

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

for epoch in range(epochs):

    # 1. Forward pass
    z = np.dot(X, weights) + bias
    y_pred = sigmoid(z)

    # 2. Calculate loss
    loss = loss_function(y, y_pred)
    loss_history.append(loss)

    # 3. Calculate gradients
    error = y_pred - y
    dw = np.dot(X.T, error) / N
    db = np.mean(error)

    # 4. Update model parameters
    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db

    # Print progress every 100 epochs
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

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