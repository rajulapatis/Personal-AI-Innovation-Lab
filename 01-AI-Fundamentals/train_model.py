import numpy as np

from config import LEARNING_RATE, EPOCHS
from model import forward_pass, loss_function


def train_model(X, y, X_val, y_val):

    weights = np.zeros(X.shape[1])
    bias = 0.0

    N = len(y)

    for epoch in range(EPOCHS):

        y_pred = forward_pass(X, weights, bias)

        error = y_pred - y

        dw = np.dot(X.T, error) / N
        db = np.mean(error)

        weights -= LEARNING_RATE * dw
        bias -= LEARNING_RATE * db

        if (epoch + 1) % 100 == 0:

            train_pred = forward_pass(
                X, weights, bias
            )

            val_pred = forward_pass(
                X_val, weights, bias
            )

            train_loss = loss_function(y, train_pred)
            val_loss = loss_function(y_val, val_pred)

            print(
                f"Epoch: {epoch + 1} | "
                f"Training Loss: {train_loss:.4f} | "
                f"Validation Loss: {val_loss:.4f}"
            )

    return weights, bias