import numpy as np


def sigmoid(z):

    return 1 / (1 + np.exp(-z))


def forward_pass(X, weights, bias):

    z = np.dot(X, weights) + bias

    return sigmoid(z)


def loss_function(y, y_pred):

    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

    loss = -(
        y * np.log(y_pred)
        + (1 - y) * np.log(1 - y_pred)
    )

    return np.mean(loss)