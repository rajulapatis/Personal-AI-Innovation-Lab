from model import forward_pass


def predict(X, weights, bias, threshold):

    probabilities = forward_pass(
        X, weights, bias
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return probabilities, predictions