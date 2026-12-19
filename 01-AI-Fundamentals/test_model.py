from dataset import get_test_data
from predict import predict
from evaluate_model import evaluate_model


def test_model(weights, bias, threshold):

    X_test, y_test = get_test_data()

    probabilities, predictions = predict(
        X_test,
        weights,
        bias,
        threshold
    )

    metrics = evaluate_model(
        y_test,
        predictions
    )

    return metrics