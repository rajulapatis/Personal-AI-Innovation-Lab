from dataset import (
    get_training_data,
    get_validation_data
)

from train_model import train_model
from predict import predict
from evaluate_model import evaluate_model
from test_model import test_model
from config import CLASSIFICATION_THRESHOLD
from model_store import save_model


def main():

    # 1. Load datasets
    X, y = get_training_data()
    X_val, y_val = get_validation_data()

    # 2. Train model
    weights, bias = train_model(
        X, y, X_val, y_val
    )

    # 3. Validate model
    probabilities, predictions = predict(
        X_val,
        weights,
        bias,
        CLASSIFICATION_THRESHOLD
    )

    validation_metrics = evaluate_model(
        y_val, predictions
    )

    print("\nValidation Results")
    print(validation_metrics)

    # 4. Independent testing
    test_metrics = test_model(
        weights,
        bias,
        CLASSIFICATION_THRESHOLD
    )

    print("\nIndependent Test Results")

    for metric, value in test_metrics.items():

        if metric in ["TP", "TN", "FP", "FN"]:
            print(f"{metric}: {value}")
        else:
            print(f"{metric}: {value:.2%}")
    # 5. Persist trained model

    save_model(
        weights,
        bias,
        CLASSIFICATION_THRESHOLD,
        test_metrics
    )

if __name__ == "__main__":
    main()