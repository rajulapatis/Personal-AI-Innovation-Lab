import json
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

from config import MODEL_PATH, FEATURE_NAMES


def save_model(weights, bias, threshold, metrics):

    artifact = {
        "model_name": "fraud_detection",
        "model_version": "1.0.0",
        "model_type": "logistic_regression",
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "feature_names": FEATURE_NAMES,
        "weights": weights.tolist(),
        "bias": float(bias),
        "threshold": float(threshold),
        "evaluation_metrics": {
            key: float(value)
            for key, value in metrics.items()
        }
    }

    path = Path(MODEL_PATH)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w") as file:
        json.dump(artifact, file, indent=4)

    print(f"Model saved to: {path}")


def load_model():

    with open(MODEL_PATH, "r") as file:
        artifact = json.load(file)

    artifact["weights"] = np.array(
        artifact["weights"]
    )

    return artifact