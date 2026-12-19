import numpy as np

from fastapi import FastAPI

from schemas import (
    TransactionRequest,
    PredictionResponse
)

from model_store import load_model

from predict import predict


app = FastAPI(
    title="Fraud Detection API",
    description="ML-based fraud detection service",
    version="1.0.0"
)


# Load trained model during initialization

artifact = load_model()

weights = artifact["weights"]
bias = artifact["bias"]
threshold = artifact["threshold"]


# Health endpoint

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_version": artifact["model_version"]
    }


# Prediction endpoint

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_fraud(transaction: TransactionRequest):

    X = np.array([[
        transaction.transaction_amount / 1000,
        transaction.foreign_transaction,
        transaction.unusual_location
    ]])

    probabilities, predictions = predict(
        X,
        weights,
        bias,
        threshold
    )

    return PredictionResponse(
        fraud_probability=float(probabilities[0]),
        fraud_detected=bool(predictions[0]),
        model_version=artifact["model_version"]
    )