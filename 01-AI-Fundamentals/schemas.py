from pydantic import BaseModel, Field
from typing import Literal


class TransactionRequest(BaseModel):

    transaction_amount: float = Field(
        ge=0,
        description="Transaction amount in USD"
    )

    foreign_transaction: Literal[0, 1]

    unusual_location: Literal[0, 1]


class PredictionResponse(BaseModel):

    fraud_probability: float
    fraud_detected: bool
    model_version: str