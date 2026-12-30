# Create a function to calculate fraud risk score
# based on transaction amount, foreign transaction,
# and unusual location
# Start with a risk score of 0.
# If transaction amount exceeds 10000, add 0.4
# If foreign transaction, add 0.3
# If unusual location, add 0.3
# Reject negative transaction amounts with ValueError.
# Return a risk score between 0 and 1.
# Include type hints and a docstring.
import math


HIGH_TRANSACTION_AMOUNT_THRESHOLD = 10_000.0
HIGH_TRANSACTION_AMOUNT_RISK_WEIGHT = 0.4
FOREIGN_TRANSACTION_RISK_WEIGHT = 0.3
UNUSUAL_LOCATION_RISK_WEIGHT = 0.3
MIN_RISK_SCORE = 0.0
MAX_RISK_SCORE = 1.0
MIN_TRANSACTION_AMOUNT = 0.0


def calculate_fraud_risk_score(
    transaction_amount: float,
    is_foreign_transaction: bool,
    is_unusual_location: bool,
) -> float:
    """Calculate a bounded fraud risk score for a transaction.

    Args:
        transaction_amount: Transaction amount in USD; must be non-negative
            and finite.
        is_foreign_transaction: Whether the transaction is foreign.
        is_unusual_location: Whether the transaction occurred in an unusual
            location.

    Returns:
        A heuristic risk score between 0.0 and 1.0, not a probability.

    Raises:
        TypeError: If the amount or either transaction flag has an invalid
            type.
        ValueError: If the amount is negative or not finite.
    """
    if isinstance(transaction_amount, bool) or not isinstance(
        transaction_amount, (int, float)
    ):
        raise TypeError(
            "Transaction amount must be an int or float, not a bool."
        )

    if not isinstance(is_foreign_transaction, bool):
        raise TypeError("is_foreign_transaction must be a bool.")

    if not isinstance(is_unusual_location, bool):
        raise TypeError("is_unusual_location must be a bool.")

    if isinstance(transaction_amount, float) and not math.isfinite(
        transaction_amount
    ):
        raise ValueError("Transaction amount must be finite.")

    if transaction_amount < MIN_TRANSACTION_AMOUNT:
        raise ValueError("Transaction amount cannot be negative.")

    risk_score = MIN_RISK_SCORE

    if transaction_amount > HIGH_TRANSACTION_AMOUNT_THRESHOLD:
        risk_score += HIGH_TRANSACTION_AMOUNT_RISK_WEIGHT

    if is_foreign_transaction:
        risk_score += FOREIGN_TRANSACTION_RISK_WEIGHT

    if is_unusual_location:
        risk_score += UNUSUAL_LOCATION_RISK_WEIGHT

    return max(MIN_RISK_SCORE, min(MAX_RISK_SCORE, risk_score))


def calculate_sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))