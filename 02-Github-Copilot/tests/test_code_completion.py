from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "01_code_completion.py"
MODULE_SPEC = spec_from_file_location("code_completion", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Cannot load fraud scoring module from {MODULE_PATH}")

code_completion = module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(code_completion)


@pytest.mark.parametrize(
    ("amount", "is_foreign", "is_unusual", "expected_score"),
    [
        (0.0, False, False, 0.0),
        (100, False, False, 0.0),
        (10_000.0, False, False, 0.0),
        (10_000.01, False, False, 0.4),
        (0.0, True, False, 0.3),
        (0.0, False, True, 0.3),
        (0.0, True, True, 0.6),
        (20_000, True, True, 1.0),
    ],
)
def test_calculates_expected_risk_score(
    amount, is_foreign, is_unusual, expected_score
):
    score = code_completion.calculate_fraud_risk_score(
        amount,
        is_foreign,
        is_unusual,
    )

    assert score == pytest.approx(expected_score)
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize(
    "amount",
    [-0.01, -1, float("-inf"), float("inf"), float("nan")],
)
def test_rejects_negative_and_non_finite_amounts(amount):
    with pytest.raises(ValueError):
        code_completion.calculate_fraud_risk_score(amount, False, False)


@pytest.mark.parametrize(
    "amount",
    ["100", None, True, False, object()],
)
def test_rejects_invalid_amount_types(amount):
    with pytest.raises(TypeError):
        code_completion.calculate_fraud_risk_score(amount, False, False)


@pytest.mark.parametrize(
    "flag_name",
    ["is_foreign_transaction", "is_unusual_location"],
)
@pytest.mark.parametrize("invalid_flag", [0, 1, None, "false"])
def test_rejects_non_boolean_transaction_flags(flag_name, invalid_flag):
    flags = {
        "is_foreign_transaction": False,
        "is_unusual_location": False,
    }
    flags[flag_name] = invalid_flag

    with pytest.raises(TypeError):
        code_completion.calculate_fraud_risk_score(100.0, **flags)


def test_amount_validation_is_independent_of_risk_score_bounds(monkeypatch):
    monkeypatch.setattr(code_completion, "MIN_RISK_SCORE", -0.5)

    with pytest.raises(ValueError, match="cannot be negative"):
        code_completion.calculate_fraud_risk_score(-0.1, False, False)


def test_zero_amount_is_valid_when_minimum_risk_score_is_positive(monkeypatch):
    monkeypatch.setattr(code_completion, "MIN_RISK_SCORE", 0.5)

    score = code_completion.calculate_fraud_risk_score(0.0, False, False)

    assert score == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, 0.5),
        (1.0, 0.7310585786),
        (-1.0, 0.2689414214),
    ],
)
def test_calculate_sigmoid(value, expected):
    assert code_completion.calculate_sigmoid(value) == pytest.approx(expected)
