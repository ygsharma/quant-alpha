import pytest

from quantalpha.backtesting.costs import TransactionCostModel


def test_transaction_cost() -> None:
    model = TransactionCostModel(cost_bps=10)

    assert model.calculate(40_000) == pytest.approx(40.0)


def test_zero_transaction_cost() -> None:
    model = TransactionCostModel(cost_bps=0)

    assert model.calculate(40_000) == 0.0


def test_invalid_transaction_cost() -> None:
    with pytest.raises(ValueError):
        TransactionCostModel(cost_bps=-10)
