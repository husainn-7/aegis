import math

import pytest

from src.inference import AegisInference


@pytest.fixture(scope="module")
def engine():
    return AegisInference()


def test_model_loading(engine):
    assert engine.model is not None
    assert engine.early_model is not None


def test_early_prediction(engine):
    result = engine.predict_early()
    assert result["estimated_loss"] == pytest.approx(
        20633.8573, abs=0.01
    )


def test_known_prediction(engine):
    result = engine.predict(10, 5)
    assert result["estimated_loss"] == pytest.approx(
        18988.58, abs=0.01
    )


def test_zero_inputs(engine):
    result = engine.predict(0, 0)
    assert result["estimated_loss"] == pytest.approx(
        engine.intercept
    )


def test_ransom_monotonicity(engine):
    low = engine.predict(5, 5)["estimated_loss"]
    high = engine.predict(10, 5)["estimated_loss"]
    assert high > low


def test_downtime_monotonicity(engine):
    low = engine.predict(10, 2)["estimated_loss"]
    high = engine.predict(10, 5)["estimated_loss"]
    assert high > low


def test_contribution_sum(engine):
    result = engine.predict(10, 5)

    assert sum(
        result["contributions"].values()
    ) == pytest.approx(result["estimated_loss"])


@pytest.mark.parametrize("ransom,downtime", [
    (-1, 5),
    (10, -1),
    (-1, -1),
    ("invalid", 5),
    (10, "invalid"),
    (None, 5),
    (True, 5),
    (math.nan, 5),
    (math.inf, 5),
    (10, -math.inf),
])
def test_invalid_inputs(engine, ransom, downtime):
    with pytest.raises(ValueError):
        engine.predict(ransom, downtime)


def test_90_percent_interval(engine):
    result = engine.predict(10, 5)
    interval = result["intervals"]["90"]

    assert interval["lower"] == pytest.approx(
        9089.66, abs=0.01
    )

    assert interval["upper"] == pytest.approx(
        28887.50, abs=0.01
    )


def test_95_percent_interval(engine):
    result = engine.predict(10, 5)
    interval = result["intervals"]["95"]

    assert interval["lower"] == pytest.approx(
        7146.34, abs=0.01
    )

    assert interval["upper"] == pytest.approx(
        30830.82, abs=0.01
    )


def test_interval_ordering(engine):
    result = engine.predict(10, 5)

    interval90 = result["intervals"]["90"]
    interval95 = result["intervals"]["95"]

    assert interval95["lower"] <= interval90["lower"]
    assert interval95["upper"] >= interval90["upper"]


def test_nonnegative_lower_bound(engine):
    result = engine.predict(0, 0)

    assert result["intervals"]["90"]["lower"] == 0
    assert result["intervals"]["95"]["lower"] == 0


def test_prediction_reproducibility(engine):
    first = engine.predict(25, 7)
    second = engine.predict(25, 7)
    assert first == second


def test_currency_disclosure(engine):
    result = engine.predict(10, 5)
    assert result["currency"] == "Unconfirmed"


def test_research_warning(engine):
    result = engine.predict(10, 5)
    assert "Experimental" in result["warning"]