import numpy as np
import pytest

from src.evaluation import evaluate_regression


def test_perfect_predictions():

    actual = [10, 20, 30, 40]

    result = evaluate_regression(actual, actual)

    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["R2"] == 1


def test_known_mae():

    result = evaluate_regression(
        [10, 20, 30],
        [12, 18, 32]
    )

    assert result["MAE"] == pytest.approx(2)


def test_known_rmse():

    result = evaluate_regression(
        [10, 20],
        [13, 24]
    )

    assert result["RMSE"] == pytest.approx(
        np.sqrt(12.5)
    )


def test_negative_predictions():

    result = evaluate_regression(
        [10, 20, 30],
        [-5, 20, -10]
    )

    assert result["Negative_Predictions"] == 2


def test_observation_count():

    result = evaluate_regression(
        [1, 2, 3],
        [1, 2, 3]
    )

    assert result["Observations"] == 3


def test_residual_direction():

    result = evaluate_regression(
        [10, 20, 30],
        [8, 18, 28]
    )

    assert result["Mean_Residual"] == 2


def test_mismatched_shapes():

    with pytest.raises(ValueError):

        evaluate_regression(
            [1, 2, 3],
            [1, 2]
        )


def test_invalid_target():

    with pytest.raises(ValueError):

        evaluate_regression(
            [1, np.nan, 3],
            [1, 2, 3]
        )


def test_invalid_prediction():

    with pytest.raises(ValueError):

        evaluate_regression(
            [1, 2, 3],
            [1, np.inf, 3]
        )