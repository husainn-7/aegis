import pandas as pd
import pytest

from src.data_split import (
    chronological_split,
    validate_experiment_alignment,
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "Incident_ID": [1, 2, 3, 4, 5, 6],

        "Date": pd.to_datetime([
            "2020-01-01",
            "2021-06-01",
            "2023-12-31",
            "2024-06-01",
            "2025-01-01",
            "2025-11-01",
        ]),

        "Year": [
            2020, 2021, 2023,
            2024, 2025, 2025
        ],

        "Loss": [
            100, 200, 300,
            400, 500, 600
        ],
    })


def test_split_sizes(sample_data):

    splits = chronological_split(sample_data)

    assert len(splits["train"]) == 3
    assert len(splits["validation"]) == 1
    assert len(splits["test"]) == 2


def test_record_preservation(sample_data):

    splits = chronological_split(sample_data)

    assert sum(
        len(frame)
        for frame in splits.values()
    ) == len(sample_data)


def test_chronological_separation(sample_data):

    splits = chronological_split(sample_data)

    assert (
        splits["train"]["Date"].max()
        < splits["validation"]["Date"].min()
    )

    assert (
        splits["validation"]["Date"].max()
        < splits["test"]["Date"].min()
    )


def test_no_incident_overlap(sample_data):

    splits = chronological_split(sample_data)

    train = set(splits["train"]["Incident_ID"])
    val = set(splits["validation"]["Incident_ID"])
    test = set(splits["test"]["Incident_ID"])

    assert not train.intersection(val)
    assert not train.intersection(test)
    assert not val.intersection(test)


def test_empty_split_rejected(sample_data):

    subset = sample_data.loc[
        sample_data["Year"] != 2025
    ]

    with pytest.raises(ValueError):
        chronological_split(subset)


def test_experiment_alignment(sample_data):

    first = chronological_split(sample_data)

    second = chronological_split(
        sample_data.copy()
    )

    validate_experiment_alignment(
        first,
        second
    )


def test_target_mismatch_rejected(sample_data):

    first = chronological_split(sample_data)

    modified = sample_data.copy()

    modified.loc[0, "Loss"] = 999

    second = chronological_split(modified)

    with pytest.raises(AssertionError):

        validate_experiment_alignment(
            first,
            second
        )